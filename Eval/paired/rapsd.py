from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

SCRIPT_PATH = Path(__file__).resolve()
PAPER_STATS_DIR = SCRIPT_PATH.parent
PROCESSING_ROOT = PAPER_STATS_DIR.parent.parent  # ALP-FINEv1.0/

START = "2015-01-01"
END = "2023-12-31"

SAMPLE_DIMS = ("member", "sample", "samples")

EPS = 1e-30

NOTHR    = "data/preprocessed"
DDIM_OUT = "Downscaling_Models/DDIM_conditional/DDIM_downscaled_outputs"
FM_OUT   = "Downscaling_Models/CFM_conditional/FM_downscaled_outputs"
UNET_OUT = "Downscaling_Models/UNet/UNet_downscaled_outputs"


def _load_field(path, var, mask=None, clip=False):
    with xr.open_dataset(path) as ds:
        da = ds[var].sel(time=slice(START, END)).load()
    if clip:
        da = da.clip(min=0)
    return da.where(mask) if mask is not None else da


def _load_mask(path, var):
    with xr.open_dataset(path) as ds:
        return ds[var].load()


def _sample_dim(da):
    return next((d for d in SAMPLE_DIMS if d in da.dims), None)


def _limit_samples(da: xr.DataArray, n: int) -> xr.DataArray:
    sd = _sample_dim(da)
    return da.isel({sd: slice(0, n)}) if sd is not None else da


def _hann2d(h: int, w: int) -> np.ndarray:
    win = np.outer(np.hanning(h), np.hanning(w))
    return win / np.sqrt(np.mean(win ** 2))  




_RAPSD_CACHE: dict = {}

def _get_rapsd_setup(H, W, n_bins):
    key = (H, W, n_bins)
    if key not in _RAPSD_CACHE:
        win = _hann2d(H, W)
        ky, kx = np.fft.fftfreq(H), np.fft.rfftfreq(W)
        KY, KX = np.meshgrid(ky, kx, indexing="ij")
        k_mag = np.sqrt(KX**2 + KY**2)
        k_max = max(float(k_mag.max()), 1e-12)
        flat_idx = np.clip(
            np.floor((k_mag / k_max) * (n_bins - 1)).astype(int), 0, n_bins - 1
        ).ravel()
        counts = np.bincount(flat_idx, minlength=n_bins).astype(float)
        counts[counts == 0] = 1.0
        freqs = (np.arange(n_bins) / (n_bins - 1)) * k_max if n_bins > 1 else np.array([0.0])
        one_hot = np.zeros((len(flat_idx), n_bins))
        one_hot[np.arange(len(flat_idx)), flat_idx] = 1.0
        _RAPSD_CACHE[key] = (win, flat_idx, counts, freqs, one_hot)
    return _RAPSD_CACHE[key]



def compute_radial_power_spectrum_numpy(field: np.ndarray, n_bins: int | None = None):
    a = np.asarray(field)
    if a.ndim == 2:
        a = a[None, ...]
    elif a.ndim > 3:
        leading = int(np.prod(a.shape[:-2]))
        a = a.reshape(leading, a.shape[-2], a.shape[-1])

    B, H, W = a.shape
    if n_bins is None:
        n_bins = min(H, W) // 2
        if n_bins < 1:
            return np.zeros((B, 0)), np.array([])

    win, flat_idx, counts, freqs, one_hot = _get_rapsd_setup(H, W, n_bins)
    a = a * win[None, ...]

    fft = np.fft.rfft2(a, norm="ortho")
    power = np.abs(fft) ** 2

    power_flat = power.reshape(B, -1)
    raps = (power_flat @ one_hot.astype(power.dtype)) / counts[None, :]
    return raps, freqs

    


def _prep_frame(frame: np.ndarray):

    valid = np.isfinite(frame)
    if valid.sum() < 4:
        return None
    frame = np.where(valid, frame - frame[valid].mean(), 0.0)
    if np.std(frame[valid]) < 1e-6:
        return None
    return frame


def rapsd_timewise(da: xr.DataArray, valid_times=None, chunk_size: int = 200):
    """Compute per-timestep RAPSD in time chunks to keep peak memory bounded.

    Each chunk materialises at most chunk_size * S frames as float32.
    chunk_size=200 keeps a 10-sample ensemble under ~3 GB for a 300×400 grid.
    """
    sd = _sample_dim(da)
    nt = da.sizes.get("time", 1)
    time_indices = valid_times if valid_times is not None else np.arange(nt)

    H = da.sizes[da.dims[-2]]
    W = da.sizes[da.dims[-1]]
    n_bins = min(H, W) // 2

    spectra_by_time: dict[int, np.ndarray] = {}
    freqs = None

    for chunk_start in range(0, len(time_indices), chunk_size):
        chunk_t = time_indices[chunk_start : chunk_start + chunk_size]
        chunk_da = da.isel(time=chunk_t.tolist()) if "time" in da.dims else da

        arr = np.asarray(chunk_da.values, dtype=np.float32)

        if not (sd and sd in chunk_da.dims):
            arr = arr[:, None, ...]          # add sample dim: (T, 1, H, W)

        T, S, H_c, W_c = arr.shape
        batch = arr.reshape(T * S, H_c, W_c)

        valid = np.isfinite(batch)
        sums  = np.where(valid, batch, 0.0).sum(axis=(1, 2), keepdims=True)
        cnts  = np.maximum(valid.sum(axis=(1, 2), keepdims=True), 1)
        batch = np.where(valid, batch - sums / cnts, 0.0)

        frame_std = np.sqrt(
            np.where(valid, batch ** 2, 0.0).sum(axis=(1, 2))
            / np.maximum(valid.sum(axis=(1, 2)), 1)
        )
        near_constant = frame_std < 1e-6

        raps_chunk, freqs = compute_radial_power_spectrum_numpy(batch, n_bins=n_bins)
        raps_chunk = raps_chunk.reshape(T, S, -1)
        raps_chunk[near_constant.reshape(T, S)] = np.nan

        for i, t in enumerate(chunk_t):
            if i < T:
                spectra_by_time[int(t)] = raps_chunk[i]   # (S, n_bins)

        del arr, batch, raps_chunk

    return spectra_by_time, freqs



def _mean_spectrum(spectra_by_time: dict[int, np.ndarray], time_indices: np.ndarray) -> np.ndarray | None:
    vals = [spectra_by_time[int(t)] for t in time_indices if int(t) in spectra_by_time]
    if not vals:
        return None
    stacked = np.concatenate(vals, axis=0)
    result  = np.nanmean(stacked, axis=0)
    return None if np.all(np.isnan(result)) else result


def _ralsd(rapsd_pred: np.ndarray, rapsd_ref: np.ndarray) -> float:
    n = len(rapsd_pred)
    d = 10.0 * np.log10(np.maximum(rapsd_pred, EPS) / np.maximum(rapsd_ref, EPS))
    return float(np.sqrt(np.sum(d**2) / n))









def main():
    mask_hr = _load_mask(PROCESSING_ROOT / NOTHR / "Swiss_Mask_HR.nc", "TabsD")

    ddim_nc = PROCESSING_ROOT / DDIM_OUT / "L2_ddim_downscaled_test_set_S30_samples10_eta0.0.nc"
    unet_nc = PROCESSING_ROOT / UNET_OUT / "BILINEAR_unet_downscaled_test_set_2015_2023.nc"
    cfm_nc  = PROCESSING_ROOT / FM_OUT  / "L2_fm_downscaled_test_set_allframes_steps10_samples15.nc"

    # Lazy model specs: (path, var, clip, n_samples_limit)
    # Nothing is loaded until we enter the per-variable loop.
    VAR_DEFS = [
        ("temp", PROCESSING_ROOT / NOTHR / "TabsD_step1_latlon.nc", "TabsD", False, "K²", [
            ("Bicubic",  PROCESSING_ROOT / NOTHR / "TabsD_step3_interp_bicubic.nc",  "TabsD",  False, None),
            ("Bilinear", PROCESSING_ROOT / NOTHR / "TabsD_step3_interp_bilinear.nc", "TabsD",  False, None),
            ("UNet",     unet_nc,  "temp",   False, None),
            ("DDIM",     ddim_nc,  "temp",   False, None),
            ("CFM",      cfm_nc,   "temp",   False, 10),
        ]),
        ("precip", PROCESSING_ROOT / NOTHR / "RhiresD_step1_latlon.nc", "RhiresD", True, "(mm day⁻¹)²", [
            ("Bicubic",  PROCESSING_ROOT / NOTHR / "RhiresD_step3_interp_bicubic.nc",  "RhiresD", True, None),
            ("Bilinear", PROCESSING_ROOT / NOTHR / "RhiresD_step3_interp_bilinear.nc", "RhiresD", True, None),
            ("UNet",     unet_nc,  "precip", True,  None),
            ("DDIM",     ddim_nc,  "precip", True,  None),
            ("CFM",      cfm_nc,   "precip", True,  10),
        ]),
    ]

    rows = []
    spec_dir = PAPER_STATS_DIR / "Spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)

    for variable, obs_path, obs_var, obs_clip, psd_units, model_defs in VAR_DEFS:
        # Load obs once per variable; release after the variable loop
        obs = _load_field(obs_path, obs_var, mask_hr, clip=obs_clip)

        pred_spectra: dict[str, dict[int, np.ndarray]] = {}
        obs_tw: dict[int, np.ndarray] | None = None
        common_times: set[int] | None = None
        freqs = None

        for name, path, var, clip, n_limit in model_defs:
            # Load one model, compute spectrum, then immediately release
            pred = _load_field(path, var, mask_hr, clip=clip)
            if n_limit is not None:
                pred = _limit_samples(pred, n_limit)

            obs_a, pred_a = xr.align(obs, pred, join="inner")
            del pred                          # free model array before FFT

            if obs_tw is None:
                obs_tw, freqs = rapsd_timewise(obs_a)
            pred_tw, _ = rapsd_timewise(pred_a)
            del pred_a                        # free aligned array

            if not obs_tw or not pred_tw or freqs is None:
                continue

            times = set(obs_tw).intersection(pred_tw)
            if not times:
                continue

            pred_spectra[name] = pred_tw
            common_times = times if common_times is None else common_times & times
            print(f"  [{variable}] {name}: spectrum done")

        del obs                               # free obs before next variable

        if not pred_spectra or not common_times or freqs is None:
            continue

        common_times_arr = np.array(sorted(common_times), dtype=int)
        keep = np.arange(len(freqs)) > 0
        if not np.any(keep):
            continue

        ps_obs = _mean_spectrum(obs_tw, common_times_arr)
        if ps_obs is None:
            continue

        save_dict = {"k": freqs[keep], "obs": ps_obs[keep], "units": psd_units}

        for name, pred_tw in pred_spectra.items():
            ps_pred = _mean_spectrum(pred_tw, common_times_arr)
            if ps_pred is None:
                continue
            save_dict[name] = ps_pred[keep]
            rows.append({"model": name, "variable": variable,
                         "RALSD_dB": _ralsd(ps_pred[keep], ps_obs[keep])})

        out_file = spec_dir / f"{variable}.npz"
        np.savez_compressed(out_file, **save_dict)
        print(f"Saved {out_file}")

    pd.DataFrame(rows).to_csv(PAPER_STATS_DIR / "L2_SIMPLIFIED_ralsd_spectra_SR.csv", index=False)


if __name__ == "__main__":
    main()