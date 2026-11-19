from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from properscoring import crps_ensemble
from skimage.metrics import structural_similarity
from tqdm import tqdm

from rapsd import rapsd_timewise, _ralsd

SCRIPT_PATH = Path(__file__).resolve()
PAPER_STATS_DIR = SCRIPT_PATH.parent
PROCESSING_ROOT = PAPER_STATS_DIR.parent.parent.parent

START = "2015-01-01"
END = "2023-12-31"
SAMPLE_DIMS = ("member", "sample", "samples")

# SSIM: Wang et al. (2004) standard settings; fixed data range per variable (set in main from obs)
SSIM_SIGMA = 1.5
SSIM_WIN = 11  # = 2*int(3.5*sigma+0.5)+1 for sigma=1.5
SSIM_DATA_RANGE: dict[str, float] = {}
_CURRENT = {"variable": "temp"}


def _load_field(path: Path, var: str, mask: xr.DataArray | None = None, clip: bool = False) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        da = ds[var].sel(time=slice(START, END)).load()
    if clip:
        da = da.clip(min=0)
    return da.where(mask) if mask is not None else da


def _load_mask(path: Path, var: str) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        return ds[var].load()


def _sample_dim(da: xr.DataArray) -> str | None:
    return next((d for d in SAMPLE_DIMS if d in da.dims), None)


def _limit_samples(da: xr.DataArray, n: int) -> xr.DataArray:
    sd = _sample_dim(da)
    return da.isel({sd: slice(0, n)}) if sd is not None else da


def _spatial_mask(mask2d: xr.DataArray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask2d is None:
        return np.ones(shape, dtype=bool)
    mv = mask2d.values
    return np.isfinite(mv) & (mv != 0)


def _mean(x) -> float:
    a = np.asarray(list(x), dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else np.nan


def _frame_to_ensemble(pred_frame: xr.DataArray) -> np.ndarray:
    # Deterministic models -> 1-member ensemble; crps_ensemble == MAE
    sd = _sample_dim(pred_frame)
    if sd is None:
        return pred_frame.values[None, ...]
    spatial = [d for d in pred_frame.dims if d != sd]
    return pred_frame.transpose(sd, *spatial).values


def _time_indices(da: xr.DataArray) -> list[int | None]:
    if "time" not in da.dims:
        return [None]
    return list(range(da.sizes.get("time", 0)))


def _rmse_2d(obs2d: np.ndarray, pred2d: np.ndarray, mask2d: xr.DataArray | None = None) -> float:
    valid = np.isfinite(obs2d) & np.isfinite(pred2d)
    if mask2d is not None:
        valid &= _spatial_mask(mask2d, obs2d.shape)
    return float(np.sqrt(np.mean((pred2d[valid] - obs2d[valid]) ** 2))) if np.any(valid) else np.nan


def _mae_2d(obs2d: np.ndarray, pred2d: np.ndarray, mask2d: xr.DataArray | None = None) -> float:
    valid = np.isfinite(obs2d) & np.isfinite(pred2d)
    if mask2d is not None:
        valid &= _spatial_mask(mask2d, obs2d.shape)
    return float(np.mean(np.abs(pred2d[valid] - obs2d[valid]))) if np.any(valid) else np.nan


def _ssim_2d(obs2d: np.ndarray, pred2d: np.ndarray, mask2d: xr.DataArray | None = None) -> float:
    valid = np.isfinite(obs2d) & np.isfinite(pred2d)
    if mask2d is not None:
        valid &= _spatial_mask(mask2d, obs2d.shape)

    if not np.any(valid):
        return np.nan

    o = np.where(valid, obs2d, 0.0)
    p = np.where(valid, pred2d, 0.0)

    data_range = SSIM_DATA_RANGE.get(_CURRENT["variable"], np.nan)
    if not np.isfinite(data_range) or data_range <= 0:
        return np.nan

    ssim, _ = structural_similarity(
        o,
        p,
        data_range=data_range,
        gaussian_weights=True,
        sigma=SSIM_SIGMA,
        win_size=SSIM_WIN,
        use_sample_covariance=False,
        full=True,
    )
    return float(ssim)


def _crps_frame(obs2d: np.ndarray, pred_frame: xr.DataArray, mask2d: xr.DataArray | None = None) -> float:
    ens3d = _frame_to_ensemble(pred_frame)
    valid = np.isfinite(obs2d) & np.all(np.isfinite(ens3d), axis=0)
    if mask2d is not None:
        valid &= _spatial_mask(mask2d, obs2d.shape)
    if not np.any(valid):
        return np.nan
    return float(np.mean(crps_ensemble(obs2d[valid], ens3d[:, valid].T)))


def _pitd_frame(
    obs2d: np.ndarray,
    pred_frame: xr.DataArray,
    mask2d: xr.DataArray | None = None,
    bins: int = 50,
    seed: int = 0,
) -> float:
    ens3d = _frame_to_ensemble(pred_frame)
    valid = np.isfinite(obs2d) & np.all(np.isfinite(ens3d), axis=0)
    if mask2d is not None:
        valid &= _spatial_mask(mask2d, obs2d.shape)
    if not np.any(valid):
        return np.nan

    obs = obs2d[valid]
    ens = ens3d[:, valid]
    less = np.mean(ens < obs[None, :], axis=0)
    equal = np.mean(np.isclose(ens, obs[None, :], rtol=0.0, atol=1e-6), axis=0)

    pit = less + np.random.default_rng(seed).random(obs.size) * equal
    hist, _ = np.histogram(pit, bins=np.linspace(0, 1, bins + 1))
    if hist.sum() == 0:
        return np.nan

    p = hist / hist.sum()
    u = np.ones(bins) / bins
    return float(np.sqrt(np.mean((p - u) ** 2)))


def _series_framewise(obs: xr.DataArray, pred: xr.DataArray, fn, mask2d=None) -> float:
    obs, pred = xr.align(obs, pred, join="inner")
    sd = _sample_dim(pred)
    vals: list[float] = []

    for t in _time_indices(obs):
        obs_t = obs if t is None else obs.isel(time=t)
        pred_t = pred if t is None else pred.isel(time=t)

        if sd is not None and sd in pred_t.dims:
            for s in range(pred_t.sizes[sd]):
                vals.append(fn(obs_t.values, pred_t.isel({sd: s}).values, mask2d))
        else:
            vals.append(fn(obs_t.values, pred_t.values, mask2d))

    return _mean(vals)


def _series_crps(obs: xr.DataArray, pred: xr.DataArray, mask2d=None) -> float:
    obs, pred = xr.align(obs, pred, join="inner")
    tmax = min(obs.sizes.get("time", 0), pred.sizes.get("time", 0))
    return _mean(_crps_frame(obs.isel(time=t).values, pred.isel(time=t), mask2d) for t in range(tmax))


def _series_pitd(obs: xr.DataArray, pred: xr.DataArray, mask2d=None, bins: int = 20) -> float:
    obs, pred = xr.align(obs, pred, join="inner")
    tmax = min(obs.sizes.get("time", 0), pred.sizes.get("time", 0))
    return _mean(_pitd_frame(obs.isel(time=t).values, pred.isel(time=t), mask2d, bins=bins, seed=t) for t in range(tmax))


def _row(
    obs: xr.DataArray,
    pred: xr.DataArray,
    mask2d: xr.DataArray,
    model: str,
    variable: str,
) -> dict[str, float | str]:
    _CURRENT["variable"] = variable

    return {
        "model": model,
        "variable": variable,
        "CRPS": _series_crps(obs, pred, mask2d),
        "SSIM": _series_framewise(obs, pred, _ssim_2d, mask2d),
        "RMSE": _series_framewise(obs, pred, _rmse_2d, mask2d),
        "MAE": _series_framewise(obs, pred, _mae_2d, mask2d),
        "PITD": _series_pitd(obs, pred, mask2d),
    }


def main() -> None:
    NOTHR    = "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold"
    DDIM_OUT = "Downscaling_Models/DDIM_conditional_simplified/DDIM_downscaled_outputs"
    FM_OUT   = "Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs"

    mask_lr = _load_mask(
        PROCESSING_ROOT / "Downscaling_Models/Dataset_Setup_I_Chronological_12km/Swiss_Mask_LR.nc",
        "TabsD",
    )
    mask_hr = _load_mask(
        PROCESSING_ROOT / NOTHR / "Swiss_Mask_HR.nc", "TabsD",
    )

    ddim_nc = PROCESSING_ROOT / DDIM_OUT / "L2_ddim_downscaled_test_set_S30_samples10_eta0.0.nc"
    unet_nc = PROCESSING_ROOT / DDIM_OUT / "unet_downscaled_test_set_2015_2023.nc"
    cfm_nc  = PROCESSING_ROOT / FM_OUT  / "L2_fm_downscaled_test_set_allframes_steps10_samples15.nc"

    # Load obs only to set SSIM data range, then release before the main loop
    _obs_temp   = _load_field(PROCESSING_ROOT / NOTHR / "TabsD_step1_latlon.nc",   "TabsD",   mask_hr)
    _obs_precip = _load_field(PROCESSING_ROOT / NOTHR / "RhiresD_step1_latlon.nc", "RhiresD", mask_hr, clip=True)
    SSIM_DATA_RANGE["temp"]   = float(_obs_temp.max()   - _obs_temp.min())
    SSIM_DATA_RANGE["precip"] = float(_obs_precip.max() - _obs_precip.min())
    del _obs_temp, _obs_precip

    # Lazy specs: (name, path, var, mask, clip, n_limit)
    # coarse needs LR mask + interp; everything else uses HR mask directly
    VAR_DEFS = [
        ("temp", PROCESSING_ROOT / NOTHR / "TabsD_step1_latlon.nc", "TabsD", False, [
            ("Coarse",   PROCESSING_ROOT / NOTHR    / "TabsD_step2_coarse.nc",          "TabsD",  False, None, True),
            ("Bicubic",  PROCESSING_ROOT / NOTHR    / "TabsD_step3_interp_bicubic.nc",  "TabsD",  False, None, False),
            ("Bilinear", PROCESSING_ROOT / NOTHR    / "TabsD_step3_interp_bilinear.nc", "TabsD",  False, None, False),
            ("UNet",     unet_nc, "temp",   False, None,  False),
            ("DDIM",     ddim_nc, "temp",   False, None,  False),
            ("CFM",      cfm_nc,  "temp",   False, 10,    False),
        ]),
        ("precip", PROCESSING_ROOT / NOTHR / "RhiresD_step1_latlon.nc", "RhiresD", True, [
            ("Coarse",   PROCESSING_ROOT / NOTHR    / "RhiresD_step2_coarse.nc",          "RhiresD", True, None, True),
            ("Bicubic",  PROCESSING_ROOT / NOTHR    / "RhiresD_step3_interp_bicubic.nc",  "RhiresD", True, None, False),
            ("Bilinear", PROCESSING_ROOT / NOTHR    / "RhiresD_step3_interp_bilinear.nc", "RhiresD", True, None, False),
            ("UNet",     unet_nc, "precip", True,  None,  False),
            ("DDIM",     ddim_nc, "precip", True,  None,  False),
            ("CFM",      cfm_nc,  "precip", True,  10,    False),
        ]),
    ]

    rows = []
    for variable, obs_path, obs_var, obs_clip, model_defs in tqdm(VAR_DEFS, desc="variables"):
        obs = _load_field(obs_path, obs_var, mask_hr, clip=obs_clip)
        obs_spec_cache: dict | None = None
        obs_freqs = None

        for name, path, var, clip, n_limit, coarse_interp in tqdm(model_defs, desc=variable, leave=False):
            pred = _load_field(path, var, mask_lr if coarse_interp else mask_hr, clip=clip)
            if coarse_interp:
                pred = pred.interp_like(mask_hr, method="nearest").where(mask_hr)
            if n_limit is not None:
                pred = _limit_samples(pred, n_limit)

            row = _row(obs, pred, mask_hr, name, variable)

            obs_a, pred_a = xr.align(obs, pred, join="inner")
            del pred

            if obs_spec_cache is None:
                obs_spec_cache, obs_freqs = rapsd_timewise(obs_a)
            del obs_a
            pred_spec, _ = rapsd_timewise(pred_a)
            del pred_a

            ralsd = np.nan
            if obs_spec_cache and pred_spec and obs_freqs is not None:
                common_times = sorted(set(obs_spec_cache).intersection(pred_spec))
                if common_times:
                    positive = obs_freqs > 0
                    ps_obs  = np.mean([obs_spec_cache[t].mean(axis=0) for t in common_times], axis=0)[positive]
                    ps_pred = np.mean([pred_spec[t].mean(axis=0)      for t in common_times], axis=0)[positive]
                    ralsd = _ralsd(ps_pred, ps_obs)
            row["RALSD"] = ralsd
            rows.append(row)

        del obs, obs_spec_cache

    out = pd.DataFrame(rows).sort_values(["variable", "model"]).reset_index(drop=True)
    cols = [
        "model",
        "variable",
        "CRPS",
        "SSIM",
        "RMSE",
        "MAE",
        "PITD",
        "RALSD",
    ]
    csv_dir = PAPER_STATS_DIR / "CSVs"
    csv_dir.mkdir(parents=True, exist_ok=True)

    out.to_csv(csv_dir / "SIMPLIFIED_SR_metrics_cobweb.csv", index=False, columns=cols)


if __name__ == "__main__":
    main()