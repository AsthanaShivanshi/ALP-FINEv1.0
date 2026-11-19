from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter
from tqdm import tqdm

from cobweb_metrics import (
    PROCESSING_ROOT, PAPER_STATS_DIR,
    _load_field, _load_mask, _sample_dim, _spatial_mask,
)


NOTHR = "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold"
DDIM_OUT = "Downscaling_Models/DDIM_conditional_simplified/DDIM_downscaled_outputs"
FM_OUT = "Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs"

PERCENTILES = [25, 50, 90, 99]
WET_MIN = 1.0         # mm/day, percentiles are computed over wet values only
WINDOWS_PX = [3, 5, 7, 9]    

TIME_CHUNK = 100     

OUT_DIR = PAPER_STATS_DIR / "CSVs"
FIG_DIR = PAPER_STATS_DIR / "Figures"

CSV_PATH = OUT_DIR / "fss_percentiles_scales.csv"


def _wet_percentiles(da: xr.DataArray, mask: np.ndarray) -> np.ndarray:
    """Exact percentiles of all wet, masked values over the entire test set (all times, all samples)."""
    mask_da = xr.DataArray(mask, dims=da.dims[-2:])
    chunks = []
    for i in range(0, da.sizes["time"], TIME_CHUNK):
        v = da.isel(time=slice(i, i + TIME_CHUNK)).where(mask_da).values.ravel()
        chunks.append(v[np.isfinite(v) & (v >= WET_MIN)].astype(np.float32))
    vals = np.concatenate(chunks)
    return np.percentile(vals, PERCENTILES)


def _fraction(binary: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    num = uniform_filter(np.where(valid, binary, 0.0).astype(float), size=window, mode="constant")
    den = uniform_filter(valid.astype(float), size=window, mode="constant")
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)



def compute_scores(obs: xr.DataArray, pred: xr.DataArray, mask2d, model: str, obs_thr: np.ndarray) -> pd.DataFrame:
    """Domain/test-set accumulated FSS per window, percentile and variant (Roberts & Lean 2008)."""
    obs, pred = xr.align(obs, pred, join="inner")
    sd = _sample_dim(pred)
    mask = _spatial_mask(mask2d, obs.isel(time=0).shape)

    n_w, n_p = len(WINDOWS_PX), len(PERCENTILES)

    variants = ("obs_threshold",)

    num = {v: np.zeros((n_w, n_p)) for v in variants}
    den = {v: np.zeros((n_w, n_p)) for v in variants}

    for ti in tqdm(range(obs.sizes["time"]), desc=model, leave=False):
        o = obs.isel(time=ti).values.astype(float)
        p_t = pred.isel(time=ti)
        members = (
            [p_t.isel({sd: s}).values.astype(float) for s in range(p_t.sizes[sd])]
            if sd else [p_t.values.astype(float)]
        )
        for p in members:
            valid = np.isfinite(o) & np.isfinite(p) & mask
            if not valid.any():
                continue
            for iw, w in enumerate(WINDOWS_PX):
                for i in range(n_p):
                    fo = _fraction(o >= obs_thr[i], valid, w)
                    for v, thr in (("obs_threshold", obs_thr[i]),):

                        fp = _fraction(p >= thr, valid, w)
                        ok = np.isfinite(fo) & np.isfinite(fp)
                        num[v][iw, i] += np.sum((fp[ok] - fo[ok]) ** 2)
                        den[v][iw, i] += np.sum(fo[ok] ** 2 + fp[ok] ** 2)

    rows = []
    for v in variants:
        for iw, w in enumerate(WINDOWS_PX):
            for i, q in enumerate(PERCENTILES):
                d = den[v][iw, i]
                rows.append({
                    "model": model, "variant": v, "window_px": w, "percentile": q,
                    "obs_threshold_mm": obs_thr[i],
                    "FSS": float(1.0 - num[v][iw, i] / d) if d > 0 else np.nan,
                })
    return pd.DataFrame(rows)



def plot_fss_scale(tab: pd.DataFrame, models: list[str], q: int):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for m in models:
        g = tab[(tab.model == m) & (tab.variant == "obs_threshold") & (tab.percentile == q)].sort_values("window_px")
        ax.plot(g["window_px"], g["FSS"], marker="x", label=m)


    ax.set_xticks(WINDOWS_PX)
    ax.set_xticklabels(WINDOWS_PX)
    ax.set_xlabel("Neighbourhood size (pixels)")
    ax.set_ylabel("Fractional Skill Score (FSS)")
    ax.set_title(f"Observed wet-day quantile {q / 100:.2f}", fontsize=10)
    ax.grid(True, ls=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fss_vs_scale_q{q}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():

    if CSV_PATH.exists():
        tab = pd.read_csv(CSV_PATH)
        for q in PERCENTILES:
            plot_fss_scale(tab, list(pd.unique(tab["model"])), q)
        return

    mask_hr = _load_mask(PROCESSING_ROOT / NOTHR / "Swiss_Mask_HR.nc", "TabsD")
    obs = _load_field(PROCESSING_ROOT / NOTHR / "RhiresD_step1_latlon.nc", "RhiresD", mask_hr, clip=True)

    ddim_nc = PROCESSING_ROOT / DDIM_OUT / "L2_ddim_downscaled_test_set_S30_samples10_eta0.0.nc"
    unet_nc = PROCESSING_ROOT / DDIM_OUT / "unet_downscaled_test_set_2015_2023.nc"
    cfm_nc = PROCESSING_ROOT / FM_OUT / "L2_fm_downscaled_test_set_allframes_steps10_samples15.nc"


    cfm = _load_field(cfm_nc, "precip", mask_hr, clip=True)
    sd = _sample_dim(cfm)
    if sd:
        cfm = cfm.isel({sd: slice(0, 10)})


    models = {
        "Bicubic": _load_field(PROCESSING_ROOT / NOTHR / "RhiresD_step3_interp_bicubic.nc", "RhiresD", mask_hr, clip=True),
        "Bilinear": _load_field(PROCESSING_ROOT / NOTHR / "RhiresD_step3_interp_bilinear.nc", "RhiresD", mask_hr, clip=True),
        "UNet": _load_field(unet_nc, "precip", mask_hr, clip=True),
        "DDIM": _load_field(ddim_nc, "precip", mask_hr, clip=True),
        "CFM": cfm,
    }

    mask = _spatial_mask(mask_hr, obs.isel(time=0).shape)
    obs_thr = _wet_percentiles(obs, mask)
    print("Observed thresholds (mm/day):", dict(zip(PERCENTILES, np.round(obs_thr, 3))))

    tab = pd.concat(
        [compute_scores(obs, pred, mask_hr, name, obs_thr) for name, pred in models.items()],
        ignore_index=True,
    )
    tab.to_csv(CSV_PATH, index=False)
    for q in PERCENTILES:
        plot_fss_scale(tab, list(pd.unique(tab["model"])), q)


if __name__ == "__main__":
    main()