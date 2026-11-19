from __future__ import annotations

import gc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

START = "2015-01-01"
END   = "2023-12-31"
SAMPLE_DIMS = ("member", "sample", "samples")
EPS   = 1e-30
NBINS = 50
QLO   = 0.01
QHI   = 0.99

SCRIPT_PATH    = Path(__file__).resolve()
PAPER_STATS_DIR = SCRIPT_PATH.parent
PROCESSING_ROOT = PAPER_STATS_DIR.parent.parent.parent

MODEL_STYLES = {
    "UNet": dict(color="#CC79A7", ls=(0, (7, 2, 1, 2)), lw=2.3, alpha=0.85, zorder=5),
    "DDIM": dict(color="red",    ls="-",                lw=3.0, alpha=1.0,  zorder=7),
    "CFM":  dict(color="green",  ls="-",                lw=3.0, alpha=0.85, zorder=6),
}

VAR_CFG = {
    "temp": dict(xlabel="tas (°C)",    title="Temperature"),
    "precip": dict(xlabel="pr (mm/day)", title="Precipitation"),
}

plt.rcParams.update(
    {
        "text.usetex":      False,
        "font.family":      "serif",
        "font.serif":       ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.titlesize":  13,
        "axes.labelsize":  11,
        "legend.fontsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "figure.dpi":      150,
    }
)


def _load_field(
    path: Path,
    var: str,
    mask: xr.DataArray | None = None,
    clip: bool = False,
) -> xr.DataArray:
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


def _pool(da: xr.DataArray) -> np.ndarray:


    vals = np.asarray(da.values, dtype=np.float32).ravel()
    return vals[np.isfinite(vals)]


def _quantile_range(da: xr.DataArray) -> tuple[float, float] | None:
    vals = _pool(da)
    if vals.size == 0:
        return None
    lo, hi = np.quantile(vals, [QLO, QHI])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    return float(lo), float(hi if hi > lo else lo + 1e-6)


def _hist_logpdf(
    vals: np.ndarray,
    bins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    if vals.size < 2:
        return None
    pdf, edges = np.histogram(vals, bins=bins, density=True)
    x = 0.5 * (edges[:-1] + edges[1:])
    return x, np.log(np.maximum(pdf, EPS))



def plot_delta_pdfs(out_dir: Path | None = None) -> plt.Figure:

    mask_lr = _load_mask(
        PROCESSING_ROOT / "Downscaling_Models/Dataset_Setup_I_Chronological_12km/Swiss_Mask_LR.nc",
        "TabsD",
    )
    mask_hr = _load_mask(
        PROCESSING_ROOT / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc",
        "TabsD",
    )

    unet_path = (
        PROCESSING_ROOT
        / "Downscaling_Models/DDIM_conditional_simplified/DDIM_downscaled_outputs"
        / "unet_downscaled_test_set_2015_2023.nc"
    )

    def _cfm(suffix: str, var: str, clip: bool = False) -> xr.DataArray:
        p = (
            PROCESSING_ROOT
            / "Downscaling_Models/FM_conditional_simplified/FM_downscaled_outputs"
            / f"{suffix}_fm_downscaled_test_set_allframes_steps10_samples15.nc"
        )
        return _limit_samples(_load_field(p, var, mask_hr, clip=clip), 10)

    def _ddim(suffix: str, var: str, clip: bool = False) -> xr.DataArray:
        p = (
            PROCESSING_ROOT
            / "Downscaling_Models/DDIM_conditional_simplified/DDIM_downscaled_outputs"
            / f"{suffix}_ddim_downscaled_test_set_S30_samples10_eta0.0.nc"
        )
        return _limit_samples(_load_field(p, var, mask_hr, clip=clip), 10)

    obs_temp = _load_field(
        PROCESSING_ROOT / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/TabsD_step1_latlon.nc",
        "TabsD", mask_hr,
    )
    obs_precip = _load_field(
        PROCESSING_ROOT / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/RhiresD_step2_coarse.nc",
        "RhiresD", mask_lr, clip=True,
    )

    sources: dict[str, dict[str, xr.DataArray]] = {
        "temp": {
            "Obs":  obs_temp,
            "UNet": _load_field(unet_path, "temp", mask_hr),
            "DDIM": _ddim("L2", "temp"),
            "CFM":  _cfm("L2", "temp"),
        },
        "precip": {
            "Obs":  obs_precip,
            "UNet": _load_field(unet_path, "precip", mask_hr, clip=True),
            "DDIM": _ddim("L2", "precip", clip=True),
            "CFM":  _cfm("L2", "precip", clip=True),
        },
    }



    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    panel_letters = {0: "(a)", 1: "(b)"}

    for col, var in enumerate(["temp", "precip"]):
        ax = axes[col]
        cfg = VAR_CFG[var]
        var_sources = sources[var]

        ranges = [_quantile_range(da) for da in var_sources.values()]
        ranges = [r for r in ranges if r is not None]
        if not ranges:
            continue
        x_lo = min(lo for lo, _ in ranges)
        x_hi = max(hi for _, hi in ranges)
        bins = np.linspace(x_lo, x_hi, NBINS + 1, dtype=np.float32)


        obs_vals = _pool(var_sources["Obs"])
        obs_out  = _hist_logpdf(obs_vals, bins)
        if obs_out is None:
            continue
        _, logpdf_obs = obs_out


        ax.axhline(0.0, color="black", lw=1.4, ls="--", zorder=3)

        for label, da in var_sources.items():
            if label == "Obs":
                continue
            vals = _pool(da)
            out  = _hist_logpdf(vals, bins)
            if out is None:
                continue
            x, logpdf = out
            delta = logpdf - logpdf_obs
            sty = MODEL_STYLES.get(label, {})
            ax.step(
                x, delta,
                where="mid",
                label=label,
                solid_capstyle="round",
                solid_joinstyle="round",
                antialiased=True,
                **sty,
            )



        ax.set_xlabel(cfg["xlabel"], fontsize=11)
        ax.set_ylabel("Δ ln(PDF)" if col == 0 else "", fontsize=11)
        ax.set_title(f"{cfg['title']}: Δ ln(PDF) vs OBS (2015–2023)", fontsize=12)
        ax.set_xlim(x_lo, x_hi)


        ax.grid(True, which="major", alpha=0.18, linestyle="--", linewidth=0.8)
        ax.minorticks_on()
        ax.grid(True, which="minor", alpha=0.08, linestyle=":", linewidth=0.6)

        ax.text(
            0.02, 0.97, panel_letters[col],
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=13, fontweight="bold",
        )



        del var_sources, ranges, bins, obs_vals, obs_out
        gc.collect()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        frameon=True,
        fontsize=13,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.subplots_adjust(bottom=0.22, wspace=0.15)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "delta_logpdf_SR.png", dpi=300, bbox_inches="tight")

    return fig


def main() -> None:
    out_dir = PAPER_STATS_DIR / "Figures"
    plot_delta_pdfs(out_dir=out_dir)
    plt.show()


if __name__ == "__main__":
    main()
