from __future__ import annotations

import gc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from plotstyle import add_bottom_legend, apply_paper_style, style_model_line

START = "2015-01-01"

END   = "2023-12-31"


SAMPLE_DIMS = ("member", "sample", "samples")

PROBS = np.linspace(0.01, 0.99, 99)

SCRIPT_PATH    = Path(__file__).resolve()
PAPER_STATS_DIR = SCRIPT_PATH.parent
PROCESSING_ROOT = PAPER_STATS_DIR.parent.parent.parent


VAR_CFG = {
    "temp":   dict(unit="°C",              xlabel="Quantile probability", ylabel="Quantile bias (°C)",                title="Temperature"),
    "precip": dict(unit=r"mm day$^{-1}$", xlabel="Quantile probability", ylabel=r"Quantile bias (mm day$^{-1}$)", title="Precipitation"),
}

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



def plot_qq_plots(out_dir: Path | None = None, npz_dir: Path | None = None, npz_load_dir: Path | None = None) -> plt.Figure:
    if npz_load_dir is None:
        mask_hr = _load_mask(
            PROCESSING_ROOT
            / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc",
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
            "TabsD",
            mask_hr,
        )
        obs_precip = _load_field(
            PROCESSING_ROOT
            / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/RhiresD_step1_latlon.nc",
            "RhiresD",
            mask_hr,
            clip=True,
        )

        bilinear_temp = _load_field(
            PROCESSING_ROOT / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/TabsD_step3_interp_bilinear.nc",
            "TabsD",
            mask_hr,
        )
        bilinear_precip = _load_field(
            PROCESSING_ROOT / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/RhiresD_step3_interp_bilinear.nc",
            "RhiresD",
            mask_hr,
            clip=True,
        )

        sources: dict[str, dict[str, xr.DataArray]] = {
            "temp": {
                "Obs":  obs_temp,
                "Bilinear": bilinear_temp,
                "UNet": _load_field(unet_path, "temp", mask_hr),
                "DDIM": _ddim("L2", "temp"),
                "CFM":  _cfm("L2", "temp"),
            },
            "precip": {
                "Obs":  obs_precip,
                "Bilinear": bilinear_precip,
                "UNet": _load_field(unet_path, "precip", mask_hr, clip=True),
                "DDIM": _ddim("L2", "precip", clip=True),
                "CFM":  _cfm("L2", "precip", clip=True),
            },
        }

    apply_paper_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    panel_letters = {0: "(a)", 1: "(b)"}

    for col, var in enumerate(["temp", "precip"]):
        ax = axes[col]
        cfg = VAR_CFG[var]
        if npz_load_dir is not None:
            npz = np.load(Path(npz_load_dir) / f"quantile_bias_{var}.npz")
            probs = npz["probs"]
            bias_dict = {k: npz[k] for k in npz.files if k != "probs"}
        else:
            var_sources = sources[var]
            obs_vals = _pool(var_sources["Obs"])
            obs_quantiles = np.quantile(obs_vals, PROBS)
            probs = PROBS
            bias_dict = {}
            for label, da in var_sources.items():
                if label == "Obs":
                    continue
                bias_dict[label] = np.quantile(_pool(da), PROBS) - obs_quantiles
            if npz_dir is not None:
                Path(npz_dir).mkdir(parents=True, exist_ok=True)
                np.savez(Path(npz_dir) / f"quantile_bias_{var}.npz", probs=PROBS, **bias_dict)
            del var_sources, obs_vals, obs_quantiles
            gc.collect()

        for label, bias in bias_dict.items():
            style = style_model_line(label)
            ax.plot(probs, bias, label=label, **style)

        ax.axhline(0, color="#444444", lw=1.2, ls="--", zorder=1)


        ax.set_xlabel(cfg["xlabel"])
        ax.set_ylabel(cfg["ylabel"])
        ax.set_title(cfg["title"])
        ax.grid(True, linestyle="--", linewidth=0.8, alpha=0.5)

        ax.text(
            0.02, 0.97, panel_letters[col],
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=18, fontweight="bold",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    add_bottom_legend(fig, handles, labels, ncol=len(labels))
    fig.subplots_adjust(bottom=0.22, wspace=0.25)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "fig_07.pdf", dpi=300, bbox_inches="tight")

    return fig


def main() -> None:
    out_dir = PAPER_STATS_DIR / "Figures"
    npz_dir = PAPER_STATS_DIR / "Bias_NPZ"
    plot_qq_plots(out_dir=out_dir, npz_dir=npz_dir)


if __name__ == "__main__":
    main()
