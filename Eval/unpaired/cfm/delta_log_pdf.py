from __future__ import annotations

import gc
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D

import config

from load_pooled import (
    ROW_ORDER,
    _subset_years,
    apply_mask_exact,
    load_all_pooled_masked,
)
from plotstyle import save_figure, style_axis


#######
eval_start, eval_end = 2015, 2023
obs_label = "OBS (spatial analysis)"
EPS = 1e-30

NBINS = 50
QLO = 0.01
QHI = 0.99

base = Path(config.BASE_DIR) / "sasthana/Downscaling"
ens_root = base / "GCM_pipeline_simplified/ALP-FINEv1.0/EnsPooled_CFM"
mask_file = base / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/Swiss_Mask_HR.nc"

OBS_CFG = {
    "pr": {
        "file": base / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/RhiresD_step1_latlon.nc",
        "var": "RhiresD",
        "xlabel": "pr (mm/day)",
    },
    "tas": {
        "file": base / "Downscaling_Models/Dataset_Setup_I_Chronological_12km_No_Threshold/TabsD_step1_latlon.nc",
        "var": "TabsD",
        "xlabel": "tas (°C)",
    },
}


BC_FAMILIES = ["EQM", "CDF-t", "dOTC"]

FAMILY_COLOR = {
    "EQM": "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC": "#009E73",
}



STAGES = [
    ("Bilinear", "{bc} + Bilinear"),
    ("+ U-Net", "{bc} + Bilinear + U-Net"),
    ("+ U-Net + CFM", "{bc} + Bilinear + U-Net + CFM"),
]



STAGE_STYLE = [
    dict(ls=":", lw=1.3, shade=0.50, zorder=4),
    dict(ls="-.", lw=1.5, shade=0.25, zorder=5),
    dict(ls="-", lw=1.9, shade=0.00, zorder=6),
]

FS_LABEL = "fine-scale EQM" 


def _lighten(hex_color: str, frac: float) -> tuple[float, float, float]:
    """Blend a color toward white; frac=0 keeps it, frac=1 is white."""
    rgb = np.asarray(mcolors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * float(frac))


def _sanitize_obs(da: xr.DataArray, var: str) -> xr.DataArray:
    da = da.squeeze(drop=True)
    if var == "pr":
        da = da.clip(min=0)
    return da


def _values(da: xr.DataArray) -> np.ndarray:
    vals = np.asarray(da.values, dtype=np.float32).ravel()
    return vals[np.isfinite(vals)]


def _finite_quantile_range(
    da: xr.DataArray,
    qlo: float = QLO,
    qhi: float = QHI,
) -> tuple[float, float] | None:
    vals = _values(da)
    if vals.size == 0:
        return None

    lo, hi = np.quantile(vals, [qlo, qhi])
    if not np.isfinite(lo) or not np.isfinite(hi):
        return None
    if lo == hi:
        hi = lo + 1e-6
    return float(lo), float(hi)


def _hist_logpdf(values: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if values.size < 2:
        return None
    pdf, edges = np.histogram(values, bins=bins, density=True)
    x = 0.5 * (edges[:-1] + edges[1:])
    return x, np.log(np.maximum(pdf, EPS))


plt.rcParams.update(
    {
        "text.usetex":           False,
        "font.family":           "serif",
        "font.serif":            ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset":      "stix",
        "axes.titlesize":        15,
        "axes.labelsize":        13,
        "xtick.labelsize":       13,
        "ytick.labelsize":       13,
        "legend.fontsize":       15,
        "legend.title_fontsize": 15,
        "axes.titleweight":      "bold",
        "figure.dpi":            150,
        "savefig.dpi":           1500,
        "pdf.fonttype":          42,
        "ps.fonttype":           42,
    }
)

panel_order = ["pr", "tas"]

fig, axes = plt.subplots(
    len(panel_order),
    len(BC_FAMILIES),
    figsize=(16, 9),
    sharex="row",
    sharey="row",
)
axes = np.atleast_2d(axes)

col_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

for row, var in enumerate(panel_order):
    cfg = OBS_CFG[var]

    loaded = load_all_pooled_masked(
        ens_root=ens_root,
        mask_hr_file=mask_file,
        mask_hr_var="TabsD",
        eval_start=eval_start,
        eval_end=eval_end,
        variables=[var],
    )

    with xr.open_dataset(Path(cfg["file"])) as ds_obs:
        obs_da = ds_obs[cfg["var"]]
        obs_da = apply_mask_exact(
            _subset_years(_sanitize_obs(obs_da, var), eval_start, eval_end),
            loaded.hr_mask,
        ).load()

    items: list[tuple[str, xr.DataArray]] = [(obs_label, obs_da)]
    for baseline in ROW_ORDER:
        da = loaded.data.get(var, {}).get(baseline)
        if da is not None:
            items.append((baseline, da))


    ranges: list[tuple[float, float]] = []
    for _, da in items:
        mm = _finite_quantile_range(da)
        if mm is not None:
            ranges.append(mm)

    if not ranges:
        del loaded, obs_da, items
        gc.collect()
        continue

    x_lo = min(lo for lo, _ in ranges)
    x_hi = max(hi for _, hi in ranges)
    if x_lo == x_hi:
        x_hi = x_lo + 1e-6

    bins = np.linspace(x_lo, x_hi, NBINS + 1, dtype=np.float32)

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    obs_curve: tuple[np.ndarray, np.ndarray] | None = None
    for label, da in items:
        out = _hist_logpdf(_values(da), bins)
        if out is None:
            continue
        curves[label] = out
        if label == obs_label:
            obs_curve = out

    if obs_curve is None:
        del loaded, obs_da, items, curves, ranges, bins
        gc.collect()
        continue
    x_obs, y_obs = obs_curve

    fs_delta = None
    if FS_LABEL in curves:
        xf, yf = curves[FS_LABEL]
        fs_delta = (xf, yf - y_obs)

    for col, bc in enumerate(BC_FAMILIES):
        ax = axes[row, col]

        ax.axhline(0.0, color="black", lw=1.4, ls="--", zorder=2)

        if fs_delta is not None:
            ax.step(
                fs_delta[0],
                fs_delta[1],
                where="mid",
                color="0.55",
                ls=(0, (4, 2)),
                lw=0.9,
                zorder=3,
                antialiased=True,
            )


        for si, (_stage_label, tmpl) in enumerate(STAGES):
            label = tmpl.format(bc=bc)
            if label not in curves:
                continue
            x, y = curves[label]
            sty = STAGE_STYLE[si]
            ax.step(
                x,
                y - y_obs,
                where="mid",
                color=_lighten(FAMILY_COLOR[bc], sty["shade"]),
                ls=sty["ls"],
                lw=sty["lw"],
                zorder=sty["zorder"],
                solid_capstyle="round",
                solid_joinstyle="round",
                antialiased=True,
            )

        if row == 0:
            ax.set_title(bc, fontweight="bold", color=FAMILY_COLOR[bc])

        xlabel = cfg["xlabel"]
        ylabel = r"$\Delta\,\ln(\mathrm{PDF})$" if col == 0 else None
        style_axis(ax, xlabel=xlabel, ylabel=ylabel, grid=False)

        ax.grid(True, which="major", alpha=0.18, linestyle="--", linewidth=0.8)
        ax.minorticks_on()
        ax.grid(True, which="minor", alpha=0.08, linestyle=":", linewidth=0.6)

        letter = col_letters[row * len(BC_FAMILIES) + col]
        ax.text(
            0.02,
            0.97,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=14,
            fontweight="bold",
        )

    del loaded, obs_da, items, curves, ranges, bins
    gc.collect()



legend_handles = [Line2D([0], [0], color="black", ls="--", lw=1.4, label="OBS (Δ = 0)")]
for si, (stage_label, _tmpl) in enumerate(STAGES):
    sty = STAGE_STYLE[si]
    legend_handles.append(
        Line2D([0], [0], color="0.25", ls=sty["ls"], lw=sty["lw"], label=stage_label)
    )
legend_handles.append(
    Line2D([0], [0], color="0.55", ls=(0, (4, 2)), lw=0.9, label=FS_LABEL)
)

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=len(legend_handles),
    frameon=True,
    fancybox=False,
    edgecolor="0.75",
    facecolor="white",
    framealpha=0.95,
    fontsize=15,
    handlelength=3.5,
    handletextpad=0.8,
    columnspacing=2.0,
    bbox_to_anchor=(0.5, -0.01),
)

fig.suptitle(
    r"$\Delta\,\ln(\mathrm{PDF})$ vs.\ OBS",
    y=0.98,
    fontsize=18,
    fontweight="bold",
)
fig.subplots_adjust(bottom=0.12, top=0.92, wspace=0.12, hspace=0.18, left=0.08, right=0.98)

suffix = "delta_logpdf_facet_bc"


out = base / f"Processing_and_Analysis_Scripts/MSE_Analysis_Simplified/BCSR_Stats/Figures/{suffix}.pdf"


out.parent.mkdir(parents=True, exist_ok=True)
save_figure(fig, out)
plt.close(fig)
