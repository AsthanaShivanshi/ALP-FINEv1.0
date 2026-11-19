from __future__ import annotations

import gc
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D

import config

from load_pooled_CFM import (
    _subset_years,
    apply_mask_exact,
    load_all_pooled_masked as load_all_pooled_masked_CFM,
)
from load_pooled_DDIM import (
    load_all_pooled_masked as load_all_pooled_masked_DDIM,
)
from plotstyle import save_figure, style_axis



eval_start, eval_end = 2015, 2023
obs_label = "OBS (spatial analysis)"
EPS = 1e-30

NBINS = 50
QLO = 0.01
QHI = 0.99

base = Path(config.BASE_DIR) / "sasthana/Downscaling"
ens_root_cfm  = base / "GCM_pipeline_simplified/ALP-FINEv1.0/EnsPooled_CFM"
ens_root_ddim = base / "GCM_pipeline_simplified/ALP-FINEv1.0/EnsPooled_DDIM"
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

npz_dir = base / "Processing_and_Analysis_Scripts/MSE_Analysis_Simplified/BCSR_PDF_DDIM_CFM"


def _safe_key(label: str) -> str:
    return (
        label.replace(" ", "_")
             .replace("+", "plus")
             .replace("-", "_")
             .replace("(", "")
             .replace(")", "")
             .replace(".", "")
    )

FAMILY_COLOR = {
    "EQM": "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC": "#009E73",
}

DDIM_COLOR = "#CC79A7"  # purple/pink — distinct from all BC family colors



STAGES = [
    ("Bilinear",       "{bc} + Bilinear",            "cfm"),
    ("+ U-Net",        "{bc} + Bilinear + U-Net",    "cfm"),
    ("+ U-Net + DDIM", "{bc} + Bilinear + U-Net + DDIM", "ddim"),
    ("+ U-Net + CFM",  "{bc} + Bilinear + U-Net + CFM",  "cfm"),
]

STAGE_STYLE = [
    dict(ls=":",  lw=1.3, shade=0.50,                                              zorder=4),  # Bilinear
    dict(ls="-.", lw=1.5, shade=0.25,                                              zorder=5),  # +U-Net
    dict(ls="-",  lw=1.7, shade=0.00, color=DDIM_COLOR,                           zorder=6),  # +DDIM: solid
    dict(ls="-",  lw=1.9, shade=0.00, marker="*", markevery=6, markersize=5,      zorder=7),  # +CFM: stars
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
        "axes.titlesize":        9,
        "axes.labelsize":        8,
        "xtick.labelsize":       7.5,
        "ytick.labelsize":       7.5,
        "legend.fontsize":       8,
        "legend.title_fontsize": 8,
        "axes.titleweight":      "bold",
        "axes.linewidth":        0.7,
        "xtick.major.width":     0.7,
        "ytick.major.width":     0.7,
        "xtick.minor.width":     0.5,
        "ytick.minor.width":     0.5,
        "lines.linewidth":       1.2,
        "figure.dpi":            150,
        "savefig.dpi":           300,
        "pdf.fonttype":          42,
        "ps.fonttype":           42,
    }
)

panel_order = ["pr", "tas"]

fig, axes = plt.subplots(
    len(BC_FAMILIES),
    len(panel_order),
    figsize=(5.0, 9.5),
    sharex="col",
    sharey="row",
)
axes = np.atleast_2d(axes)

col_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

for row, var in enumerate(panel_order):
    cfg = OBS_CFG[var]

    loaded_cfm = load_all_pooled_masked_CFM(
        ens_root=ens_root_cfm,
        mask_hr_file=mask_file,
        mask_hr_var="TabsD",
        eval_start=eval_start,
        eval_end=eval_end,
        variables=[var],
    )
    loaded_ddim = load_all_pooled_masked_DDIM(
        ens_root=ens_root_ddim,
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
            loaded_cfm.hr_mask,
        ).load()

    # Merge all baselines: deterministic + CFM from CFM loader, DDIM from DDIM loader
    merged_data: dict[str, xr.DataArray] = {}
    merged_data.update(loaded_cfm.data.get(var, {}))
    for label, da in loaded_ddim.data.get(var, {}).items():
        if label not in merged_data:
            merged_data[label] = da

    all_labels = list(dict.fromkeys(
        list(loaded_cfm.data.get(var, {}).keys()) +
        list(loaded_ddim.data.get(var, {}).keys())
    ))

    items: list[tuple[str, xr.DataArray]] = [(obs_label, obs_da)]
    for baseline in all_labels:
        da = merged_data.get(baseline)
        if da is not None:
            items.append((baseline, da))


    ranges: list[tuple[float, float]] = []
    for _, da in items:
        mm = _finite_quantile_range(da)
        if mm is not None:
            ranges.append(mm)

    if not ranges:
        del loaded_cfm, loaded_ddim, obs_da, items, merged_data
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
        del loaded_cfm, loaded_ddim, obs_da, items, merged_data, curves, ranges, bins
        gc.collect()
        continue
    x_obs, y_obs = obs_curve

    npz_data: dict[str, np.ndarray] = {
        "bins_center": x_obs,
        "obs_log_pdf": y_obs,
    }
    for lbl, (xc, yc) in curves.items():
        if lbl == obs_label:
            continue
        k = _safe_key(lbl)
        npz_data[f"{k}_x"] = xc
        npz_data[f"{k}_delta_log_pdf"] = yc - y_obs
    npz_dir.mkdir(parents=True, exist_ok=True)
    np.savez(npz_dir / f"delta_logpdf_{var}.npz", **npz_data)

    fs_delta = None
    if FS_LABEL in curves:
        xf, yf = curves[FS_LABEL]
        fs_delta = (xf, yf - y_obs)

    for col, bc in enumerate(BC_FAMILIES):
        ax = axes[col, row]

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

        for si, (_stage_label, tmpl, _src) in enumerate(STAGES):
            label = tmpl.format(bc=bc)
            if label not in curves:
                continue
            x, y = curves[label]
            sty = STAGE_STYLE[si]
            line_color = sty.get("color", _lighten(FAMILY_COLOR[bc], sty["shade"]))
            mk = {k: sty[k] for k in ("marker", "markevery", "markersize") if k in sty}
            ax.step(
                x,
                y - y_obs,
                where="mid",
                color=line_color,
                ls=sty["ls"],
                lw=sty["lw"],
                zorder=sty["zorder"],
                solid_capstyle="round",
                solid_joinstyle="round",
                antialiased=True,
                **mk,
            )

        if col == 0:
            ax.set_title(cfg["xlabel"], fontweight="bold")

        if row == 0:
            ax.annotate(
                bc,
                xy=(-0.38, 0.5),
                xycoords="axes fraction",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color=FAMILY_COLOR[bc],
                rotation=0,
                annotation_clip=False,
            )

        xlabel = cfg["xlabel"] if col == len(BC_FAMILIES) - 1 else None
        ylabel = r"$\Delta\,\ln(\mathrm{PDF})$" if row == 0 else None
        style_axis(ax, xlabel=xlabel, ylabel=ylabel, grid=False)

        ax.grid(True, which="major", alpha=0.18, linestyle="--", linewidth=0.8)
        ax.minorticks_on()
        ax.grid(True, which="minor", alpha=0.08, linestyle=":", linewidth=0.6)

        letter = col_letters[col * len(panel_order) + row]
        ax.text(
            0.03,
            0.97,
            letter,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            fontweight="bold",
        )

    del loaded_cfm, loaded_ddim, obs_da, items, merged_data, curves, ranges, bins
    gc.collect()



legend_handles = []
for si, (stage_label, _tmpl, _src) in enumerate(STAGES):
    sty = STAGE_STYLE[si]
    legend_color = sty.get("color", "0.25")
    legend_handles.append(
        Line2D(
            [0], [0],
            color=legend_color,
            ls=sty["ls"],
            lw=sty["lw"],
            marker=sty.get("marker", None),
            markersize=sty.get("markersize", 4),
            label=stage_label,
        )
    )
legend_handles.append(
    Line2D([0], [0], color="0.55", ls=(0, (4, 2)), lw=0.9, label=FS_LABEL)
)

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    frameon=True,
    fancybox=False,
    edgecolor="0.75",
    facecolor="white",
    framealpha=0.95,
    fontsize=8,
    handlelength=2.5,
    handletextpad=0.5,
    columnspacing=1.2,
    bbox_to_anchor=(0.5, 0.0),
)

fig.subplots_adjust(bottom=0.12, top=0.97, wspace=0.08, hspace=0.10, left=0.23, right=0.97)

suffix = "delta_logpdf_facet_bc_all_models"


out = base / f"Processing_and_Analysis_Scripts/MSE_Analysis_Simplified/BCSR_PDF_DDIM_CFM/{suffix}.pdf"


out.parent.mkdir(parents=True, exist_ok=True)
save_figure(fig, out)
plt.close(fig)
