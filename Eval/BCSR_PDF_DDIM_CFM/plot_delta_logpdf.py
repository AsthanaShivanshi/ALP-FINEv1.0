from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


BC_FAMILIES = ["EQM", "CDF-t", "dOTC"]

STAGES = [
    ("Bilinear",       "{bc} + Bilinear",                "cfm"),
    ("+ U-Net",        "{bc} + Bilinear + U-Net",        "cfm"),
    ("+ U-Net + DDIM", "{bc} + Bilinear + U-Net + DDIM", "ddim"),
    ("+ U-Net + CFM",  "{bc} + Bilinear + U-Net + CFM",  "cfm"),
]

FAMILY_COLOR = {
    "EQM":   "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC":  "#009E73",
}
DDIM_COLOR = "#CC79A7"

STAGE_STYLE = [
    dict(ls="--",              lw=1.5, shade=0.38,                                              zorder=4),
    dict(ls=(0,(5,1,1,1)),    lw=1.6, shade=0.08,                                              zorder=5),
    dict(ls="-",               lw=1.6, shade=0.00, color=DDIM_COLOR, marker="^", markevery=6, markersize=5.0, zorder=6),
    dict(ls="-",               lw=1.7, shade=0.00, marker="D",  markevery=6, markersize=4.0,    zorder=7),
]

FS_LABEL     = "fine-scale EQM"
PANEL_ORDER  = ["pr", "tas"]
PANEL_XLABEL = {"pr": "pr (mm/day)", "tas": "tas (°C)"}

NPZ_DIR = Path(__file__).parent

OUT = NPZ_DIR / "delta_logpdf_facet_bc_all_models_from_npz.pdf"


def _safe_key(label: str) -> str:
    return (
        label.replace(" ", "_")
             .replace("+", "plus")
             .replace("-", "_")
             .replace("(", "")
             .replace(")", "")
             .replace(".", "")
    )


def _lighten(hex_color: str, frac: float) -> tuple:
    rgb = np.asarray(mcolors.to_rgb(hex_color))
    return tuple(rgb + (1.0 - rgb) * float(frac))


def load_npz(var: str) -> dict[str, np.ndarray]:
    path = NPZ_DIR / f"delta_logpdf_{var}.npz"
    if not path.exists():
        raise FileNotFoundError(f"NPZ file not found: {path}")
    return dict(np.load(path))



plt.rcParams.update(
    {
        "text.usetex":           False,
        "font.family":           "serif",
        "font.serif":            ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset":      "stix",
        "axes.titlesize":        10,
        "axes.labelsize":        9,
        "xtick.labelsize":       8.5,
        "ytick.labelsize":       8.5,
        "legend.fontsize":       8.5,
        "legend.title_fontsize": 9,
        "axes.titleweight":      "bold",
        "axes.linewidth":        0.8,
        "xtick.major.width":     0.8,
        "ytick.major.width":     0.8,
        "xtick.minor.width":     0.5,
        "ytick.minor.width":     0.5,
        "figure.dpi":            150,
        "savefig.dpi":           300,
        "pdf.fonttype":          42,
        "ps.fonttype":           42,
    }
)


col_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

fig, axes = plt.subplots(
    len(BC_FAMILIES),
    len(PANEL_ORDER),
    figsize=(7.2, 9.0),
    sharex="col",
    sharey="row",
)
axes = np.atleast_2d(axes)

for row, var in enumerate(PANEL_ORDER):
    data = load_npz(var)

    x_ref = data["bins_center"]



    fs_key = _safe_key(FS_LABEL) + "_delta_log_pdf"
    fs_delta = (data[_safe_key(FS_LABEL) + "_x"], data[fs_key]) if fs_key in data else None

    for col, bc in enumerate(BC_FAMILIES):
        ax = axes[col, row]

        ax.axhline(0.0, color="black", lw=1.0, ls="--", zorder=2)

        if fs_delta is not None:
            ax.step(
                fs_delta[0], fs_delta[1],
                where="mid",
                color="0.45",
                ls=(0, (4, 2)),
                lw=1.2,
                zorder=3,
                antialiased=True,
            )

        for si, (_stage_label, tmpl, _src) in enumerate(STAGES):
            label    = tmpl.format(bc=bc)
            safe     = _safe_key(label)
            delta_key = f"{safe}_delta_log_pdf"
            x_key    = f"{safe}_x"

            if delta_key not in data:
                continue

            x     = data.get(x_key, x_ref)
            delta = data[delta_key]
            sty   = STAGE_STYLE[si]

            line_color = sty.get("color", _lighten(FAMILY_COLOR[bc], sty["shade"]))
            mk = {k: sty[k] for k in ("marker", "markevery", "markersize") if k in sty}

            ax.step(
                x, delta,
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
            ax.set_title(PANEL_XLABEL[var], fontweight="bold")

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

        if row == 0:
            ax.set_ylabel(r"$\Delta\,\ln(\mathrm{PDF})$")

        ax.grid(True, which="major", alpha=0.18, linestyle="--", linewidth=0.8)
        ax.minorticks_on()
        ax.grid(True, which="minor", alpha=0.08, linestyle=":", linewidth=0.6)

        letter = col_letters[col * len(PANEL_ORDER) + row]
        ax.text(
            0.03, 0.97, letter,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=8, fontweight="bold",
        )


legend_handles = []
for si, (stage_label, _tmpl, _src) in enumerate(STAGES):
    sty = STAGE_STYLE[si]
    legend_handles.append(
        Line2D(
            [0], [0],
            color=sty.get("color", "0.25"),
            ls=sty["ls"],
            lw=sty["lw"],
            marker=sty.get("marker", None),
            markersize=sty.get("markersize", 4),
            label=stage_label,
        )
    )
legend_handles.append(
    Line2D([0], [0], color="0.45", ls=(0, (4, 2)), lw=1.2, label=FS_LABEL)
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
    bbox_to_anchor=(0.5, 0.01),
)

fig.subplots_adjust(
    bottom=0.11, top=0.97,
    wspace=0.10, hspace=0.10,
    left=0.16,   right=0.97,
)


fig.savefig(OUT, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {OUT}")
