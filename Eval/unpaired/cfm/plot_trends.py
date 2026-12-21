from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from plotstyle import apply_paper_style


plt.rcParams.update({
    "text.usetex":        False,
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset":   "dejavusans",
    "axes.unicode_minus": False,
    "axes.labelsize":     22,
    "xtick.labelsize":    21,
    "ytick.labelsize":    21,
    "axes.titlesize":     24,
    "axes.titleweight":   "normal",
    "figure.dpi":         300,
    "savefig.dpi":        400,
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})

BASELINE_LABEL = "Swiss coarse"

SR_ROWS = ["Bilinear", "U-Net", "CFM", "fine-scale EQM"]
BC_COLS = ["EQM", "CDF-t", "dOTC"]

MODEL_KEY = {
    ("Bilinear",       "EQM"):   "EQM + Bilinear",
    ("Bilinear",       "CDF-t"): "CDF-t + Bilinear",
    ("Bilinear",       "dOTC"):  "dOTC + Bilinear",
    ("U-Net",          "EQM"):   "EQM + Bilinear + U-Net",
    ("U-Net",          "CDF-t"): "CDF-t + Bilinear + U-Net",
    ("U-Net",          "dOTC"):  "dOTC + Bilinear + U-Net",
    ("CFM",            "EQM"):   "EQM + Bilinear + U-Net + CFM",
    ("CFM",            "CDF-t"): "CDF-t + Bilinear + U-Net + CFM",
    ("CFM",            "dOTC"):  "dOTC + Bilinear + U-Net + CFM",
    ("fine-scale EQM", "EQM"):   "fine-scale EQM",
}


def read_trend_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "method"})
    elif "method" not in df.columns:
        df = df.rename(columns={df.columns[0]: "method"})
    df["method"] = df["method"].astype(str).str.strip()
    return df


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"None of {candidates} found in {list(df.columns)}")


def prepare_series(df: pd.DataFrame, candidates: list[str]):
    col = pick_column(df, candidates)
    series = df.set_index("method")[col].astype(float)
    matches = [n for n in series.index
               if "baseline" in n.lower() or "coarse" in n.lower()
               or n == BASELINE_LABEL]
    if not matches:
        raise ValueError("Could not identify the coarse baseline.")
    return series, float(series.loc[matches[0]])


def _build_deviation_matrix(series, baseline, sr_rows, bc_cols, model_key):
    mat = np.full((len(sr_rows), len(bc_cols)), np.nan)
    for r, sr in enumerate(sr_rows):
        for c, bc in enumerate(bc_cols):
            key = model_key.get((sr, bc))
            if key:
                val = series.get(key, np.nan)
                if np.isfinite(val):
                    mat[r, c] = val - baseline
    return mat


def _draw_heatmap(ax, mat, sr_rows, bc_cols, cmap_name, fmt,
                  title, cbar_label, fig):
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="0.88")

    finite = mat[np.isfinite(mat)]
    absmax = max(abs(finite.min()), abs(finite.max()), 1e-6) if finite.size else 1.0
    norm = TwoSlopeNorm(vmin=-absmax, vcenter=0, vmax=absmax)

    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    # hatch N/A cells
    for r in range(len(sr_rows)):
        for c in range(len(bc_cols)):
            if not np.isfinite(mat[r, c]):
                ax.add_patch(matplotlib.patches.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1,
                    fill=False, hatch="////",
                    edgecolor="0.70", linewidth=0, zorder=2))

    for r in range(len(sr_rows)):
        for c in range(len(bc_cols)):
            val = mat[r, c]
            if not np.isfinite(val):
                continue   # leave empty — hatch already marks it
            bg = cmap(norm(val))
            lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
            txt_color = "white" if lum < 0.45 else "black"
            ax.text(c, r, fmt.format(val),
                    ha="center", va="center",
                    fontsize=19, fontweight="bold", color=txt_color)

    ax.set_xticks(range(len(bc_cols)))
    ax.set_xticklabels(bc_cols, fontsize=22)
    ax.set_yticks(range(len(sr_rows)))
    ax.set_yticklabels(sr_rows, fontsize=22)
    ax.set_xlabel("BC method", fontsize=22, labelpad=8)
    ax.set_title(title, pad=12, fontsize=24)

    ax.set_xticks(np.arange(len(bc_cols)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(sr_rows)) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=0)
    ax.spines[:].set_visible(False)

    cbar = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.03)
    cbar.set_label(cbar_label, fontsize=20)
    cbar.ax.tick_params(labelsize=19)
    cbar.ax.axhline(0, color="black", linewidth=0.8, linestyle="--")


def plot_trends(
    pr_path: Path,
    tas_path: Path,
    output_path=None,
    show: bool = False,
):
    pr_path  = Path(pr_path)
    tas_path = Path(tas_path)

    pr_df  = read_trend_table(pr_path)
    tas_df = read_trend_table(tas_path)

    pr_raw,  pr_bl  = prepare_series(pr_df,  ["period_change_pct",  "trend_change_pct",  "trend_change"])
    tas_raw, tas_bl = prepare_series(tas_df, ["period_change_abs",  "trend_change_abs",  "trend_change"])

    tas_mat = _build_deviation_matrix(tas_raw, tas_bl, SR_ROWS, BC_COLS, MODEL_KEY)
    pr_mat  = _build_deviation_matrix(pr_raw,  pr_bl,  SR_ROWS, BC_COLS, MODEL_KEY)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    _draw_heatmap(axes[0], tas_mat, SR_ROWS, BC_COLS,
                  cmap_name="RdBu_r",
                  fmt="{:+.2f}",
                  title=" (a) Temperature",
                  cbar_label=r"$\Delta T_\mathrm{model} - \Delta T_\mathrm{coarse}$  (°C)",
                  fig=fig)
    axes[0].text(0.5, -0.26,
                 f"Coarse RegCM5.0 trend: $\\Delta T$ = {tas_bl:+.2f} °C",
                 transform=axes[0].transAxes, ha="center",
                 fontsize=20, color="0.40")

    _draw_heatmap(axes[1], pr_mat, SR_ROWS, BC_COLS,
                  cmap_name="BrBG",
                  fmt="{:+.1f}",
                  title=" (b) Precipitation",
                  cbar_label=r"$\Delta P_\mathrm{model} - \Delta P_\mathrm{coarse}$  (pp)",
                  fig=fig)
    axes[1].text(0.5, -0.26,
                 f"Coarse RegCM5.0 trend: $\\Delta P$ = {pr_bl:+.1f} %",
                 transform=axes[1].transAxes, ha="center",
                 fontsize=20, color="0.40")

    fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.22, wspace=0.65)
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=400)

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pr",     required=True, type=Path)
    parser.add_argument("--tas",    required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("Figures/fig_14.pdf"))
    parser.add_argument("--show",   action="store_true")
    args = parser.parse_args()
    plot_trends(pr_path=args.pr, tas_path=args.tas,
                output_path=args.output, show=args.show)


if __name__ == "__main__":
    main()
