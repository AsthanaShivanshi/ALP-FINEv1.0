from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from plotstyle import add_bottom_legend, apply_paper_style, style_model_line

SCRIPT_PATH = Path(__file__).resolve()
PAPER_STATS_DIR = SCRIPT_PATH.parent
SPEC_DIR = PAPER_STATS_DIR / "Spectra"
OUT = PAPER_STATS_DIR / "Figures" / "psd_wavelength.pdf"
RALSD_CSV = PAPER_STATS_DIR / "L2_SIMPLIFIED_ralsd_spectra_SR.csv"

EPS = 1e-30

PANEL_LABELS = [["(a)", "(c)"], ["(b)", "(d)"]]

DX_KM = 1.0


def _load_ralsd_lookup(csv_path: Path) -> dict[tuple[str, str], float]:
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)

    value_col = "RALSD" if "RALSD" in df.columns else "RALSD_dB"
    return {
        (str(row["variable"]), str(row["model"])): float(row[value_col])
        for _, row in df.iterrows()
    }


def _k_to_wavelength_km(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    wl = np.full_like(k, np.nan, dtype=float)
    valid = k > 0
    wl[valid] = DX_KM / k[valid]
    return wl


def _plot_variable(ax_top, ax_bottom, npz_path: Path, variable: str, title: str,
                   ralsd_lookup: dict, panel_psd: str, panel_ratio: str,
                   show_xlabel: bool = False):
    if not npz_path.exists():
        ax_top.set_axis_off()
        ax_bottom.set_axis_off()
        ax_top.set_title(f"{title} (missing)")
        return []

    handles = []

    with np.load(npz_path) as data:
        k = np.asarray(data["k"])
        obs = np.asarray(data["obs"])
        model_names = [name for name in data.files if name not in ("k", "obs", "units")]
        units = str(data["units"]) if "units" in data.files else ""

        wl = _k_to_wavelength_km(k)
        finite = np.isfinite(wl) & np.isfinite(obs)
        wl = wl[finite]
        obs = obs[finite]

        sort_idx = np.argsort(wl)
        wl = wl[sort_idx]
        obs = obs[sort_idx]

        line, = ax_top.loglog(wl, obs, color="#444444", lw=2.3, ls="--", label="Obs")
        handles.append(line)

        for name in model_names:
            arr = np.asarray(data[name])[finite][sort_idx]
            ralsd = ralsd_lookup.get((variable, name), None)
            label = f"{name} (RALSD={ralsd:.2f} dB)" if ralsd is not None else name
            style = style_model_line(name)
            line, = ax_top.loglog(wl, arr, label=label, **style)
            handles.append(line)

            ratio = arr / np.maximum(obs, EPS)
            ax_bottom.loglog(wl, ratio, **style)

    ax_top.set_title(title, fontsize=22)
    ax_top.set_ylabel(f"Power ({units})" if units else "Power", fontsize=17)
    ax_top.grid(True, which="both", ls="--", alpha=0.5)

    ax_top.text(0.02, 0.97, panel_psd, transform=ax_top.transAxes,
                ha="left", va="top", fontsize=18, fontweight="bold")

    ax_bottom.axhline(1.0, color="#444444", ls="--", lw=1.2)
    ax_bottom.set_ylabel(r"Spectral ratio (model obs$^{-1}$)", fontsize=17)
    ax_bottom.grid(True, which="both", ls="--", alpha=0.5)

    ax_top.set_xlim(12, 2)
    ax_bottom.set_xlim(12, 2)
    ax_bottom.set_xticks([2, 4, 6, 8, 10, 12])
    ax_bottom.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax_bottom.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    ax_bottom.text(0.02, 0.97, panel_ratio, transform=ax_bottom.transAxes,
                   ha="left", va="top", fontsize=18, fontweight="bold")

    if show_xlabel:
        ax_bottom.set_xlabel("Wavelength (km)", fontsize=17)

    return handles



def plot_saved_spectra(out_path=None):
    apply_paper_style()
    ralsd_lookup = _load_ralsd_lookup(RALSD_CSV)

    variables = [
        ("temp",   "Temperature (tas)"),
        ("precip", "Precipitation (pr)"),
    ]

    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[2, 1], hspace=0.18, wspace=0.35)
    axs = [[fig.add_subplot(gs[row, col]) for col in range(2)] for row in range(2)]

    for col in range(2):
        axs[1][col].sharex(axs[0][col])
        plt.setp(axs[0][col].get_xticklabels(), visible=False)
        axs[0][col].tick_params(axis="x", which="both", length=0)

    all_handles, all_labels = [], []

    for col, (variable, title) in enumerate(variables):
        npz_path = SPEC_DIR / f"{variable}_spectra.npz"
        handles = _plot_variable(
            axs[0][col], axs[1][col], npz_path, variable, title, ralsd_lookup,
            panel_psd=PANEL_LABELS[0][col],
            panel_ratio=PANEL_LABELS[1][col],
            show_xlabel=True,
        )
        if col == 0:
            all_handles = handles
            all_labels = [h.get_label() for h in handles]

    fig.legend(
        all_handles, all_labels,
        loc="lower center",
        ncol=2,
        frameon=True,
        fontsize=20,
        handlelength=2.5,
        handleheight=1.2,
        handletextpad=0.6,
        columnspacing=1.4,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.subplots_adjust(bottom=0.20, top=0.95, left=0.10, right=0.98)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    plot_saved_spectra(OUT)