from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_PATH = Path(__file__).resolve()
PAPER_STATS_DIR = SCRIPT_PATH.parent
SPEC_DIR = PAPER_STATS_DIR / "Spectra"
OUT = PAPER_STATS_DIR / "Figures" / "psd_wavelength.png"
RALSD_CSV = PAPER_STATS_DIR / "L2_SIMPLIFIED_ralsd_spectra_SR.csv"

EPS = 1e-30
TOP_LEGEND_FONTSIZE = 11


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


def _plot_variable(ax_top, ax_bottom, npz_path: Path, variable: str, title: str, ralsd_lookup: dict):
    if not npz_path.exists():
        ax_top.set_axis_off()
        ax_bottom.set_axis_off()
        ax_top.set_title(f"{title} (missing)")
        return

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

        ax_top.loglog(wl, obs, color="k", lw=1.8, label="Obs")

        for name in model_names:
            arr = np.asarray(data[name])[finite][sort_idx]
            ralsd = ralsd_lookup.get((variable, name), None)
            label = f"{name} (RALSD={ralsd:.2f} dB)" if ralsd is not None else name
            ax_top.loglog(wl, arr, lw=1.4, label=label)

            ratio = arr / np.maximum(obs, EPS)
            ax_bottom.loglog(wl, ratio, lw=1.4)

    ax_top.set_title(title)
    ax_top.set_ylabel(f"Power ({units})" if units else "Power")
    ax_top.grid(True, which="both", ls=":")
    ax_top.legend(fontsize=TOP_LEGEND_FONTSIZE)

    ax_bottom.axhline(1.0, color="k", ls="--", lw=1)
    ax_bottom.set_xlabel("Wavelength (km)")
    ax_bottom.set_ylabel("Spectral ratio (model / obs)")
    ax_bottom.grid(True, which="both", ls=":")

    ax_top.set_xlim(12, 2)
    ax_bottom.set_xlim(12, 2)
    ax_bottom.set_xticks([2, 4, 6, 8, 10, 12])
    ax_bottom.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax_bottom.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())



def plot_saved_spectra(out_path: Path):
    ralsd_lookup = _load_ralsd_lookup(RALSD_CSV)

    variables = [
        ("temp", "Temperature"),
        ("precip", "Precipitation"),
    ]

    fig, axs = plt.subplots(2, 2, figsize=(18, 12), squeeze=False, sharex="col")

    for col, (variable, title) in enumerate(variables):
        npz_path = SPEC_DIR / f"{variable}.npz"
        _plot_variable(axs[0, col], axs[1, col], npz_path, variable, title, ralsd_lookup)
        plt.setp(axs[0, col].get_xticklabels(), visible=False)
        axs[0, col].tick_params(axis="x", which="both", length=0)

    fig.subplots_adjust(bottom=0.12, top=0.95, left=0.10, right=0.98, hspace=0.18, wspace=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_saved_spectra(OUT)