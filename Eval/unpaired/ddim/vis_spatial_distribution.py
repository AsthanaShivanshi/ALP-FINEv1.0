import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

plt.rcParams.update({
    "text.usetex":      False,
    "font.family":      "serif",
    "font.serif":       ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.titlesize":   18,
    "axes.labelsize":   15,
    "legend.fontsize":  15,
    "xtick.labelsize":  16,
    "ytick.labelsize":  16,
    "axes.linewidth":   0.8,
    "axes.titleweight": "bold",
    "figure.dpi":       150,
})

BC_COLOR = {
    "EQM": "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC": "#009E73",
    "fine-scale EQM": "white",
}

HATCH = {
    "Bilinear": "///",
    "U-Net": "***",
    "DDIM": "xxx",
    "fine-scale EQM": "...",
}

ROW_ORDER = [
    "EQM + Bilinear",
    "CDF-t + Bilinear",
    "dOTC + Bilinear",
    "EQM + Bilinear + U-Net",
    "CDF-t + Bilinear + U-Net",
    "dOTC + Bilinear + U-Net",
    "EQM + Bilinear + U-Net + DDIM",
    "CDF-t + Bilinear + U-Net + DDIM",
    "dOTC + Bilinear + U-Net + DDIM",
    "fine-scale EQM",
]

VAR_ORDER = ["tas", "pr"]  # top: Temperature, bottom: Precipitation
TITLES = {"tas": "Temperature", "pr": "Precipitation"}

BASE = Path(__file__).resolve().parent

CORR_DIR = BASE / "Correlogram_bcsr_csv"

LAG_DIRS = [
    CORR_DIR / "per_label_lagged_rho_1_4km",
]
OUT = BASE / "Figures" / "1_4km_spatial_autocorrelation_tas_pr.pdf"

BOX_WIDTH = 0.55


def bc_and_stage(label: str) -> tuple[str, str]:
    low = label.lower()

    if "fine-scale" in low or "fine scale" in low:
        return "fine-scale EQM", "fine-scale EQM"

    head = label.split("+")[0].strip().lower()
    if "eqm" in head:
        bc = "EQM"
    elif "cdf" in head:
        bc = "CDF-t"
    elif "dotc" in head:
        bc = "dOTC"
    else:
        bc = label.split("+")[0].strip()

    if "ddim" in low:
        stage = "DDIM"
    elif re.search(r"u[-\s]?net", low):
        stage = "U-Net"
    else:
        stage = "Bilinear"

    return bc, stage


def load_pooled(dirs):

    obs_parts = {v: [] for v in VAR_ORDER}
    mod_parts = {v: {} for v in VAR_ORDER}

    for d in dirs:
        obs_seen = set()
        for fn in sorted(d.glob("lagged_rho_all_*.npz")):
            m = re.search(r"_(pr|tas)\.npz$", fn.name)
            if not m:
                continue

            var = m.group(1)
            label = fn.stem.replace("lagged_rho_all_", "").replace("_", " ")
            label = re.sub(r"\s+(pr|tas)$", "", label).strip()

            with np.load(fn) as data:
                if var not in obs_seen and "obs_rhos" in data.files:
                    obs_parts[var].append(np.ravel(data["obs_rhos"]))
                    obs_seen.add(var)
                if "mod_rhos" in data.files:
                    mod_parts[var].setdefault(label, []).append(np.ravel(data["mod_rhos"]))

    def pool(parts):
        if not parts:
            return None
        arr = np.concatenate(parts)
        arr = arr[np.isfinite(arr)]
        return arr if arr.size else None

    return {
        var: {
            "obs": pool(obs_parts[var]),
            "models": {label: pool(parts) for label, parts in mod_parts[var].items()},
        }
        for var in VAR_ORDER
    }


def draw_box(ax, data, pos, face, hatch):
    bp = ax.boxplot(
        [data],
        positions=[pos],
        widths=BOX_WIDTH,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(linewidth=0),  # hide median line
    )
    bp["boxes"][0].set(facecolor=face, edgecolor="black", linewidth=1.0, hatch=hatch)
    for line in bp["whiskers"] + bp["caps"]:
        line.set(color="black", linewidth=1.0)
    # draw mean as a solid black line across the box
    mean_val = np.nanmean(data)
    ax.plot([pos - BOX_WIDTH / 2, pos + BOX_WIDTH / 2], [mean_val, mean_val],
            color="black", linewidth=1.8, solid_capstyle="round", zorder=5)


def main():
    loaded = load_pooled(LAG_DIRS)
    if not any(loaded[v]["models"] for v in VAR_ORDER):
        raise SystemExit(f"No files found in {LAG_DIRS}")

    present = {m for v in VAR_ORDER for m in loaded[v]["models"]}
    labels = [m for m in ROW_ORDER if m in present]
    parsed = {m: bc_and_stage(m) for m in labels}

    bc_used = list(dict.fromkeys(bc for bc, _ in parsed.values()))
    stage_used = list(dict.fromkeys(st for _, st in parsed.values()))


    fig, axes = plt.subplots(2, 1, figsize=(20, 12), sharex=True)
    xlabels = ["OBS"] + labels

    for ax, var in zip(axes, VAR_ORDER):
        values = []
        obs_mean = None

        for i, label in enumerate(xlabels):
            if label == "OBS":
                data, face, hatch = loaded[var]["obs"], "white", ""
            else:
                data = loaded[var]["models"].get(label)
                bc, st = parsed[label]
                face = BC_COLOR.get(bc, "#377eb8")
                hatch = HATCH.get(st, "")

            if data is None or data.size == 0:
                continue

            if label == "OBS":
                obs_mean = np.nanmean(data)

            values.append(data)
            draw_box(ax, data, i, face, hatch)

        if obs_mean is not None:
            ax.axhline(obs_mean, color="black", linewidth=1.2, linestyle="--",
                       alpha=0.7, zorder=3, label="OBS mean")

        ax.set_title(TITLES[var], pad=8)
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels)
        ax.set_xlim(-0.6, len(xlabels) - 0.4)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if values:
            lo = min(np.min(v) for v in values)
            hi = max(np.max(v) for v in values)
            pad = (hi - lo) or 1.0
            ax.set_ylim(lo - 0.05 * pad, hi + 0.10 * pad)

    for lbl in axes[-1].get_xticklabels():
        lbl.set_rotation(45)
        lbl.set_ha("right")

    fig.supylabel("Spatial autocorrelation ρ (1–4 km)", fontsize=16)


    fig.subplots_adjust(bottom=0.28, left=0.06, right=0.99, top=0.95, hspace=0.18)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=400,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()