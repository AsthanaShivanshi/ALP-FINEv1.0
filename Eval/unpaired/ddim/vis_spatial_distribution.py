import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

plt.rcParams.update({
    "text.usetex":           False,
    "font.family":           "sans-serif",
    "font.sans-serif":       ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset":      "dejavusans",
    "axes.unicode_minus":    False,
    "axes.titlesize":        30,
    "axes.labelsize":        25,
    "xtick.labelsize":       22,
    "ytick.labelsize":       22,
    "legend.fontsize":       22,
    "legend.title_fontsize": 23,
    "axes.linewidth":        0.9,
    "axes.titleweight":      "normal",
    "figure.dpi":            300,
    "savefig.dpi":           400,
    "pdf.fonttype":          42,
    "ps.fonttype":           42,
})

BC_COLOR = {
    "EQM":   "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC":  "#009E73",
}

STAGE_GROUPS = [
    ("Bilinear", [
        "EQM + Bilinear",
        "CDF-t + Bilinear",
        "dOTC + Bilinear",
    ]),
    ("U-Net", [
        "EQM + Bilinear + U-Net",
        "CDF-t + Bilinear + U-Net",
        "dOTC + Bilinear + U-Net",
    ]),
    ("DDIM", [
        "EQM + Bilinear + U-Net + DDIM",
        "CDF-t + Bilinear + U-Net + DDIM",
        "dOTC + Bilinear + U-Net + DDIM",
    ]),
    ("fine-scale\nEQM", [
        "fine-scale EQM",
    ]),
    ("OBS", [
        "OBS",
    ]),
]

BC_ORDER   = ["EQM", "CDF-t", "dOTC"]
BC_OFFSETS = [-0.28, 0.0, 0.28]
BOX_W      = 0.22
GROUP_GAP  = 1.6

VAR_ORDER = ["tas", "pr"]
TITLES    = {"tas": "(a) Temperature", "pr": "(b) Precipitation"}

BASE     = Path(__file__).resolve().parent
CORR_DIR = BASE / "Correlogram_bcsr_csv"
LAG_DIRS = [CORR_DIR / "per_label_lagged_rho_1_4km"]
OUT      = BASE / "Figures" / "1_4km_spatial_autocorrelation_tas_pr.pdf"


def load_pooled(dirs):
    obs_parts = {v: [] for v in VAR_ORDER}
    mod_parts = {v: {} for v in VAR_ORDER}
    for d in dirs:
        obs_seen: set[str] = set()
        for fn in sorted(d.glob("lagged_rho_all_*.npz")):
            m = re.search(r"_(pr|tas)\.npz$", fn.name)
            if not m:
                continue
            var   = m.group(1)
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
            "obs":    pool(obs_parts[var]),
            "models": {lbl: pool(p) for lbl, p in mod_parts[var].items()},
        }
        for var in VAR_ORDER
    }


def draw_box(ax, data, pos, color, lw_edge=1.1):
    bp = ax.boxplot(
        [data],
        positions=[pos],
        widths=BOX_W,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(linewidth=0),
    )
    bp["boxes"][0].set(facecolor=color, edgecolor="black", linewidth=lw_edge, alpha=0.90)
    for line in bp["whiskers"] + bp["caps"]:
        line.set(color="black", linewidth=0.9)
    mean_val = np.nanmean(data)
    if np.isfinite(mean_val):
        ax.plot([pos - BOX_W / 2, pos + BOX_W / 2], [mean_val, mean_val],
                color="black", linewidth=2.2, solid_capstyle="round", zorder=5)


def main():
    loaded = load_pooled(LAG_DIRS)
    if not any(loaded[v]["models"] for v in VAR_ORDER):
        raise SystemExit(f"No files found in {LAG_DIRS}")

    n_groups    = len(STAGE_GROUPS)
    group_ctrs  = [i * GROUP_GAP for i in range(n_groups)]
    tick_labels = [sg[0] for sg in STAGE_GROUPS]

    fig, axes = plt.subplots(2, 1, figsize=(16, 14), sharex=True)

    for ax, var in zip(axes, VAR_ORDER):
        models = loaded[var]["models"]
        obs    = loaded[var]["obs"]

        obs_mean = np.nanmean(obs) if obs is not None else None
        if obs is not None:
            models["OBS"] = obs
        all_vals = []

        for g_idx, (stage_lbl, model_keys) in enumerate(STAGE_GROUPS):
            ctr = group_ctrs[g_idx]

            if len(model_keys) == 1:
                key  = model_keys[0]
                data = models.get(key)
                if data is not None and data.size:
                    col = "white" if key == "OBS" else "#AAAAAA"
                    draw_box(ax, data, ctr, color=col, lw_edge=1.4)
                    all_vals.extend(data.tolist())
            else:
                for bc, offset in zip(BC_ORDER, BC_OFFSETS):
                    key  = model_keys[BC_ORDER.index(bc)]
                    data = models.get(key)
                    if data is not None and data.size:
                        draw_box(ax, data, ctr + offset, BC_COLOR[bc])
                        all_vals.extend(data.tolist())

            if g_idx < n_groups - 1:
                ax.axvline(ctr + GROUP_GAP / 2, color="0.82", linewidth=0.8,
                           linestyle="--", zorder=0)

        if obs_mean is not None:
            ax.axhline(obs_mean, color="black", linewidth=1.8, linestyle="--",
                       alpha=0.85, zorder=3)

        ax.set_title(TITLES[var], pad=12)
        ax.set_ylabel(r"$\rho_S(X_t^{\mathrm{model/OBS}}; h)$", fontsize=25, labelpad=12)
        ax.set_xticks(group_ctrs)
        ax.set_xticklabels(tick_labels, fontsize=22)
        ax.set_xlim(group_ctrs[0] - 0.7, group_ctrs[-1] + 0.7)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        finite = [v for v in all_vals if np.isfinite(v)]
        if finite:
            lo, hi = min(finite), max(finite)
            rng = (hi - lo) or 1.0
            ax.set_ylim(lo - 0.05 * rng, hi + 0.12 * rng)

    bc_handles = [
        mpatches.Patch(facecolor=BC_COLOR[bc], edgecolor="black",
                       linewidth=0.8, label=bc)
        for bc in BC_ORDER
    ]
    fs_handle      = mpatches.Patch(facecolor="#AAAAAA", edgecolor="black",
                                    linewidth=1.2, label="fine-scale EQM")
    obs_box_handle = mpatches.Patch(facecolor="white", edgecolor="black",
                                    linewidth=1.4, label="OBS")
    fig.legend(
        handles=bc_handles + [fs_handle, obs_box_handle],
        loc="lower center",
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="0.75",
        fontsize=22,
        handlelength=2.4,
        handleheight=1.4,
        handletextpad=0.6,
        columnspacing=1.4,
        borderpad=0.8,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.subplots_adjust(bottom=0.16, left=0.10, right=0.99, top=0.97, hspace=0.12)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
