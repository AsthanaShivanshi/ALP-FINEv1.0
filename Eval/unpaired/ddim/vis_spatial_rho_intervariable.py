import re
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib as mpl
from matplotlib.patches import Patch


mpl.rcParams.update({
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


cmap = plt.get_cmap("tab10")

BC_COLOR = {
    "EQM": "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC": "#009E73",
    "fine-scale EQM": "white",
    "OBS ": "black",
}
LS_BY_STAGE = {
    "Bilinear": ":",
    "U-Net": "-.",
    "DDIM": "-",
    "fine-scale": "--",
}

HATCH_BY_STAGE = {
    "Bilinear": "///",
    "U-Net": "***",
    "DDIM": "xxx",
    "fine-scale": "...",
}


def _determine_bc_and_stage(label: str):
    label_lower = label.lower()
    parts = [p.strip() for p in label.split("+")]
    bc = parts[0] if parts else label
    if "fine-scale" in bc.lower() or "fine scale" in bc.lower():
        return "fine-scale EQM", "fine-scale"

    if "eqm" in bc.lower():
        bc_key = "EQM"
    elif "cdf" in bc.lower():
        bc_key = "CDF-t"
    elif "dotc" in bc.lower() or "d otc" in bc.lower() or "dotc" in bc:
        bc_key = "dOTC"
    elif "obs" in bc.lower():
        bc_key = "OBS (spatial analysis)"
    else:
        bc_key = bc

    if "ddim" in label_lower:
        stage = "DDIM"
    elif "u-net" in label_lower or "u net" in label_lower or "unet" in label_lower:
        stage = "U-Net"
    elif "bilinear" in label_lower:
        stage = "Bilinear"
    else:
        stage = "Bilinear"
    return bc_key, stage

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

p = Path(__file__).resolve().parent / "TP_Rho_bcsr_csv" / "per_label_csv"
files = sorted(p.glob("tp_rho_*.npz"))

labels = []
mod_boxes = []
csv_annots = []
rmses = []

obs_all = np.asarray(np.load(files[0])["obs_rhos"])
obs_box = obs_all[np.isfinite(obs_all)]

bc_to_color = {}
seen_stages = []

for fn in files:
    data = np.load(fn)
    mod = data["mod_rhos"]        # (E, T)
    mod_flat = np.asarray(mod).ravel()
    mod_flat = mod_flat[np.isfinite(mod_flat)]

    label = fn.stem.replace("tp_rho_","").replace("_"," ")
    labels.append(label)
    mod_boxes.append(mod_flat)

    bc, stage = _determine_bc_and_stage(label)
    if bc not in bc_to_color:
        bc_to_color[bc] = BC_COLOR.get(bc, cmap(len(bc_to_color) % 10))
    if stage not in seen_stages:
        seen_stages.append(stage)

    csvp = fn.with_name(fn.stem.replace("tp_rho_", "tp_rho_rmse_") + ".csv")

    df = pd.read_csv(csvp)
    rmse_val = float(df["rmse"].mean())
    annot = f"rmse={rmse_val:.3f}"
    csv_annots.append(annot)
    rmses.append(rmse_val)



label_to_box = dict(zip(labels, mod_boxes))
ordered_models = [m for m in ROW_ORDER if m in label_to_box]
mod_boxes_ordered = [label_to_box[m] for m in ordered_models]

all_boxes = [obs_box] + mod_boxes_ordered
all_labels = ["OBS"] + ordered_models

plt.figure(figsize=(14, 6))

model_color = "#377eb8"  
fine_color = "#ffffff"  
obs_face = "#ffffff"
obs_edge = "#000000"

bp = plt.boxplot(all_boxes, labels=all_labels, patch_artist=True, showfliers=False, widths=0.6)

for i, box in enumerate(bp["boxes"]):
    if i == 0:
        box.set(facecolor=obs_face, edgecolor=obs_edge, linewidth=1.0, alpha=1.0)
    else:
        label = all_labels[i]
        bc, stage = _determine_bc_and_stage(label)
        color = bc_to_color.get(bc, model_color)
        if bc == "fine-scale EQM":
            color = fine_color
        hatch = HATCH_BY_STAGE.get(stage, "")
        box.set(facecolor=color, edgecolor="black", linewidth=1.0, alpha=0.95, hatch=hatch)

for line in bp.get("medians", []):
    line.set(linewidth=0)  # hide median
for line in bp.get("whiskers", []) + bp.get("caps", []):
    line.set(color="black", linewidth=1.0)

# draw mean line for each box
BOX_WIDTH = 0.6
for i, data in enumerate(all_boxes):
    if data.size == 0:
        continue
    mean_val = np.nanmean(data)
    plt.plot([i + 1 - BOX_WIDTH / 2, i + 1 + BOX_WIDTH / 2], [mean_val, mean_val],
             color="black", linewidth=1.8, solid_capstyle="round", zorder=5)

# OBS mean reference line
obs_mean = np.nanmean(obs_box)
plt.axhline(obs_mean, color="black", linewidth=1.2, linestyle="--", alpha=0.7, zorder=3)

plt.ylabel("ρ_s(T, P)")
plt.xticks(rotation=45, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.35)

y_max = np.nanmax([np.nanmax(b) if b.size else np.nan for b in all_boxes])
y_min = np.nanmin([np.nanmin(b) if b.size else np.nan for b in all_boxes])
yrange = (y_max - y_min) if np.isfinite(y_max - y_min) and (y_max - y_min) > 0 else 1.0


color_proxies = [
    Patch(facecolor=bc_to_color.get(b, cmap(i)), edgecolor="black", label=b)
    for i, b in enumerate(bc_to_color.keys())
]
ls_proxies = [
    Patch(facecolor="white", edgecolor="black", hatch=HATCH_BY_STAGE.get(s, ""), label=s)
    for s in seen_stages
]

plt.ylim(y_min - 0.05 * yrange, y_max + 0.10 * yrange)

plt.tight_layout()
plt.savefig("MSE_Analysis_Simplified/BCSR_Stats_DDIM/Figures/spearman_space_intervariable_rho.pdf", dpi=300)