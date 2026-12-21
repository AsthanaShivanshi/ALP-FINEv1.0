from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from matplotlib.patches import Patch

plt.rcParams.update(
    {
        "text.usetex":           False,
        "font.family":           "sans-serif",
        "font.sans-serif":       ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset":      "dejavusans",
        "axes.titlesize":        20,
        "axes.labelsize":        16,
        "legend.fontsize":       18,
        "legend.title_fontsize": 19,
        "xtick.labelsize":       17,
        "ytick.labelsize":       14,
        "figure.dpi":            300,
        "axes.unicode_minus":    False,
        "pdf.fonttype":          42,
        "ps.fonttype":           42,
    }
)

TABLES_DIR = Path(__file__).resolve().parent
FIGURES_DIR = TABLES_DIR.parent / "Figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

_LW = 2.0

MODEL_STYLES = {
    "EQM + Bilinear": dict(color="#E69F00", ls=":", lw=_LW, zorder=4),
    "EQM + Bilinear + U-Net": dict(color="#E69F00", ls="-.", lw=_LW, zorder=5),
    "EQM + Bilinear + U-Net + CFM": dict(color="#E69F00", ls="-", lw=_LW + 0.5, zorder=6),
    "CDF-t + Bilinear": dict(color="#0072B2", ls=":", lw=_LW, zorder=4),
    "CDF-t + Bilinear + U-Net": dict(color="#0072B2", ls="-.", lw=_LW, zorder=5),
    "CDF-t + Bilinear + U-Net + CFM": dict(color="#0072B2", ls="-", lw=_LW + 0.5, zorder=6),
    "dOTC + Bilinear": dict(color="#009E73", ls=":", lw=_LW, zorder=4),
    "dOTC + Bilinear + U-Net": dict(color="#009E73", ls="-.", lw=_LW, zorder=5),
    "dOTC + Bilinear + U-Net + CFM": dict(color="#009E73", ls="-", lw=_LW + 0.5, zorder=6),
    "fine-scale EQM": dict(color="#000000", ls="--", lw=_LW + 0.5, zorder=7),
}

BC_COLOR = {
    "EQM": "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC": "#009E73",
    "fine-scale EQM": "#000000",
    "OBS": "#000000",
}
LS_BY_STAGE = {
    "Bilinear": ":",
    "U-Net": "-.",
    "CFM": "-",
    "fine-scale EQM": "--",
}

def _determine_bc_and_stage(label: str):
    label_lower = label.lower()
    parts = [p.strip() for p in label.split("+")]
    bc = parts[0] if parts else label
    if "fine-scale" in bc.lower() or "fine scale" in bc.lower():
        return "fine-scale EQM", "fine-scale EQM"

    if "eqm" in bc.lower():
        bc_key = "EQM"
    elif "cdf" in bc.lower():
        bc_key = "CDF-t"
    elif "dotc" in bc.lower() or "d otc" in bc.lower():
        bc_key = "dOTC"
    elif "obs" in bc.lower():
        bc_key = "OBS"
    else:
        bc_key = bc

    if "cfm" in label_lower:
        stage = "CFM"
    elif "u-net" in label_lower or "u net" in label_lower or "unet" in label_lower:
        stage = "U-Net"
    elif "bilinear" in label_lower:
        stage = "Bilinear"
    else:
        stage = "Bilinear"
    return bc_key, stage


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    mbe = pd.read_csv(TABLES_DIR / "metrics_mbe.csv", index_col=0)
    pss = pd.read_csv(TABLES_DIR / "metrics_pss.csv", index_col=0)
    rapsd = pd.read_csv(TABLES_DIR / "metrics_rapsd.csv", index_col=0)
    autocorr = pd.read_csv(TABLES_DIR / "autocorr_lag1_summary_diff.csv", index_col="model")
    spearman = pd.read_csv(TABLES_DIR / "spearman_spatial_summary_diff.csv", index_col="model")

    common_models = [m for m in mbe.index if m in autocorr.index]

    df_tas = pd.DataFrame(index=common_models)
    df_tas["|MBE| $\\downarrow$"]           = mbe.loc[common_models, "tas_Mean"].abs()
    df_tas["1-PSS $\\downarrow$"]           = 1.0 - pss.loc[common_models, "tas_PSS"]
    df_tas["RALSD $\\downarrow$"]           = rapsd.loc[common_models, "tas_RALSD"]
    df_tas["|$\\Delta$ACF| $\\downarrow$"]  = autocorr.loc[common_models, "tas_lag1_mean"].abs()
    df_tas["|$\\Delta$Spr.| $\\downarrow$"] = spearman.loc[common_models, "Mean_4_seasons"].abs()

    df_pr = pd.DataFrame(index=common_models)
    df_pr["|MBE| $\\downarrow$"]           = mbe.loc[common_models, "pr_Mean"].abs()
    df_pr["1-PSS $\\downarrow$"]           = 1.0 - pss.loc[common_models, "pr_PSS"]
    df_pr["RALSD $\\downarrow$"]           = rapsd.loc[common_models, "pr_RALSD"]
    df_pr["|$\\Delta$ACF| $\\downarrow$"]  = autocorr.loc[common_models, "pr_lag1_mean"].abs()
    df_pr["|$\\Delta$Spr.| $\\downarrow$"] = spearman.loc[common_models, "Mean_4_seasons"].abs()

    return df_tas, df_pr


def normalize_01(df: pd.DataFrame) -> pd.DataFrame:
    df_norm = df.copy()
    for col in df.columns:
        cmax = df[col].max()
        if cmax > 0:
            df_norm[col] = df[col] / cmax
        else:
            df_norm[col] = 0.0
    return df_norm


def plot_cobweb(df_norm: pd.DataFrame, title: str, ax: plt.Axes) -> None:
    categories = list(df_norm.columns)
    N = len(categories)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    degrees = np.degrees(angles[:-1])
    ax.set_thetagrids(degrees, labels=categories, fontsize=20)
    ax.tick_params(axis="x", pad=22)

    ax.set_rlabel_position(0)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], color="grey", fontsize=16)
    ax.set_ylim(0, 1.05)

    ax.grid(color="0.85", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.spines["polar"].set_color("0.75")

    for model, row in df_norm.iterrows():
        values = row.tolist()
        values += values[:1]
        style = MODEL_STYLES.get(model, dict(color="grey", ls="-", lw=1.6))
        line_style = dict(style)
        line_style["alpha"] = 0.85
        ax.plot(angles, values, label=model, **line_style)

    ax.set_title(title, fontsize=24, fontweight="bold", pad=18)


def main() -> None:
    df_tas, df_pr = load_data()
    norm_tas = normalize_01(df_tas)
    norm_pr = normalize_01(df_pr)

    # Tall figure: extra height gives room for spoke labels above and legends below
    fig, axes = plt.subplots(1, 2, figsize=(18, 14), subplot_kw=dict(polar=True),
                             constrained_layout=False)

    plot_cobweb(norm_tas, " (a) Temperature (tas)", axes[0])
    plot_cobweb(norm_pr, " (b) Precipitation (pr)", axes[1])

    # Manual positions: [left, bottom, width, height] in figure fraction.
    # bottom=0.30 leaves ~30% for legends; top cap ~0.88 leaves room for title+spoke labels.
    axes[0].set_position([0.04, 0.38, 0.40, 0.52])
    axes[1].set_position([0.56, 0.38, 0.40, 0.52])

    seen_bcs: list[str] = []
    seen_stages: list[str] = []
    for m in list(df_tas.index) + list(df_pr.index):
        bc, stage = _determine_bc_and_stage(m)
        if bc not in seen_bcs:
            seen_bcs.append(bc)
        if stage not in seen_stages:
            seen_stages.append(stage)

    stage_order = [s for s in ["Bilinear", "U-Net", "CFM", "fine-scale EQM"] if s in seen_stages]
    bc_order = [b for b in ["EQM", "CDF-t", "dOTC", "fine-scale EQM", "OBS"] if b in seen_bcs]

    ls_proxies = [Line2D([0], [0], color="black", lw=3.5, ls=LS_BY_STAGE.get(s, "-"), label=s)
                  for s in stage_order]
    color_proxies = [Patch(facecolor=BC_COLOR.get(b, "grey"), edgecolor="0.85", label=b)
                     for b in bc_order]

    leg_sr = fig.legend(
        handles=ls_proxies,
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="0.75",
        bbox_to_anchor=(0.28, 0.08),
        loc="lower center",
        title="SR model",
        fontsize=20,
        title_fontsize=22,
        handlelength=3.0,
        handletextpad=0.5,
        borderpad=0.7,
        labelspacing=0.5,
    )
    leg_sr.get_title().set_fontweight("bold")

    leg_bc = fig.legend(
        handles=color_proxies,
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor="0.75",
        bbox_to_anchor=(0.72, 0.08),
        loc="lower center",
        handlelength=1.5,
        handletextpad=0.5,
        borderpad=0.7,
        labelspacing=0.5,
        title="BC method",
        fontsize=20,
        title_fontsize=22,
    )
    leg_bc.get_title().set_fontweight("bold")

    # Thin divider between the two legend boxes
    fig.add_artist(
        plt.Line2D([0.5, 0.5], [0.03, 0.22], transform=fig.transFigure,
                   color="0.80", linewidth=0.8, linestyle="--", zorder=0)
    )

    out_path = FIGURES_DIR / "cobweb_bcsr.pdf"
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()