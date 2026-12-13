from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from plotstyle import apply_paper_style

plt.rcParams.update({
    "text.usetex":        False,
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.labelsize":     22,
    "xtick.labelsize":    20,
    "ytick.labelsize":    20,
    "axes.titlesize":     24,
    "axes.titleweight":   "bold",
    "legend.fontsize":    18,
    "figure.dpi":         300,
    "savefig.dpi":        400,
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})

BASELINE_LABEL = "Swiss coarse"

MODEL_ORDER = [
    "EQM + Bilinear",
    "CDF-t + Bilinear",
    "dOTC + Bilinear",
    "EQM + Bilinear + U-Net",
    "CDF-t + Bilinear + U-Net",
    "dOTC + Bilinear + U-Net",
    "EQM + Bilinear + U-Net + CFM",
    "CDF-t + Bilinear + U-Net + CFM",
    "dOTC + Bilinear + U-Net + CFM",
    "fine-scale EQM",
]

BC_COLOR = {
    "EQM": "#E69F00",
    "CDF-t": "#0072B2",
    "dOTC": "#009E73",
    "fine-scale EQM": "white",
    "RegCM5 ensemble": "black",
}

HATCH_BY_STAGE = {
    "Bilinear": "///",
    "U-Net": "***",
    "CFM": "xxx",
    "fine-scale EQM": "...",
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
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"None of {candidates} found in {list(df.columns)}"
    )


def prepare_series(
    df: pd.DataFrame,
    trend_candidates: list[str],
):
    column = pick_column(df, trend_candidates)
    series = df.set_index("method")[column].astype(float)

    if BASELINE_LABEL in series.index:
        baseline_name = BASELINE_LABEL
    else:
        matches = [
            name
            for name in series.index
            if "baseline" in name.lower()
            or "coarse" in name.lower()
        ]

        if not matches:
            raise ValueError("Could not identify the coarse baseline.")

        baseline_name = matches[0]

    baseline = float(series.loc[baseline_name])
    return series, baseline


def bar_style(name: str):
    name_lower = name.lower()

    if (
        "swiss coarse" in name_lower
        or "baseline" in name_lower
        or "coarse" in name_lower
        or "obs" in name_lower
    ):
        return BC_COLOR["RegCM5 ensemble"], ""

    if "fine-scale" in name_lower:
        return (
            BC_COLOR["fine-scale EQM"],
            HATCH_BY_STAGE["fine-scale EQM"],
        )

    if "cdf-t" in name_lower:
        colour = BC_COLOR["CDF-t"]
    elif "dotc" in name_lower:
        colour = BC_COLOR["dOTC"]
    else:
        colour = BC_COLOR["EQM"]

    if "cfm" in name_lower:
        hatch = HATCH_BY_STAGE["CFM"]
    elif "u-net" in name_lower or "unet" in name_lower:
        hatch = HATCH_BY_STAGE["U-Net"]
    else:
        hatch = HATCH_BY_STAGE["Bilinear"]

    return colour, hatch


def plot_trends(
    pr_path: Path,
    tas_path: Path,
    output_path: Path,
    show: bool = False,
):
    pr_path = Path(pr_path)
    tas_path = Path(tas_path)
    output_path = Path(output_path)
    apply_paper_style()

    pr_df = read_trend_table(pr_path)
    tas_df = read_trend_table(tas_path)

    pr_raw, pr_baseline = prepare_series(
        pr_df,
        ["period_change_pct", "trend_change_pct", "trend_change"],
    )

    tas_raw, tas_baseline = prepare_series(
        tas_df,
        ["period_change_abs", "trend_change_abs", "trend_change"],
    )

    models = [
        model
        for model in MODEL_ORDER
        if model in tas_raw.index or model in pr_raw.index
    ]

    all_models = [BASELINE_LABEL, *models]

    display_labels = [
        "RegCM5 ensemble" if model == BASELINE_LABEL else model
        for model in all_models
    ]

    tas_values = tas_raw.reindex(all_models).to_numpy()
    pr_values = pr_raw.reindex(all_models).to_numpy()

    y = np.arange(len(all_models))

    styles = [bar_style(model) for model in all_models]
    colours = [style[0] for style in styles]
    hatches = [style[1] for style in styles]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 8),
        sharey=True,
    )

    for ax, values, baseline, xlabel, title in [
        (
            axes[0],
            tas_values,
            tas_baseline,
            "Trend (°C)",
            "Temperature",
        ),
        (
            axes[1],
            pr_values,
            pr_baseline,
            "Trend (%)",
            "Precipitation",
        ),
    ]:
        bars = ax.barh(
            y,
            values,
            color=colours,
            edgecolor="black",
            linewidth=0.8,
            alpha=0.95,
        )

        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)

        ax.axvline(
            baseline,
            color="#4D4D4D",
            linewidth=1.5,
            linestyle="--",
            zorder=2,
        )

        ax.set_yticks(y)
        ax.set_yticklabels(display_labels, fontsize=20)
        ax.set_xlabel(xlabel, fontsize=22)
        ax.set_title(title, fontsize=24)
        ax.grid(False)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].invert_yaxis()

    colour_proxies = [
        Patch(
            facecolor=colour,
            edgecolor="black",
            label=label,
        )
        for label, colour in [
            ("EQM", BC_COLOR["EQM"]),
            ("CDF-t", BC_COLOR["CDF-t"]),
            ("dOTC", BC_COLOR["dOTC"]),
            ("RegCM5 ensemble", BC_COLOR["RegCM5 ensemble"]),
            ("fine-scale EQM", BC_COLOR["fine-scale EQM"]),
        ]
    ]

    stage_proxies = [
        Patch(
            facecolor="white",
            edgecolor="black",
            hatch=HATCH_BY_STAGE[stage],
            label=stage,
        )
        for stage in [
            "Bilinear",
            "U-Net",
            "CFM",
            "fine-scale EQM",
        ]
    ]

    fig.legend(
        handles=stage_proxies,
        loc="lower center",
        bbox_to_anchor=(0.38, 0.01),
        ncol=1,
        frameon=False,
        fontsize=18,
    )

    fig.legend(
        handles=colour_proxies,
        loc="lower center",
        bbox_to_anchor=(0.62, 0.01),
        ncol=1,
        frameon=False,
        fontsize=18,
    )

    fig.subplots_adjust(
        bottom=0.32,
        left=0.08,
        right=0.97,
        wspace=0.08,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=300)

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot temperature and precipitation trends."
    )

    parser.add_argument(
        "--pr",
        required=True,
        type=Path,
        help="Path to the precipitation trend CSV.",
    )

    parser.add_argument(
        "--tas",
        required=True,
        type=Path,
        help="Path to the temperature trend CSV.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Figures/Trends.pdf"),
        help="Output figure path.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the figure interactively.",
    )

    args = parser.parse_args()

    plot_trends(
        pr_path=args.pr,
        tas_path=args.tas,
        output_path=args.output,
        show=args.show,
    )


if __name__ == "__main__":
    main()




"""python plot_trends.py \
  --pr  Tables/trend_allvars_pr.csv \
  --tas Tables/trend_allvars_tas.csv \
  --output Figures/Trends.pdf
"""