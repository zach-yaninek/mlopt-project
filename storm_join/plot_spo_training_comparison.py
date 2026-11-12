"""Compare training objectives for the same continuous crew allocation problem."""

import argparse
import json
from pathlib import Path

from .plot_results import (
    BACKGROUND, CONSTANT, GRID, INK, MUTED, PLOTS, RESULTS,
    MaxNLocator, heading, np, plt, style_axis,
)


SUMMARY = RESULTS / "spo_continuous_summary.json"
OUTPUT = PLOTS / "10_spo_training_comparison.png"
SPLITS = (("validation", "Validation"), ("test", "Held-out test"))
MODELS = (
    ("mse", "Squared error", "#7559a8", -0.15),
    ("spo_plus", "SPO+", "#087c73", 0.15),
)


def training_comparison_chart(summary):
    """Show the prescriptiveness scores and the realized loss behind them."""
    scores = np.array([
        [summary["models"][model][f"{split}_prescriptiveness"] for model, *_ in MODELS]
        for split, _ in SPLITS
    ], dtype=float)
    losses = np.array([
        [summary["models"][model][f"{split}_mean_realized_storm_loss"] for model, *_ in MODELS]
        for split, _ in SPLITS
    ], dtype=float)
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(losses)):
        raise ValueError("The comparison requires finite prescriptiveness and loss values")

    labels = []
    for index, (split, label) in enumerate(SPLITS):
        start, end = summary["splits"][split]["years"]
        labels.append(f"{label}\n{start}–{end}")
        benchmarks = summary["benchmarks"][split]
        baseline, oracle = benchmarks["unconditional_loss"], benchmarks["oracle_loss"]
        if baseline <= oracle or not np.allclose(scores[index], (baseline - losses[index]) / (baseline - oracle)):
            raise ValueError(f"Prescriptiveness disagrees with {split} losses and benchmarks")

    figure, (chart, table) = plt.subplots(1, 2, figsize=(11.6, 5.35), width_ratios=(1.04, 1))
    figure.subplots_adjust(left=0.153, right=0.95, top=0.695, bottom=0.215, wspace=0.25)
    heading(figure, "Squared error versus SPO+",
            "Same linear model architecture · Same continuous crew allocation problem")

    rows = np.arange(len(SPLITS))
    chart.set_facecolor(BACKGROUND)
    chart.set_title("Coefficient of prescriptiveness", loc="left", color=INK, fontsize=13,
                    fontweight="bold", pad=14)
    for column, (_, label, color, offset) in enumerate(MODELS):
        chart.barh(rows + offset, scores[:, column], height=0.25, color=color, label=label)
        for row, score in zip(rows, scores[:, column], strict=True):
            direction = -1 if score < 0 else 1
            chart.annotate(f"{score:.3f}", (score, row + offset), xytext=(6 * direction, 0),
                           textcoords="offset points", va="center", ha="left" if direction > 0 else "right",
                           color=INK, fontsize=10)

    lower, upper = min(0, scores.min()), max(0, scores.max())
    span = max(upper - lower, 0.1)
    chart.set_xlim(lower - 0.17 * span if lower < 0 else 0, upper + 0.17 * span)
    chart.set_ylim(1.51, -0.53)
    chart.set_yticks(rows, labels)
    chart.xaxis.set_major_locator(MaxNLocator(nbins=5))
    chart.grid(axis="x", color=GRID)
    style_axis(chart)
    chart.tick_params(axis="y", labelsize=10, pad=10)
    chart.spines["left"].set_visible(False)
    chart.axvline(0, color=CONSTANT, linewidth=0.8)
    chart.set_xlabel("Coefficient P", color=MUTED, fontsize=10, labelpad=8)
    figure.legend(*chart.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.145, 0.834),
                  ncol=2, frameon=False, fontsize=10, labelcolor=MUTED, handlelength=1.2)

    table.set(xlim=(0, 1), ylim=chart.get_ylim())
    table.set_axis_off()
    table.set_title("Mean realized storm loss", loc="left", color=INK, fontsize=13, fontweight="bold", pad=14)
    for x, title, color in zip((0.30, 0.59, 0.98), ("Squared error", "SPO+", "SPO+ − MSE"),
                               (MODELS[0][2], MODELS[1][2], MUTED), strict=True):
        table.text(x, -0.36, title, ha="right", va="center", fontsize=10, color=color, fontweight="bold")
    table.hlines((-0.21, 0.5, 1.29), 0.015, 0.98, color=GRID, linewidth=0.9)
    for row, (mse, spo) in zip(rows, losses, strict=True):
        for x, value in zip((0.30, 0.59, 0.98), (f"{mse:,.3f}", f"{spo:,.3f}", f"{spo-mse:+,.3f}"), strict=True):
            table.text(x, row, value, ha="right", va="center", fontsize=12, color=INK)

    figure.text(0.055, 0.051,
                "P measures the fraction of the loss gap from unconditional allocation to perfect foresight that the policy closes.\n"
                "Both policies are scored on the same counties. The loss difference is SPO+ minus squared error.",
                color=MUTED, fontsize=9, linespacing=1.5)
    return figure


def main():
    """Read the saved comparison and write its figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SUMMARY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    summary = json.loads(args.input.read_text(encoding="utf-8"))
    figure = training_comparison_chart(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
