"""Compare training objectives for the same continuous crew allocation problem.

The subtitle opens with the forecast design behind both models and a footnote
lists their inputs (plot_prescriptiveness.forecast_design); the adopted
design's test row reads "Test", because those storms entered the rule that
adopted it.
"""

import argparse
import json
from pathlib import Path

from .plot_prescriptiveness import NOTE_LINE_INCHES, forecast_design
from .plot_results import (
    BACKGROUND, CONSTANT, GRID, INK, MUTED, PLOTS, RESULTS,
    MaxNLocator, heading, np, plt, style_axis,
)


SUMMARY = RESULTS / "spo_continuous_summary.json"
OUTPUT = PLOTS / "10_spo_training_comparison.png"
SPLITS = ("validation", "test")
NAMES = {"mse": "squared error", "spo_plus": "SPO+"}
NOTES = ("P measures the fraction of the loss gap from unconditional allocation to perfect foresight that the policy "
         "closes.",
         "Both policies are scored on the same counties. The loss difference is SPO+ minus squared error.")
MODELS = (
    ("mse", "Squared error", "#7559a8", -0.15),
    ("spo_plus", "SPO+", "#087c73", 0.15),
)


def training_comparison_chart(summary):
    """Show the prescriptiveness scores and the realized loss behind them."""
    scores = np.array([
        [summary["models"][model][f"{split}_prescriptiveness"] for model, *_ in MODELS]
        for split in SPLITS
    ], dtype=float)
    losses = np.array([
        [summary["models"][model][f"{split}_mean_realized_storm_loss"] for model, *_ in MODELS]
        for split in SPLITS
    ], dtype=float)
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(losses)):
        raise ValueError("The comparison requires finite prescriptiveness and loss values")

    tag, design_notes, test_label = forecast_design(summary, NAMES)
    titles = {"validation": "Validation", "test": test_label}
    labels = []
    for index, split in enumerate(SPLITS):
        start, end = summary["splits"][split]["years"]
        labels.append(f"{titles[split]}\n{start}–{end}")
        benchmarks = summary["benchmarks"][split]
        baseline, oracle = benchmarks["unconditional_loss"], benchmarks["oracle_loss"]
        if baseline <= oracle or not np.allclose(scores[index], (baseline - losses[index]) / (baseline - oracle)):
            raise ValueError(f"Prescriptiveness disagrees with {split} losses and benchmarks")

    # Design footnote lines lengthen the figure below the panels; the panels and the space above them keep their size.
    base_height = 5.35
    extra = NOTE_LINE_INCHES * len(design_notes)
    height = base_height + extra
    figure, (chart, table) = plt.subplots(1, 2, figsize=(11.6, height), width_ratios=(1.04, 1))
    figure.subplots_adjust(left=0.153, right=0.95, top=1 - 0.305 * base_height / height,
                           bottom=(0.215 * base_height + extra) / height, wspace=0.25)
    heading(figure, "Squared error versus SPO+",
            f"{tag} · Same linear model architecture · Same continuous crew allocation problem")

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
    figure.legend(*chart.get_legend_handles_labels(), loc="upper left",
                  bbox_to_anchor=(0.145, 1 - 0.166 * base_height / height),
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

    figure.text(0.055, 0.051 * base_height / height, "\n".join([*design_notes, *NOTES]), color=MUTED, fontsize=9,
                linespacing=1.5)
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
