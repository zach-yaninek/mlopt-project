"""Plot allocation prescriptiveness on validation and held-out test storms.

Run from the project root with `python -m storm_join.plot_prescriptiveness`.
"""

import argparse
import json
from pathlib import Path

from .plot_results import BACKGROUND, CONSTANT, GRID, INK, MUTED, NEIGHBORS, PLOTS, REGRESSIONS, RESULTS
from .plot_results import MaxNLocator, heading, np, plt, style_axis


SUMMARY = RESULTS / "expected_allocation_summary.json"
OUTPUT = PLOTS / "08_prescriptiveness.png"
MODEL_LABELS = ({name: label for name, (label, _) in NEIGHBORS.items()} | {"ridge": REGRESSIONS["ridge"][0]}
                | {"size_only": "County size only"})
SPLITS = (
    ("validation", "Validation", "#778da8", -0.16),
    ("test", "Held-out test", "#087c73", 0.16),
)


def prescriptiveness_chart(summary):
    """Return grouped validation and test bars around their common zero line."""
    has_spo_plus = "spo_plus" in summary["models"]
    labels = MODEL_LABELS
    if has_spo_plus:
        labels = {key: value for key, value in MODEL_LABELS.items() if key != "size_only"}
        labels |= {"least_squares": "Least-squares linear*", "spo_plus": "SPO+ linear*",
                   "size_only": MODEL_LABELS["size_only"]}
    labels = {key: value for key, value in labels.items() if key in summary["models"]}
    values = {
        split: np.array([summary["models"][model][f"{split}_prescriptiveness"] for model in labels])
        for split, _, _, _ in SPLITS
    }
    if not all(np.all(np.isfinite(scores)) for scores in values.values()):
        raise ValueError("Prescriptiveness scores must be finite")

    fig, ax = plt.subplots(figsize=(9.4, 2.65 + 0.65 * len(labels)))
    # The SPO+ chart's longest label, "Least-squares linear*", needs a wider margin.
    fig.subplots_adjust(left=0.215 if has_spo_plus else 0.165, right=0.945, top=0.718, bottom=0.225)
    heading(fig, "Coefficient of prescriptiveness",
            summary.get("plot_subtitle", "Expected-loss allocation for neighbor models · Point-forecast allocation for Ridge"))
    ax.set_facecolor(BACKGROUND)
    rows = np.arange(len(labels))
    for split, title, color, offset in SPLITS:
        start, end = summary["splits"][split]["years"]
        ax.barh(rows + offset, values[split], height=0.27, color=color, label=f"{title} · {start}–{end}")
        for row, value in zip(rows, values[split], strict=True):
            direction = -1 if value < 0 else 1
            ax.annotate(f"{value:.3f}", (value, row + offset), xytext=(6 * direction, 0),
                        textcoords="offset points", ha="left" if direction > 0 else "right",
                        va="center", fontsize=10, color=INK)

    lower = min(0, *(scores.min() for scores in values.values()))
    upper = max(0, *(scores.max() for scores in values.values()))
    span = max(upper - lower, 0.1)
    ax.set_xlim(lower - 0.14 * span if lower < 0 else 0, upper + 0.16 * span)
    ax.set_yticks(rows, list(labels.values()))
    ax.set_ylim(len(rows) - 0.54, -0.54)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="x", color=GRID)
    style_axis(ax)
    ax.tick_params(axis="y", labelsize=11, pad=10)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=CONSTANT, linewidth=0.8)
    ax.set_xlabel("Coefficient P", color=MUTED, fontsize=10, labelpad=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.065), ncol=2, frameon=False, labelcolor=MUTED,
              borderaxespad=0, fontsize=10, handlelength=1.25)
    note = summary.get("plot_note", "P = 0 matches the covariate-free unconditional policy. "
                                    "P = 1 reaches perfect foresight on scored counties.")
    if has_spo_plus:
        note = "* SPO+ uses quarter-crew increments. All policies and benchmarks shown use that grid.\n" + note
    fig.text(0.055, 0.05 if has_spo_plus else 0.07, note, fontsize=9, color=MUTED, linespacing=1.5)
    return fig


def main():
    """Read the saved allocation summary and write one PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SUMMARY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    summary = json.loads(args.input.read_text(encoding="utf-8"))
    figure = prescriptiveness_chart(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
