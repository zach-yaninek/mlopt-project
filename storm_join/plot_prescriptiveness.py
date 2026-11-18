"""Plot allocation prescriptiveness on validation and test storms.

Run from the project root with `python -m storm_join.plot_prescriptiveness`.

The chart names the forecast design behind its models, read from the summary:
chart 08 (the fixed-split backtest) and chart 09 (the SPO+ grid experiment)
show models of the same names. Its subtitle opens with the design and a
footnote lists the models' inputs. The adopted design's test bars read "Test",
not "Held-out test", because those storms also entered the rule that adopted
it. forecast_design serves chart 10 as well.
"""

import argparse
import json
from pathlib import Path

from .plot_feature_correlations import design_note
from .plot_results import BACKGROUND, CONSTANT, GRID, INK, MUTED, NEIGHBORS, PLOTS, REGRESSIONS, RESULTS
from .plot_results import MaxNLocator, heading, np, plt, style_axis
from .regression import ADOPTED, ADOPTED_CANDIDATE, CANDIDATES, FEATURE_NAMES


SUMMARY = RESULTS / "expected_allocation_summary.json"
OUTPUT = PLOTS / "08_prescriptiveness.png"
MODEL_LABELS = ({name: label for name, (label, _) in NEIGHBORS.items()} | {"ridge": REGRESSIONS["ridge"][0]}
                | {"size_only": "County size only"})
# Model names in running text; listed() capitalizes the first one where a sentence starts with it.
PROSE_NAMES = {"knn": "kNN", "tree": "CART", "rf": "random forest", "ridge": "Ridge", "least_squares": "least squares",
               "spo_plus": "SPO+"}
SPLITS = (
    ("validation", "#778da8", -0.16),
    ("test", "#087c73", 0.16),
)
NOTE_LINE_INCHES = 0.19  # one footnote line at 9 pt with 1.5 line spacing
P_NOTE = "P = 0 matches the covariate-free unconditional policy. P = 1 reaches perfect foresight on scored counties."
SPO_PLUS_NOTE = "* SPO+ uses quarter-crew increments. All policies and benchmarks shown use that grid."


def candidate_columns(names, family):
    """The columns after the 11 base features in a recorded feature list, which must start with those 11."""
    if tuple(names[:len(FEATURE_NAMES)]) != FEATURE_NAMES:
        raise ValueError(f"The {family} features {names} do not start with the 11 base features")
    return tuple(names[len(FEATURE_NAMES):])


def listed(names):
    """Join names to open a sentence: 'kNN', 'Ridge and SPO+' or 'kNN, CART and random forest'."""
    text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return text if text.startswith("kNN") else text[0].upper() + text[1:]


def forecast_design(summary, names=PROSE_NAMES):
    """Name the forecast design behind a summary's models.

    Returns the subtitle's opening tag, footnote lines on the models' inputs, and the label of the test bars. A run
    on the adopted design records it under 'design', with each model's family under 'forecast_policies'; ``names``
    gives those models' names in the footnote. A run on the original design records no design block, and an SPO+
    run then records its linear model's 11 base features. Any other design is refused rather than mislabeled.
    """
    start, end = summary["splits"]["test"]["years"]
    design = summary.get("design")
    if design is None:
        names = summary.get("linear_model", {}).get("feature_names", list(FEATURE_NAMES))
        if candidate_columns(names, "linear"):
            raise ValueError(f"A summary without a 'design' block records candidate columns: {names}")
        return ("11 base features",
                [f"Every forecast model here uses the 11 base features, not the adopted {ADOPTED_CANDIDATE} design."],
                "Held-out test")
    if design.get("name") != ADOPTED or design.get("candidate") != ADOPTED_CANDIDATE:
        raise ValueError(f"Unexpected forecast design {design.get('name')!r}, candidate {design.get('candidate')!r}")
    entry = CANDIDATES[ADOPTED_CANDIDATE]
    expected = {"linear": entry.linear, "neighbor": entry.neighbor}
    recorded = summary.get("linear_model", {}).get("feature_names")
    if recorded is not None and recorded != design["feature_names"].get("linear"):
        raise ValueError(f"The linear model records {recorded}, not the design's linear features")
    notes = []
    for family in ("neighbor", "linear"):
        models = [model for model, used in design["forecast_policies"].items()
                  if used == family and model in summary["models"]]
        if not models:
            continue
        if family not in design["feature_names"]:
            raise ValueError(f"The design records no {family} features for {models}")
        unnamed = [model for model in models if model not in names]
        if unnamed:
            raise ValueError(f"No footnote name for {unnamed}")
        columns = candidate_columns(design["feature_names"][family], family)
        if columns != expected[family]:
            raise ValueError(f"The {family} design records {columns}, not {ADOPTED_CANDIDATE}'s {expected[family]}")
        notes.append(design_note(columns, listed([names[model] for model in models])))
    notes.append(f"The {start}–{end} test storms also entered the rule that adopted this design, so they are not "
                 "an untouched holdout.")
    return f"Adopted {ADOPTED_CANDIDATE} design", notes, "Test"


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
        for split, _, _ in SPLITS
    }
    if not all(np.all(np.isfinite(scores)) for scores in values.values()):
        raise ValueError("Prescriptiveness scores must be finite")
    tag, design_notes, test_label = forecast_design(summary)
    titles = {"validation": "Validation", "test": test_label}
    notes = ([SPO_PLUS_NOTE] if has_spo_plus else []) + design_notes + [summary.get("plot_note", P_NOTE)]

    # Extra footnote lines lengthen the figure below the axes; the axes and the space above them keep their size.
    base_height = 2.65 + 0.65 * len(labels)
    extra = NOTE_LINE_INCHES * (len(notes) - (2 if has_spo_plus else 1))
    height = base_height + extra
    fig, ax = plt.subplots(figsize=(9.4, height))
    # The SPO+ chart's longest label, "Least-squares linear*", needs a wider margin.
    fig.subplots_adjust(left=0.215 if has_spo_plus else 0.165, right=0.945,
                        top=1 - 0.282 * base_height / height, bottom=(0.225 * base_height + extra) / height)
    subtitle = summary.get("plot_subtitle",
                           "Expected-loss allocation for neighbor models · Point-forecast allocation for Ridge")
    heading(fig, "Coefficient of prescriptiveness", f"{tag} · {subtitle}")
    ax.set_facecolor(BACKGROUND)
    rows = np.arange(len(labels))
    for split, color, offset in SPLITS:
        start, end = summary["splits"][split]["years"]
        ax.barh(rows + offset, values[split], height=0.27, color=color, label=f"{titles[split]} · {start}–{end}")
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
    # Multi-line text grows upward from its last line, which keeps its place above the bottom edge.
    fig.text(0.055, (0.05 if has_spo_plus else 0.07) * base_height / height, "\n".join(notes), fontsize=9,
             color=MUTED, linespacing=1.5)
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
