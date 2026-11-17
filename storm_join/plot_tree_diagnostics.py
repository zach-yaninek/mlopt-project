"""Plot the final CART structure and random forest impurity importances.

The trees are refitted on the neighbor design that neighbor_metrics.json
records: with the adopted C3 design, the 11 base features plus the parametric
peak wind pw and the routine outage quantile x_ha_q90, read from
candidate_features.csv. Each refit must reproduce the saved test forecasts.

From the project root, run:
  uv run --python 3.13 --with-requirements storm_join/requirements.txt \
    --with matplotlib==3.10.7 python -m storm_join.plot_tree_diagnostics
"""

import json
from textwrap import fill

from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .neighbors import fit_neighbors
from .plot_feature_correlations import LABELS, design_note, saved_design
from .plot_results import GRID, INK, MUTED, NEIGHBORS, PLOTS, RESULTS, heading, np, plt, style_axis, test_predictions
from .regression import (
    CANDIDATE_FEATURES, FEATURE_NAMES, SPLIT_YEARS, Design, exposure_array, fraction_out, load_splits,
    modeling_arrays,
)


BRANCH_FILL = "#ffffff"
BRANCH_EDGE = "#95a7bd"
LEAF_FILL = "#d9eaf8"
LEAF_EDGE = "#6d9ac2"


def split_threshold(feature, threshold):
    """Format the split in the feature's displayed units."""
    if feature.startswith(("max_", "initial_")) and feature.endswith("_overlap_share"):
        return f"{threshold:.1%}"
    if feature == "pw":  # the continuous parametric peak wind
        return f"{threshold:.1f} kt"
    if feature in ("pw_sq", "ha_q90"):  # max(PW - 34, 0)² / 100, and log10 of the routine outage q90
        return f"{threshold:.3f}"
    if feature.endswith("_kt"):
        return f"{threshold:g} kt"
    if feature.endswith("_hours"):
        return f"{threshold:g} h"
    if feature.startswith("log_"):
        return f"{threshold:.3f}"
    return f"{threshold:,.0f}"


def cart_tree(model, sample, feature_names=FEATURE_NAMES):
    """Draw every split and terminal mean, with leaves spaced left to right; ``feature_names`` name the model's
    columns (the 11 base features unless given)."""
    tree = model.tree_
    positions = {}
    leaf_slots = iter(range(model.get_n_leaves()))

    def place(node, depth):
        left, right = tree.children_left[node], tree.children_right[node]
        x = next(leaf_slots) if left == right else (place(left, depth + 1) + place(right, depth + 1)) / 2
        positions[node] = (x, depth)
        return x

    place(0, 0)
    fig, ax = plt.subplots(figsize=(16, 8.8))
    fig.subplots_adjust(left=0.043, right=0.962, top=0.819, bottom=0.116)
    heading(fig, "CART outage regression tree",
            f"{sample}   ·   Depth {model.get_depth()}   ·   {model.get_n_leaves()} leaves")

    for node, (x, depth) in positions.items():
        left, right = tree.children_left[node], tree.children_right[node]
        count = tree.n_node_samples[node]
        if left == right:
            label = f"{tree.value[node, 0, 0]:.1%} out\nn = {count}"
            face, edge = LEAF_FILL, LEAF_EDGE
        else:
            for child in (left, right):
                child_x, child_depth = positions[child]
                ax.plot((x, child_x), (depth, child_depth), color=BRANCH_EDGE, linewidth=1.25, zorder=1)
            feature = feature_names[tree.feature[node]]
            threshold = split_threshold(feature, tree.threshold[node])
            label = f"{fill(LABELS[feature], width=21)}\n≤ {threshold}\nn = {count}"
            face, edge = BRANCH_FILL, BRANCH_EDGE
        ax.text(x, depth, label, ha="center", va="center", fontsize=10, color=INK, zorder=2,
                linespacing=1.21, bbox={"boxstyle": "round,pad=0.52", "fc": face, "ec": edge, "lw": 1.15})

    ax.set_xlim(-0.62, model.get_n_leaves() - 0.38)
    ax.set_ylim(model.get_depth() + 0.47, -0.47)
    ax.set_axis_off()
    fig.legend(handles=[
        Patch(facecolor=BRANCH_FILL, edgecolor=BRANCH_EDGE, label="Split condition"),
        Patch(facecolor=LEAF_FILL, edgecolor=LEAF_EDGE, label="Leaf mean, share of customers out"),
    ], loc="lower left", bbox_to_anchor=(0.05, 0.052), ncol=2, frameon=False, fontsize=10, labelcolor=MUTED)
    fig.text(0.055, 0.032, "Follow the left branch when the condition holds. n counts fitting rows. Values are rounded.",
             fontsize=10, color=MUTED)
    return fig


def forest_importance(model, sample, feature_names=FEATURE_NAMES):
    """Plot each feature's normalized squared-error impurity importance; ``feature_names`` name the model's
    columns (the 11 base features unless given)."""
    order = np.argsort(-model.feature_importances_, kind="stable")
    scores = model.feature_importances_[order]
    labels = [LABELS[feature_names[index]] for index in order]
    y = np.arange(len(labels))
    color = NEIGHBORS["rf"][1]
    fig, ax = plt.subplots(figsize=(11.6, 6.8))
    fig.subplots_adjust(left=0.265, right=0.93, top=0.783, bottom=0.18)
    heading(fig, "Random forest feature importance", f"{sample}   ·   {model.n_estimators} trees")
    ax.barh(y, scores, color=color, height=0.56, zorder=2)
    for row, score in zip(y, scores):
        ax.annotate(f"{score:.2%}", (score, row), xytext=(7, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=10)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(y) - 0.5, -0.5)
    ax.set_xlim(0, scores.max() * 1.18)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    style_axis(ax)
    ax.set_xlabel("Share of impurity-based importance", fontsize=10, color=MUTED, labelpad=11)
    fig.text(0.055, 0.04, "Importance comes from reductions in squared error at the forest’s training splits.",
             fontsize=10, color=MUTED)
    return fig


def main():
    """Recreate the selected refits on the saved neighbor design and verify them against the saved forecasts."""
    metrics = json.loads((RESULTS / "neighbor_metrics.json").read_text())
    names, extras = saved_design(RESULTS / "neighbor_metrics.json")
    splits, _, _ = load_splits(RESULTS / "county_storm.csv", CANDIDATE_FEATURES if extras else None)
    fit_rows = splits["train"] + splits["validation"]
    design = Design.fit(fit_rows, extras)  # the final refit's fills, which its test rows take too
    features, customers, _ = modeling_arrays(fit_rows, design)
    target = fraction_out(customers, exposure_array(fit_rows))
    test_features, _, _ = modeling_arrays(splits["test"], design)
    saved = test_predictions("neighbor_predictions.csv")
    models = {}
    for name in ("tree", "rf"):
        fit = fit_neighbors(name, features, target, random_state=metrics["random_state"],
                            **metrics["selected_parameters"][name])
        expected = [float(saved[row["storm_id"], row["fips_code"]][f"{name}_predicted_fraction_out"])
                    for row in splits["test"]]
        np.testing.assert_allclose(fit.weights(test_features) @ target, expected, rtol=1e-12, atol=1e-10)
        models[name] = fit.estimator

    start, end = SPLIT_YEARS["train"].start, SPLIT_YEARS["validation"].stop - 1
    sample = f"{start}–{end} refit   ·   {len(fit_rows)} county–storm rows"
    PLOTS.mkdir(exist_ok=True)
    note = design_note(extras, "kNN, CART and random forest")
    for name, figure in (
        ("05_cart_tree.png", cart_tree(models["tree"], sample, names)),
        ("06_rf_feature_importance.png", forest_importance(models["rf"], sample, names)),
    ):
        if note:
            figure.text(0.055, 0.008, note, fontsize=9, color=MUTED)
        output = PLOTS / name
        figure.savefig(output, dpi=180)
        plt.close(figure)
        print(output)


if __name__ == "__main__":
    main()
