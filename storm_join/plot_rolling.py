"""Plot the rolling-origin allocation results.

From the project root, after `python -m storm_join.rolling_evaluation`, run:
  uv run --python 3.13 --with matplotlib==3.10.7 python -m storm_join.plot_rolling
"""

import json

from .plot_results import BACKGROUND, GRID, INK, MUTED, PLOTS, RESULTS, heading, plt, style_axis
from .plot_results import MaxNLocator, np


SUMMARY = RESULTS / "rolling_summary.json"
LABELS = {
    "unconditional": "Unconditional", "size_only": "County size only", "practitioner": "Customers × overlap",
    "ridge": "Ridge point forecast", "quantile": "Quantile regression", "knn": "kNN", "tree": "CART",
    "rf": "Random forest", "storm_scenarios": "Storm scenarios, expected loss", "cvar_80": "CVaR 80%",
    "cvar_90": "CVaR 90%", "cvar_95": "CVaR 95%", "robust": "Budgeted robust",
}
GROUPS = (
    ("Baselines", ("size_only", "practitioner", "ridge", "quantile")),
    ("Conditional expected loss", ("knn", "tree", "rf", "storm_scenarios")),
    ("Tail-risk aware", ("cvar_80", "cvar_90", "cvar_95", "robust")),
)
# Validated categorical slots (dataviz reference palette) in fixed order; three fall under 3:1
# contrast on the background, so every line is also labeled directly.
SERIES = (("size_only", "#2a78d6"), ("ridge", "#eb6834"), ("rf", "#1baf7a"), ("storm_scenarios", "#eda100"),
          ("cvar_90", "#e87ba4"))
FLEET_SETTINGS = (("fleet_10pct", 0.10), ("primary", 0.25), ("fleet_50pct", 0.50), ("fleet_100pct", 1.00))


def prescriptiveness_chart(summary):
    """Primary-setting P with storm-resampled 95% intervals, grouped by policy family."""
    result = summary["settings_results"]["primary"]
    policies = result["policies"]
    entries = []
    for group, names in GROUPS:
        present = [name for name in names if name in policies]
        if present:
            entries += [("group", group)] + [("policy", name) for name in present]
    fig, ax = plt.subplots(figsize=(9.4, 2.2 + 0.40 * len(entries)))
    fig.subplots_adjust(left=0.30, right=0.95, top=1 - 1.45 / (2.2 + 0.40 * len(entries)), bottom=0.10)
    seasons = summary["test_seasons"]
    heading(fig, "Coefficient of prescriptiveness",
            f"Rolling-origin test, {seasons[0]}–{seasons[-1]} · {result['test_storms']} storms · "
            "fleet 25% of the decision-time forecast")
    ax.set_facecolor(BACKGROUND)
    positions = np.arange(len(entries))
    for position, (kind, name) in zip(positions, entries):
        if kind == "group":
            if position:
                ax.axhline(position - 0.5, color=GRID, linewidth=1)
            continue
        value = policies[name]["prescriptiveness"]
        interval = policies[name]["prescriptiveness_95ci"]
        if interval:
            ax.plot(interval, [position, position], color=MUTED, linewidth=2, solid_capstyle="round")
        if value is not None:
            ax.plot(value, position, "o", markersize=8, color=INK, markeredgecolor=BACKGROUND, markeredgewidth=2)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.axvline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_yticks(positions, [LABELS.get(name, name) for _, name in entries])
    for label, (kind, _) in zip(ax.get_yticklabels(), entries):
        if kind == "group":
            label.set_fontweight("bold")
            label.set_color(MUTED)
    ax.set_ylim(len(entries) - 0.5, -0.5)
    low, high = ax.get_xlim()
    ax.set_xlim(min(low, -0.05), max(high, 1.05))
    for x, text, side, shift in ((0, "Unconditional", "left", 5), (1, "Perfect foresight", "right", -5)):
        ax.annotate(text, (x, 0), xytext=(shift, 0), textcoords="offset points", ha=side, va="center",
                    fontsize=8, color=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="x", color=GRID)
    style_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("P: share of the unconditional-to-perfect-foresight loss gap closed", color=MUTED, fontsize=10)
    return fig


def spread_labels(values, minimum):
    """Nudge sorted label positions apart by at least ``minimum`` while keeping their order."""
    order = np.argsort(values)
    placed = np.asarray(values, dtype=float)[order].copy()
    for index in range(1, len(placed)):
        placed[index] = max(placed[index], placed[index - 1] + minimum)
    result = np.empty(len(values))
    result[order] = placed
    return result


def fleet_chart(summary):
    """P of selected policies as the fleet grows from 10% to 100% of the decision-time forecast."""
    results = summary["settings_results"]
    fig, ax = plt.subplots(figsize=(9.4, 6.0))
    fig.subplots_adjust(left=0.10, right=0.76, top=0.70, bottom=0.12)
    heading(fig, "Prescriptiveness by fleet size", "Rolling-origin test · fleet as a share of each storm's forecast")
    ax.set_facecolor(BACKGROUND)
    fractions = [fraction for setting, fraction in FLEET_SETTINGS if setting in results]
    ends = []
    for name, color in SERIES:
        values = [results[setting]["policies"][name]["prescriptiveness"] for setting, _ in FLEET_SETTINGS
                  if setting in results]
        values = [np.nan if value is None else value for value in values]
        ax.plot(fractions, values, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=BACKGROUND, markeredgewidth=2, label=LABELS[name])
        if np.isfinite(values[-1]):
            ends.append((name, values[-1]))
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(fractions, [f"{fraction:.0%}" for fraction in fractions])
    ax.minorticks_off()
    low, high = ax.get_ylim()
    for (name, value), placed in zip(ends, spread_labels([value for _, value in ends], 0.045 * (high - low))):
        ax.annotate(LABELS[name], (fractions[-1], value), xytext=(fractions[-1] * 1.08, placed),
                    textcoords="data", va="center", fontsize=9, color=INK, annotation_clip=False)
    ax.grid(axis="y", color=GRID)
    style_axis(ax)
    ax.set_xlabel("Fleet size", color=MUTED, fontsize=10)
    ax.set_ylabel("P", color=MUTED, fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=3, frameon=False, fontsize=9, labelcolor=INK,
              borderaxespad=0)
    return fig


def frontier_chart(summary):
    """The mean-CVaR trade-off as the CVaR weight rises: as planned, and as realized on test storms."""
    points = summary["frontier"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.0))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.15, wspace=0.28)
    heading(fig, "Mean loss against tail loss",
            "Minimum (1 − w)·mean + w·CVaR 90% over joint storm scenarios · primary setting")
    panels = (
        (axes[0], "mean_predicted_cvar90", "mean_predicted_loss", "Planned: CVaR 90% of the storm's loss",
         "Planned mean loss"),
        (axes[1], "realized_tail_cvar80", "mean_realized_loss", "Realized: mean of the costliest 20% of storms",
         "Realized mean loss"),
    )
    for ax, x_key, y_key, x_label, y_label in panels:
        ax.set_facecolor(BACKGROUND)
        x = [point[x_key] for point in points]
        y = [point[y_key] for point in points]
        ax.plot(x, y, color=SERIES[0][1], linewidth=2, marker="o", markersize=8, markeredgecolor=BACKGROUND,
                markeredgewidth=2)
        for point, label in ((points[0], "w = 0"), (points[-1], f"w = {points[-1]['risk_weight']:g}")):
            ax.annotate(label, (point[x_key], point[y_key]), xytext=(8, 6), textcoords="offset points",
                        fontsize=9, color=INK)
        ax.grid(color=GRID)
        style_axis(ax)
        ax.set_xlabel(x_label, color=MUTED, fontsize=10)
        ax.set_ylabel(y_label, color=MUTED, fontsize=10)
    return fig


def main():
    summary = json.loads(SUMMARY.read_text())
    PLOTS.mkdir(parents=True, exist_ok=True)
    for name, chart in (("11_rolling_prescriptiveness", prescriptiveness_chart),
                        ("12_rolling_fleet_size", fleet_chart), ("13_mean_cvar_frontier", frontier_chart)):
        figure = chart(summary)
        figure.savefig(PLOTS / f"{name}.png", dpi=200, facecolor=BACKGROUND)
        plt.close(figure)
        print(f"Wrote {PLOTS / f'{name}.png'}")


if __name__ == "__main__":
    main()
