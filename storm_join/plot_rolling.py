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
    rows = [(group, name) for group, names in GROUPS for name in names if name in policies]
    fig, ax = plt.subplots(figsize=(9.4, 1.9 + 0.42 * len(rows)))
    fig.subplots_adjust(left=0.30, right=0.95, top=0.80, bottom=0.12)
    seasons = summary["test_seasons"]
    heading(fig, "Coefficient of prescriptiveness",
            f"Rolling-origin test, {seasons[0]}–{seasons[-1]} · {result['test_storms']} storms · "
            "fleet 25% of the decision-time forecast")
    ax.set_facecolor(BACKGROUND)
    positions = np.arange(len(rows))
    for position, (_, name) in zip(positions, rows):
        value = policies[name]["prescriptiveness"]
        interval = policies[name]["prescriptiveness_95ci"]
        if interval:
            ax.plot(interval, [position, position], color=MUTED, linewidth=2, solid_capstyle="round")
        if value is not None:
            ax.plot(value, position, "o", markersize=8, color=INK, markeredgecolor=BACKGROUND, markeredgewidth=2)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(positions, [LABELS[name] for _, name in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    starts = [i for i, (group, _) in enumerate(rows) if i == 0 or rows[i - 1][0] != group]
    for start in starts[1:]:
        ax.axhline(start - 0.5, color=GRID, linewidth=1)
    for start in starts:
        ax.annotate(rows[start][0], (0, start), xycoords=("axes fraction", "data"), xytext=(-180, 14),
                    textcoords="offset points", fontsize=9, color=MUTED, fontweight="bold")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.grid(axis="x", color=GRID)
    style_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("P: share of the unconditional-to-perfect-foresight loss gap closed", color=MUTED, fontsize=10)
    return fig


def fleet_chart(summary):
    """P of selected policies as the fleet grows from 10% to 100% of the decision-time forecast."""
    results = summary["settings_results"]
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    fig.subplots_adjust(left=0.10, right=0.78, top=0.78, bottom=0.14)
    heading(fig, "Prescriptiveness by fleet size", "Rolling-origin test · fleet as a share of each storm's forecast")
    ax.set_facecolor(BACKGROUND)
    fractions = [fraction for setting, fraction in FLEET_SETTINGS if setting in results]
    for name, color in SERIES:
        values = [results[setting]["policies"][name]["prescriptiveness"] for setting, _ in FLEET_SETTINGS
                  if setting in results]
        values = [np.nan if value is None else value for value in values]
        ax.plot(fractions, values, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor=BACKGROUND, markeredgewidth=2, label=LABELS[name])
        if np.isfinite(values[-1]):
            ax.annotate(LABELS[name], (fractions[-1], values[-1]), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks(fractions, [f"{fraction:.0%}" for fraction in fractions])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID)
    style_axis(ax)
    ax.set_xlabel("Fleet size", color=MUTED, fontsize=10)
    ax.set_ylabel("P", color=MUTED, fontsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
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
