"""Render Matplotlib diagnostics from the saved storm-held-out forecasts.

From the project root, run:
  uv run --python 3.13 --with matplotlib==3.10.7 python -m storm_join.plot_results
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter


RESULTS = Path(__file__).resolve().parent / "results"
PLOTS = RESULTS / "plots"
INK = "#16243a"
MUTED = "#4b5b70"
BACKGROUND = "#f6f8fc"
GRID = "#e0e6ef"
CONSTANT = "#737f92"
HIGHLIGHT = "#a52d62"
NEIGHBORS = {"knn": ("kNN", "#226ca6"), "tree": ("CART", "#b95124"), "rf": ("Random forest", "#16816b")}
REGRESSIONS = {"ridge": ("Ridge", "#7559a8"), "lasso": ("Lasso", "#8a691f"), "elastic_net": ("Elastic Net", "#465875")}
MODELS = {**NEIGHBORS, **REGRESSIONS}


def count_label(value, _position=None):
    """Format customer counts on both small and million-scale axes."""
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def heading(fig, title, subtitle):
    """Align shared figure titles, subtitles, and background."""
    fig.patch.set_facecolor(BACKGROUND)
    fig.text(0.055, 0.945, title, color=INK, fontsize=23, fontweight="bold", va="top")
    fig.text(0.055, 0.865, subtitle, color=MUTED, fontsize=11, va="top")


def style_axis(ax):
    """Give the panels unobtrusive ticks, grids, and boundaries."""
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors=MUTED, length=0, pad=7, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)


def comparison(neighbor_metrics, regression_metrics):
    """Compare identical test rows using the saved storm-balanced errors."""
    results = {**regression_metrics["test"]["storm_balanced"], **neighbor_metrics["test"]["storm_balanced"]}
    models = {**MODELS, "intercept_only": ("Constant fraction", CONSTANT)}
    labels = [label for label, _ in models.values()]
    y = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.9), sharey=True)
    fig.subplots_adjust(left=0.183, right=0.958, top=0.755, bottom=0.21, wspace=0.24)
    sample = neighbor_metrics["split_audit"]["test"]
    start, end = sample["years"]
    heading(fig, "How the outage forecasts compare",
            f"{start}–{end} holdout   ·   {sample['included_rows']} county–storm rows   ·   "
            f"{sample['included_storms']} storms weighted equally")

    for ax, metric, title in zip(axes, ("rmse", "mae"), ("RMSE", "MAE")):
        values = np.array([results[key][metric] for key in models])
        span = np.ptp(values)
        ax.set_xlim(values.min() - 0.14 * span, values.max() + 0.34 * span)
        for row in y[::2]:
            ax.axhspan(row - 0.43, row + 0.43, color="#f2f5fa", zorder=0)
        ax.axvline(results["intercept_only"][metric], color=CONSTANT, linestyle=(0, (4, 3)), linewidth=1.2)
        for value, row, (key, (_, color)) in zip(values, y, models.items()):
            marker = "s" if key in REGRESSIONS else "o"
            ax.scatter(value, row, s=58, color=color, marker=marker, edgecolors="white", linewidths=0.9, zorder=3)
            ax.annotate(f"{value / 1000:.1f}k", (value, row), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=11)
        ax.set_yticks(y, labels)
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(count_label))
        ax.grid(axis="x", color=GRID)
        style_axis(ax)

    fig.supxlabel("Forecast error in customers out (zoomed axes)", y=0.11, fontsize=10, color=MUTED)
    fig.legend(handles=[
        Line2D([], [], color=NEIGHBORS["knn"][1], marker="o", linestyle="none", label="Neighbor models"),
        Line2D([], [], color=REGRESSIONS["ridge"][1], marker="s", linestyle="none", label="Regularized regressions"),
        Line2D([], [], color=CONSTANT, linestyle=(0, (4, 3)), label="Constant fraction"),
    ], loc="lower center", bbox_to_anchor=(0.56, 0.025), ncol=3, frameon=False, fontsize=9, labelcolor=MUTED)
    return fig


def forecast_check(rows, extreme, storm_names):
    """Show row-level forecasts against reported peaks and the identity line."""
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 8.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.092, right=0.966, top=0.788, bottom=0.175, wspace=0.18, hspace=0.3)
    heading(fig, "Predicted versus observed peak outages",
            "Each dot is one held-out county–storm   ·   Peaks net of the background peak, capped at customers served   ·   Logarithmic above 100")
    actual = np.array([int(row["actual_excess_customers_out"]) for row in rows])
    max_actual = int(extreme["actual_excess_customers_out"])
    ticks = [0, 100, 1_000, 10_000, 100_000, 1_000_000]
    predictions = {
        key: np.array([float(row[f"{key}_predicted_excess_customers_out"]) for row in rows]) for key in MODELS
    }
    limit = max(actual.max(), *(values.max() for values in predictions.values())) * 1.36
    for ax, (key, (label, color)) in zip(axes.flat, MODELS.items()):
        ax.plot([0, limit], [0, limit], linestyle=(0, (4, 3)), color=CONSTANT, linewidth=1.15)
        marker = "s" if key in REGRESSIONS else "o"
        ax.scatter(actual, predictions[key], s=23, color=color, marker=marker, alpha=0.45, linewidths=0)
        peak_prediction = float(extreme[f"{key}_predicted_excess_customers_out"])
        ax.scatter(max_actual, peak_prediction, s=62, color=HIGHLIGHT, marker="D",
                   edgecolors="white", linewidths=0.95, zorder=4)
        ax.annotate(f"{peak_prediction / 1000:.1f}k", (max_actual, peak_prediction), xytext=(-6, -15),
                    textcoords="offset points", ha="right", va="top", color=HIGHLIGHT, fontsize=9, fontweight="bold")
        ax.set_xscale("symlog", linthresh=100)
        ax.set_yscale("symlog", linthresh=100)
        ax.set(xticks=ticks, yticks=ticks, xlim=(0, limit), ylim=(0, limit))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(count_label))
        ax.set_title(label, loc="left", color=color, fontsize=13, fontweight="bold", pad=10)
        ax.grid(color=GRID, linewidth=0.8)
        style_axis(ax)

    fig.supylabel("Predicted excess customers out", x=0.031, y=0.48, fontsize=10, color=MUTED)
    fig.supxlabel("Observed excess customers out", y=0.102, fontsize=10, color=MUTED)
    storm_name = storm_names[extreme["storm_id"]]
    fig.legend(handles=[
        Line2D([], [], color=NEIGHBORS["knn"][1], marker="o", linestyle="none", label="Neighbor models"),
        Line2D([], [], color=REGRESSIONS["ridge"][1], marker="s", linestyle="none", label="Regularized regressions"),
        Line2D([], [], color=CONSTANT, linestyle=(0, (4, 3)), label="Perfect prediction"),
        Line2D([], [], color=HIGHLIGHT, marker="D", linestyle="none",
               label=f"{extreme['county']} County, {storm_name} ({max_actual:,} observed)"),
    ], loc="lower center", bbox_to_anchor=(0.53, 0.026), ncol=4, frameon=False, fontsize=9, labelcolor=MUTED)
    return fig


def scenario_distributions(cases, storm_names):
    """Show weighted scenarios and linear point forecasts on the same x scale."""
    targets = {(row["storm_id"], row["fips_code"]) for row in cases}
    scenarios = defaultdict(list)
    with (RESULTS / "neighbor_weights.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["query_storm_id"], row["query_fips_code"])
            if row["split"] == "test" and key in targets:
                scenarios[*key, row["model"]].append((float(row["scenario_excess_customers_out"]), float(row["weight"])))

    fig, (curves, points) = plt.subplots(2, 2, figsize=(11.6, 7.0), sharex="col", sharey="row",
                                        gridspec_kw={"height_ratios": (4.1, 1.25)})
    fig.subplots_adjust(left=0.12, right=0.96, top=0.741, bottom=0.195, wspace=0.13, hspace=0.11)
    heading(fig, "Weighted scenarios and linear point forecasts",
            "Curves show the share of scenario weight at or below each outage count. Squares show single forecasts.")
    largest_value = max(max(outcome for outcome, _ in values) for values in scenarios.values())
    case_peaks = [int(row["actual_excess_customers_out"]) for row in cases]
    linear_forecasts = [[float(row[f"{model}_predicted_excess_customers_out"]) for model in REGRESSIONS] for row in cases]
    limit = max(largest_value, *case_peaks, *map(max, linear_forecasts)) * 1.36
    subtitles = ("Median observed test row", "Largest observed test row")
    for index, (ax, row, subtitle, alignment) in enumerate(zip(curves, cases, subtitles, ("left", "right"))):
        key = (row["storm_id"], row["fips_code"])
        for model, (label, color) in NEIGHBORS.items():
            outcomes, weights = map(np.asarray, zip(*sorted(scenarios[*key, model])))
            cdf = weights.cumsum() / weights.sum()
            ax.step(np.r_[0, outcomes, limit], np.r_[0, cdf, 1], where="post", color=color, label=label, linewidth=2)
        actual = case_peaks[index]
        ax.axvline(actual, color=HIGHLIGHT, linestyle=(0, (4, 3)), linewidth=1.5)
        ax.annotate(f"Observed {actual:,}", (actual, 0.13), xytext=(7 if alignment == "left" else -7, 0),
                    textcoords="offset points", ha=alignment, va="center", color=HIGHLIGHT,
                    fontsize=9, fontweight="bold")
        ax.set_title(f"{row['county']} County, {storm_names[row['storm_id']]}", loc="left", color=INK,
                     fontsize=12.5, fontweight="bold", pad=24)
        ax.text(0, 1.033, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)
        ax.set_xscale("symlog", linthresh=100)
        ax.set(xlim=(0, limit), ylim=(0, 1.02), xticks=[0, 100, 1_000, 10_000, 100_000, 1_000_000])
        ax.xaxis.set_major_formatter(FuncFormatter(count_label))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(color=GRID, linewidth=0.8)
        style_axis(ax)

        point_ax = points[index]
        point_ax.axvline(actual, color=HIGHLIGHT, linestyle=(0, (4, 3)), linewidth=1.5)
        for lane, (prediction, (_, color)) in enumerate(zip(linear_forecasts[index], REGRESSIONS.values())):
            point_ax.scatter(prediction, lane, marker="s", color=color, s=32, zorder=3)
            point_ax.annotate(f"{prediction:,.0f}", (prediction, lane), xytext=(7, 0), textcoords="offset points",
                              va="center", fontsize=9, color=color)
        point_ax.set_yticks(range(len(REGRESSIONS)), [label for label, _ in REGRESSIONS.values()])
        point_ax.set_ylim(len(REGRESSIONS) - 0.5, -0.5)
        point_ax.grid(color=GRID, linewidth=0.8)
        style_axis(point_ax)

    curves[0].set_ylabel("Cumulative scenario weight", fontsize=10, color=MUTED)
    fig.supxlabel("Excess customers out", y=0.106, fontsize=10, color=MUTED)
    lines, _ = curves[0].get_legend_handles_labels()
    fig.legend(handles=[
        *lines,
        Line2D([], [], color=REGRESSIONS["ridge"][1], marker="s", linestyle="none", label="Linear point forecast"),
        Line2D([], [], color=HIGHLIGHT, linestyle=(0, (4, 3)), label="Observed peak"),
    ], loc="lower center", bbox_to_anchor=(0.53, 0.023), ncol=5, frameon=False, fontsize=9, labelcolor=MUTED)
    return fig


def test_predictions(filename):
    """Return the holdout keyed by storm and county, checking uniqueness."""
    with (RESULTS / filename).open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == "test"]
    keyed = {(row["storm_id"], row["fips_code"]): row for row in rows}
    if len(keyed) != len(rows) or not rows:
        raise ValueError(f"Expected a nonempty, unique holdout in {filename}")
    return keyed


def main():
    """Verify the samples match and save three standalone PNG figures."""
    neighbor = test_predictions("neighbor_predictions.csv")
    regression = test_predictions("regression_predictions.csv")
    if neighbor.keys() != regression.keys() or any(
            row["actual_excess_customers_out"] != regression[key]["actual_excess_customers_out"]
            for key, row in neighbor.items()):
        raise ValueError("Neighbor and regularized models use different test outcomes")
    rows = sorted(
        ({**row, **regression[key]} for key, row in neighbor.items()),
        key=lambda row: (int(row["actual_excess_customers_out"]), row["storm_id"], row["fips_code"]),
    )
    with (RESULTS / "storm_screen.csv").open(newline="", encoding="utf-8") as stream:
        names = {row["storm_id"]: row["storm_name"].title() or row["storm_id"] for row in csv.DictReader(stream)}
    metrics = {name: json.loads((RESULTS / f"{name}_metrics.json").read_text()) for name in ("neighbor", "regression")}

    PLOTS.mkdir(exist_ok=True)
    figures = {
        "01_model_comparison.png": comparison(metrics["neighbor"], metrics["regression"]),
        "02_observed_vs_predicted.png": forecast_check(rows, rows[-1], names),
        "03_weighted_outage_scenarios.png": scenario_distributions((rows[len(rows) // 2], rows[-1]), names),
    }
    for filename, fig in figures.items():
        fig.savefig(PLOTS / filename, dpi=180)
        plt.close(fig)
        print(PLOTS / filename)


if __name__ == "__main__":
    main()
