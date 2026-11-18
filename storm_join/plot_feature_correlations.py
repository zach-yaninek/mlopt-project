"""Plot Pearson correlations on the feature matrix used for the final refit.

The matrix is the regularized regressions' design as regression_metrics.json
records it: with the adopted C3 design, the 11 base features plus the
parametric wind term pw_sq and the routine outage quantile x_ha_q90, read from
candidate_features.csv and filled as the final refit filled them.

From the project root, run:
  uv run --python 3.13 --with-requirements storm_join/requirements.txt \
    --with matplotlib==3.10.7 python -m storm_join.plot_feature_correlations
"""

import json

from .plot_results import INK, MUTED, PLOTS, RESULTS, heading, np, plt
from .regression import (
    ADOPTED_CANDIDATE, CANDIDATE_FEATURES, CANDIDATES, EXTRA_TRANSFORMS, FEATURE_NAMES, SPLIT_YEARS, Design,
    load_splits, modeling_arrays,
)


LABELS = {
    "log_customers_served": "Log customers served",
    "log_land_area_km2": "Log land area",
    "max_34kt_overlap_share": "Max 34 kt overlap",
    "max_50kt_overlap_share": "Max 50 kt overlap",
    "first_34kt_overlap_hours": "Hours to 34 kt overlap",
    "max_overlapping_forecast_wind_kt": "Max forecast wind",
    "available_34kt_forecast_steps": "Available 34 kt steps",
    "log_fcst_closest_approach_km": "Log closest approach (km)",
    "fcst_closest_approach_hours": "Hours to closest approach",
    "fcst_vmax_at_closest_approach_kt": "Wind at closest approach",
    "fcst_forward_speed_kmh": "Forward speed",
    # The adopted design's candidate columns (regression.EXTRA_TRANSFORMS).
    "pw": "Parametric peak wind",
    "pw_sq": "Parametric wind excess²",
    "ha_q90": "Log routine outage q90",
}


def saved_design(metrics_path):
    """The feature names a saved metrics file records and the candidate extras among them, checked against the
    11 base features."""
    names = json.loads(metrics_path.read_text())["feature_names"]
    extras = tuple(names[len(FEATURE_NAMES):])
    if tuple(names[:len(FEATURE_NAMES)]) != FEATURE_NAMES or any(name not in EXTRA_TRANSFORMS for name in extras):
        raise ValueError(f"{metrics_path} records unexpected features {names}")
    return names, extras


def design_note(extras, models):
    """A footnote naming the candidate columns of the adopted design, or nothing for the 11 base features."""
    if not extras:
        return None
    adopted = ADOPTED_CANDIDATE if extras in (CANDIDATES[ADOPTED_CANDIDATE].linear,
                                              CANDIDATES[ADOPTED_CANDIDATE].neighbor) else None
    columns = [LABELS[name][0].lower() + LABELS[name][1:] for name in extras]
    listed = columns[0] if len(columns) == 1 else ", ".join(columns[:-1]) + " and " + columns[-1]
    return f"{models} inputs{f' in the adopted {adopted} design' if adopted else ''}: the 11 base features, {listed}."


def weighted_correlations(features, weights):
    """Use the regression weights and mark constant features as undefined."""
    varying = np.ptp(features, axis=0) > 0
    centered = features[:, varying] - weights @ features[:, varying]
    covariance = (centered.T * weights) @ centered
    scale = np.sqrt(np.diag(covariance))
    correlations = np.full((features.shape[1], features.shape[1]), np.nan)
    correlations[np.ix_(varying, varying)] = np.clip(covariance / np.outer(scale, scale), -1, 1)
    return correlations


def main():
    """Render the correlations for the fit sample that produced the holdout forecasts, on the saved design."""
    names, extras = saved_design(RESULTS / "regression_metrics.json")
    splits, _, _ = load_splits(RESULTS / "county_storm.csv", CANDIDATE_FEATURES if extras else None)
    fit_rows = splits["train"] + splits["validation"]
    features, _, weights = modeling_arrays(fit_rows, Design.fit(fit_rows, extras))
    correlations = weighted_correlations(features, weights)

    fig = plt.figure(figsize=(11.4, 8.8))
    start, end = SPLIT_YEARS["train"].start, SPLIT_YEARS["validation"].stop - 1
    storms = len({row["storm_id"] for row in fit_rows})
    heading(fig, "Feature correlation matrix",
            f"{start}–{end} fit sample   ·   {len(fit_rows)} county–storm rows   ·   {storms} storms weighted equally")
    ax = fig.add_axes((0.245, 0.235, 0.455, 0.59))
    color_ax = fig.add_axes((0.731, 0.235, 0.018, 0.59))
    palette = plt.colormaps["RdBu_r"].with_extremes(bad="#e7ebf1")
    heatmap = ax.imshow(np.ma.masked_invalid(correlations), cmap=palette, vmin=-1, vmax=1)
    labels = [LABELS[name] for name in names]
    positions = np.arange(len(labels))
    ax.set_xticks(positions, labels, rotation=39, ha="right", rotation_mode="anchor")
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="both", which="both", length=0, pad=8, colors=MUTED, labelsize=10)
    ax.set_xticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.spines[:].set_visible(False)
    for (row, col), value in np.ndenumerate(correlations):
        if np.isnan(value):
            ax.text(col, row, "—", ha="center", va="center", fontsize=9, color=MUTED)
        else:
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(value) >= 0.6 else INK)

    scale = fig.colorbar(heatmap, cax=color_ax, ticks=(-1, -0.5, 0, 0.5, 1))
    scale.set_label("Weighted Pearson r", color=MUTED, labelpad=10)
    scale.ax.tick_params(length=0, pad=5, labelcolor=MUTED, labelsize=9)
    scale.outline.set_visible(False)
    notes = [note for note in (design_note(extras, "Ridge, Lasso and Elastic Net"),
                               "Gray cells indicate zero variance in at least one feature. Their correlations are "
                               "undefined." if np.isnan(correlations).any() else None) if note]
    for position, note in enumerate(reversed(notes)):
        fig.text(0.055, 0.039 + 0.026 * position, note, fontsize=10, color=MUTED)

    PLOTS.mkdir(exist_ok=True)
    output = PLOTS / "04_feature_correlations.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
