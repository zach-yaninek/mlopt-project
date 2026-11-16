"""Plot Pearson correlations on the feature matrix used for the final refit.

From the project root, run:
  uv run --python 3.13 --with-requirements storm_join/requirements.txt \
    --with matplotlib==3.10.7 python -m storm_join.plot_feature_correlations
"""

from .plot_results import INK, MUTED, PLOTS, RESULTS, heading, np, plt
from .regression import FEATURE_NAMES, SPLIT_YEARS, load_splits, modeling_arrays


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
}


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
    """Render the correlations for the fit sample that produced the holdout forecasts."""
    splits, _, _ = load_splits(RESULTS / "county_storm.csv")
    fit_rows = splits["train"] + splits["validation"]
    features, _, weights = modeling_arrays(fit_rows)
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
    labels = [LABELS[name] for name in FEATURE_NAMES]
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
    if np.isnan(correlations).any():
        fig.text(0.055, 0.039, "Gray cells indicate zero variance in at least one feature. Their correlations are undefined.",
                 fontsize=10, color=MUTED)

    PLOTS.mkdir(exist_ok=True)
    output = PLOTS / "04_feature_correlations.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
