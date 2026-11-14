"""Map outage forecasts, observed peaks, and crew allocations for one storm."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as PolygonPath
from matplotlib.ticker import FuncFormatter, MaxNLocator
from shapely import STRtree, box, union_all
from shapely.geometry.polygon import orient

from .build import read_counties
from .plot_results import GRID, INK, MUTED, NEIGHBORS, PLOTS, RESULTS, count_label, heading, plt


CONTEXT = "#e1e8ed"
UNSCORED = "#a4afb9"
WATER = "#f0f6fa"
STATE_EDGE = "#8799a7"
PREDICTIVE_LABELS = {name: label for name, (label, _) in NEIGHBORS.items()} | {"ridge": "Ridge"}
FORECAST_FIELDS = {name: f"{name}_forecast_customers_out" for name in PREDICTIVE_LABELS}
CREW_FIELDS = {name: f"{name}_crews" for name in PREDICTIVE_LABELS}
DEFAULT_STORM = "AL142024"


def polygon_paths(geometry):
    """Represent a county or state polygon and its holes as Matplotlib paths."""
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        polygon = orient(geometry, sign=1)
        vertices, codes = [], []
        for ring in (polygon.exterior, *polygon.interiors):
            coordinates = np.asarray(ring.coords)
            ring_codes = np.full(len(coordinates), PolygonPath.LINETO, dtype=PolygonPath.code_type)
            ring_codes[0], ring_codes[-1] = PolygonPath.MOVETO, PolygonPath.CLOSEPOLY
            vertices.append(coordinates)
            codes.append(ring_codes)
        yield PolygonPath(np.concatenate(vertices), np.concatenate(codes))
    elif geometry.geom_type in {"MultiPolygon", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from polygon_paths(part)


def map_extent(counties):
    """Pad all roster counties and keep the extent aligned with the panel shape."""
    bounds = np.asarray([county.geometry.bounds for county in counties])
    xmin, ymin = bounds[:, :2].min(axis=0)
    xmax, ymax = bounds[:, 2:].max(axis=0)
    center_x, center_y = (xmin + xmax) / 2, (ymin + ymax) / 2
    width, height = (xmax - xmin) * 1.26, (ymax - ymin) * 1.26
    width = max(width, 1.3 * height)
    height = max(height, width / 1.3)
    return center_x - width / 2, center_y - height / 2, center_x + width / 2, center_y + height / 2


def context_paths(counties, extent):
    """Draw nearby counties and dissolve their outlines by state for context."""
    geometries = [county.geometry for county in counties]
    selected = STRtree(geometries).query(box(*extent), predicate="intersects")
    states = defaultdict(list)
    visible = []
    for index in selected:
        county = counties[index]
        visible.extend(polygon_paths(county.geometry))
        states[county.fips[:2]].append(county.geometry)
    borders = [path for group in states.values() for path in polygon_paths(union_all(group))]
    return visible, borders


def patch_collection(ax, paths, **style):
    """Add fresh Matplotlib artists from geometry paths shared across panels."""
    ax.add_collection(PatchCollection([PathPatch(path) for path in paths], **style))


def crew_label(value):
    """Show fractional crew-equivalents without trailing zeros on whole counts."""
    return f"{value:,.1f}".removesuffix(".0")


def map_panel(ax, roster, paths, values, color, extent, backdrop, title, value_label):
    """Draw one county choropleth and annotate its highest-value county."""
    xmin, ymin, xmax, ymax = extent
    ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xticks=[], yticks=[])
    ax.set_facecolor(WATER)
    ax.spines[:].set_color(GRID)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=8)
    patch_collection(ax, backdrop[0], facecolor=CONTEXT, edgecolor="white", linewidth=0.27, zorder=1)
    for geometry_paths, value in zip(paths, values, strict=True):
        patch_collection(ax, geometry_paths, facecolor=color.to_rgba(value),
                         edgecolor="white", linewidth=0.48, zorder=2)
    patch_collection(ax, backdrop[1], facecolor="none", edgecolor=STATE_EDGE, linewidth=0.68, zorder=3)

    if np.all(np.isnan(values)):
        return
    maximum = int(np.nanargmax(values))
    county = roster[maximum]
    point = county.geometry.representative_point()
    align_right = point.x > (xmin + xmax) / 2
    ax.annotate(
        f"{county.name} · {value_label(values[maximum])}", xy=(point.x, point.y),
        xytext=(-11 if align_right else 11, 16 if point.y < (ymin + ymax) / 2 else -18),
        textcoords="offset points", ha="right" if align_right else "left", va="center",
        fontsize=8, color=INK, zorder=4,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.7},
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#ffffff", "edgecolor": GRID, "alpha": 0.94},
    )


def plot_allocation_example(rows):
    """Return ten maps for rows keyed by FIPS from one allocation decision.

    Rows supply neighbor means, Ridge point forecasts, scored outcomes, and
    the corresponding crew allocations. Each row of maps uses one common scale.
    """
    rows = sorted(rows, key=lambda row: row["fips_code"])
    if len({row["storm_id"] for row in rows}) != 1 or len({row["fips_code"] for row in rows}) != len(rows):
        raise ValueError("Expected one storm's nonempty roster with unique county FIPS")
    county_index = {county.fips: county for county in read_counties()}
    roster = [county_index[row["fips_code"]] for row in rows]
    forecast = {name: np.array([float(row[field]) for row in rows]) for name, field in FORECAST_FIELDS.items()}
    crew = {name: np.array([float(row[field]) for row in rows]) for name, field in CREW_FIELDS.items()}
    scored = np.array([str(row["scored"]).lower() in {"true", "1"} for row in rows])
    observed = np.array([
        float(row["observed_excess_customers_out"]) if included else np.nan
        for row, included in zip(rows, scored, strict=True)
    ])
    oracle_crews = np.array([float(row["oracle_crews"]) for row in rows])
    plotted = np.concatenate([*forecast.values(), *crew.values(), observed[scored], oracle_crews])
    if not np.all(np.isfinite(plotted)) or np.any(plotted < 0):
        raise ValueError("Forecasts, scored outcomes, and allocations must be finite and nonnegative")
    if np.any(oracle_crews[~scored] != 0):
        raise ValueError("Perfect foresight can allocate crews only to scored counties")
    forecast["oracle"] = observed
    crew["oracle"] = np.where(scored, oracle_crews, np.nan)

    extent = map_extent(roster)
    backdrop = context_paths(list(county_index.values()), extent)
    paths = [list(polygon_paths(county.geometry)) for county in roster]
    forecast_scale = ScalarMappable(Normalize(0, max(1, np.nanmax(list(forecast.values())))),
                                    plt.colormaps["PuBu"].with_extremes(bad=UNSCORED))
    crew_scale = ScalarMappable(Normalize(0, max(1, np.nanmax(list(crew.values())))),
                                plt.colormaps["YlGnBu"].with_extremes(bad=UNSCORED))

    fig = plt.figure(figsize=(20.4, 8.8))
    grid = fig.add_gridspec(2, 6, width_ratios=(1, 1, 1, 1, 1, 0.035),
                           left=0.055, right=0.91, bottom=0.155, top=0.795, wspace=0.15, hspace=0.22)
    metadata = [f"{len(rows)} counties in the decision roster", f"{scored.sum()} with scored outcomes"]
    if budget := rows[0].get("fleet_budget"):
        metadata.append(f"{crew_label(float(budget))} crew-equivalents available")
    if issue := rows[0].get("decision_issued_utc"):
        timestamp = datetime.fromisoformat(issue)
        metadata.append(timestamp.strftime("%b %d, %Y · %H:%M UTC"))
    name = rows[0].get("storm_name", "").title() or rows[0]["storm_id"]
    heading(fig, f"{name} crew allocation", "   ·   ".join(metadata))

    labels = PREDICTIVE_LABELS | {"oracle": "Perfect foresight"}
    peak_titles = {"ridge": "point forecast", "oracle": "observed peak"}
    for col, (model, label) in enumerate(labels.items()):
        peak_title = peak_titles.get(model, "mean forecast")
        map_panel(fig.add_subplot(grid[0, col]), roster, paths, forecast[model], forecast_scale, extent,
                  backdrop, f"{label} · {peak_title}", lambda value: f"{value:,.0f}")
        map_panel(fig.add_subplot(grid[1, col]), roster, paths, crew[model], crew_scale, extent,
                  backdrop, f"{label} · {crew_label(np.nansum(crew[model]))} crews", crew_label)

    for scale, position, units, formatter in (
        (forecast_scale, grid[0, 5], "Customers out", FuncFormatter(count_label)),
        (crew_scale, grid[1, 5], "Crew-equivalents", None),
    ):
        bar = fig.colorbar(scale, cax=fig.add_subplot(position), format=formatter,
                           ticks=MaxNLocator(nbins=5, integer=formatter is None))
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=9, colors=MUTED)
        bar.set_label(units, color=MUTED, labelpad=8)

    fig.legend(handles=[
        Patch(facecolor=CONTEXT, edgecolor="white", label="Outside the decision roster"),
        Patch(facecolor=UNSCORED, edgecolor="white", label="Unscored roster county · zero crews in perfect foresight"),
    ], loc="lower left", bbox_to_anchor=(0.056, 0.068), ncol=2, frameon=False, fontsize=9, labelcolor=MUTED)
    fig.text(0.061, 0.048,
             "Neighbor means summarize decision-tuned scenarios. Those allocations minimize scenario-weighted loss. "
             "Ridge allocates against one point forecast per county.\n"
             "2021 Census county boundaries · common color scale within each row",
             fontsize=9, color=MUTED, va="top", linespacing=1.45)
    return fig


def main():
    """Save the map for one storm from the county-level allocation output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "expected_allocation_counties.csv")
    parser.add_argument("--storm", default=DEFAULT_STORM, help="NHC storm ID (default: Milton)")
    parser.add_argument("--output", type=Path, default=PLOTS / "07_allocation_example.png")
    args = parser.parse_args()
    with args.input.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["storm_id"] == args.storm]
    if not rows:
        parser.error(f"No allocation rows for storm {args.storm}")
    figure = plot_allocation_example(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
