"""Forecast-track county features and best-track exposure times.

Forecast features use only the frozen decision advisory. Best-track exposure
is retrospective: it sets the end of each outcome window and is never a model
input.
"""

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import shapely
from pyproj import Geod, Transformer
from shapely.geometry import Point

from .forecasts import WindRadii, wind_polygon


_PROJECT = Transformer.from_crs(4326, 5070, always_xy=True)
_GEOD = Geod(ellps="WGS84")
ISSUE_TAU_HOURS = 3
EXPOSURE_CENTER_METERS = 100_000
NAUTICAL_MILE_METERS = 1852
TIE_METERS = 1.0
MIN_WINDOW = timedelta(hours=96)
POST_EXPOSURE = timedelta(hours=72)
MAX_WINDOW = timedelta(hours=240)


@dataclass(frozen=True, slots=True)
class BestTrackFix:
    """One HURDAT2 position with its 34-knot quadrant radii, or None if missing."""

    time: datetime
    longitude: float
    latitude: float
    radii_34_nm: tuple[int, int, int, int] | None
    max_wind_kt: float = 0.0


@dataclass(frozen=True, slots=True)
class Exposure:
    """One hour at which a storm exposes a county, how, and the storm's maximum wind then."""

    time: datetime
    footprint: bool
    max_wind_kt: float


def _signed(value):
    """Decode a HURDAT2 coordinate such as 25.6N or 80.2W."""
    value = value.strip()
    return float(value[:-1]) * (-1 if value[-1] in "SW" else 1)


def forecast_track_features(forecast, counties):
    """Return each county's closest approach to the frozen advisory's forecast track.

    Official positions from TAU=3 (public issue) through the last published
    hour are interpolated hourly in CONUS Albers coordinates. The closest
    approach is the earliest hour attaining the minimum distance from the
    forecast center to the county polygon, which is zero once the center is
    inside the county. Intensity is interpolated in time, and forward speed is
    the geodesic speed of the official segment containing that hour.
    """
    track = sorted(forecast.track, key=lambda point: point.tau_hours)
    if not track or track[0].tau_hours != ISSUE_TAU_HOURS:
        raise ValueError(f"{forecast.storm_id} advisory at {forecast.cycle_utc} lacks the TAU=3 issue position")
    hours = np.array([point.tau_hours - ISSUE_TAU_HOURS for point in track], dtype=float)
    longitudes = [point.longitude for point in track]
    latitudes = [point.latitude for point in track]
    x, y = (np.asarray(values) for values in _PROJECT.transform(longitudes, latitudes))
    winds = np.array([point.max_wind_kt for point in track], dtype=float)
    grid = np.arange(0, hours[-1] + 0.5, 1.0)
    points = shapely.points(np.interp(grid, hours, x), np.interp(grid, hours, y))
    grid_winds = np.interp(grid, hours, winds)
    if len(track) > 1:
        _, _, meters = _GEOD.inv(longitudes[:-1], latitudes[:-1], longitudes[1:], latitudes[1:])
        speeds = np.asarray(meters) / 1000 / np.diff(hours)
    else:
        speeds = np.zeros(1)

    features = {}
    for county in counties:
        distance = shapely.distance(points, county.geometry)
        nearest = int(np.flatnonzero(distance <= distance.min() + TIE_METERS)[0])
        segment = int(np.clip(np.searchsorted(hours, grid[nearest], side="right") - 1, 0, len(speeds) - 1))
        features[county.fips] = {
            "fcst_closest_approach_km": round(float(distance[nearest]) / 1000, 3),
            "fcst_closest_approach_hours": float(grid[nearest]),
            "fcst_vmax_at_closest_approach_kt": round(float(grid_winds[nearest]), 2),
            "fcst_forward_speed_kmh": round(float(speeds[segment]), 3),
        }
    return features


def read_best_tracks(path, storm_ids=None, seasons=None):
    """Read every HURDAT2 fix for the requested storms, sorted by time.

    ``storm_ids`` selects storms by ATCF identifier. Without it, every Atlantic
    storm whose identifier year is in ``seasons`` is read.
    """
    def wanted(storm_id):
        if storm_ids is not None:
            return storm_id in storm_ids
        return seasons is None or int(storm_id[-4:]) in seasons

    tracks, storm_id = {}, None
    with open(path, newline="") as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            if not row:
                continue
            if row[0].startswith("AL"):
                storm_id = row[0].strip()
                continue
            if not wanted(storm_id):
                continue
            radii = tuple(int(value) for value in row[8:12])
            tracks.setdefault(storm_id, []).append(BestTrackFix(
                time=datetime.strptime(row[0].strip() + row[1].strip(), "%Y%m%d%H%M").replace(tzinfo=UTC),
                longitude=_signed(row[5]),
                latitude=_signed(row[4]),
                radii_34_nm=None if any(radius < 0 for radius in radii) else radii,
                max_wind_kt=float(row[6]),
            ))
    for fixes in tracks.values():
        fixes.sort(key=lambda fix: fix.time)
    return tracks


def exposure_records(fixes, counties, county_index, candidates):
    """Return the hourly best-track exposures of each candidate county, in time order.

    Hours run over the whole track on the UTC hour grid. A county is exposed
    when the interpolated 34-knot footprint covers part of it (``footprint``)
    or the center passes within 100 km. Each record keeps the storm's
    interpolated maximum wind. Hours too far from every candidate are skipped.
    """
    candidates = {int(index) for index in candidates}
    if not fixes or not candidates:
        return {}
    seconds = np.array([fix.time.timestamp() for fix in fixes])
    records = defaultdict(list)
    for stamp in range(math.ceil(seconds[0] / 3600) * 3600, math.floor(seconds[-1] / 3600) * 3600 + 1, 3600):
        moment = datetime.fromtimestamp(stamp, UTC)
        left = int(min(np.searchsorted(seconds, stamp, side="right") - 1, len(fixes) - 1))
        right = min(left + 1, len(fixes) - 1)
        span = seconds[right] - seconds[left]
        weight = (stamp - seconds[left]) / span if span > 0 else 0.0
        before, after = fixes[left], fixes[right]
        longitude = before.longitude + weight * (after.longitude - before.longitude)
        latitude = before.latitude + weight * (after.latitude - before.latitude)
        wind = before.max_wind_kt + weight * (after.max_wind_kt - before.max_wind_kt)
        radii = None
        if before.radii_34_nm is not None and after.radii_34_nm is not None:
            radii = tuple(a + weight * (b - a) for a, b in zip(before.radii_34_nm, after.radii_34_nm))
        reach = max(EXPOSURE_CENTER_METERS, max(radii or (0,)) * NAUTICAL_MILE_METERS)
        center = Point(*_PROJECT.transform(longitude, latitude))
        if not candidates.intersection(int(index) for index in county_index.query(
                center, predicate="dwithin", distance=1.1 * reach + 10_000)):
            continue
        near = {int(index) for index in county_index.query(
            center, predicate="dwithin", distance=EXPOSURE_CENTER_METERS)} & candidates
        covered = set()
        if radii is not None and any(radius > 0 for radius in radii):
            polygon = wind_polygon(WindRadii(moment, 0, 34, longitude, latitude, radii, 0))
            for index in county_index.query(polygon, predicate="intersects"):
                index = int(index)
                if index in candidates and counties[index].geometry.intersection(polygon).area > 0:
                    covered.add(index)
        for index in sorted(near | covered):
            records[index].append(Exposure(moment, index in covered, wind))
    return dict(records)


def exposure_times(fixes, counties, county_index, candidates):
    """Return the sorted hourly best-track times at which each candidate county is exposed."""
    return {index: [record.time for record in records]
            for index, records in exposure_records(fixes, counties, county_index, candidates).items()}


def last_exposures(fixes, issue, roster, counties, county_index):
    """Return the last hourly best-track time each roster county is exposed, from issue to the window cap."""
    cap = issue + MAX_WINDOW
    last = {}
    for index, times in exposure_times(fixes, counties, county_index, roster).items():
        inside = [moment for moment in times if issue <= moment <= cap]
        if inside:
            last[index] = inside[-1]
    return last


def outcome_window_end(issue, last_exposure):
    """End the window 72 hours after the last exposure, within 96 and 240 hours of issue."""
    minimum, cap = issue + MIN_WINDOW, issue + MAX_WINDOW
    if last_exposure is None:
        return minimum, "minimum_96h"
    end = last_exposure + POST_EXPOSURE
    if end <= minimum:
        return minimum, "minimum_96h"
    if end >= cap:
        return cap, "capped_240h"
    return end, "exposure_plus_72h"
