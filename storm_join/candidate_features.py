"""Decision-time county features for the pre-registered forecast candidates C1 (PW) and C2 (HX).

Run from the project root with `python -m storm_join.candidate_features`. It
reads only the key, decision-time and county columns of
results/county_storm.csv (storm_id, fips_code, decision_cycle_utc,
decision_issued_utc, decision_technique and customers_served), never an
outcome column, and writes results/candidate_features.csv with one row per
county-storm row: storm_id, fips_code, pw_peak_kt (rounded to 0.01 kt),
ha_q90_frac (to 8 decimals), ha_valid_days and ha_filled. The other inputs
are the decision advisory in the A-deck, the 2021 county boundaries, the
EAGLE-I county-day and coverage extracts, and the storm's own HURDAT2 fixes
before the decision, so the step follows the build (and the extractor).

Next to the table it writes a sidecar, results/candidate_features.json (same
stem, .json), with the SHA-256 of the county_storm.csv it read and of the
table it wrote, and the row count. The model commands refuse a features file
whose sidecar names another table or another file
(regression.check_candidate_features), so rerun this step after every build.

pw_peak_kt (C1) is the largest sustained wind, in knots, that a parametric
profile gives the county over the decision advisory's track. Official
positions and intensity from TAU 3 to TAU 120 are interpolated hourly in
CONUS Albers, on the grid of tracks.forecast_track_features. Each hour's
profile is anchored on the radii of the quadrant facing the county centroid:
the maximum wind out to Rm = min(40 km, 0.6 x the smallest positive radius),
then 64, 50 and 34 kt at their radii, linear in between, and decaying as the
square root of distance beyond the last anchor. The distance is from the
hourly centre to the county polygon, so it is zero inside. Radii are read at
TAU 3 and at forecast TAUs up to 72 hours for 34 and 50 kt and 36 hours for
64 kt, the shortest horizons NHC published in 2015-2025, and are zero
wherever the hourly intensity is below the threshold. A non-finite value
stops the run.

ha_q90_frac (C2) is the 0.9 quantile of the county's daily largest reported
customers out, as a fraction of its customers served. The days run from
max(D - 365 days, 2014-11-01, the county's first record date before D)
through D - 4 days, where D is the UTC date of the decision. A day without
records counts as zero. Three kinds of day are dropped: days whose records
carry no valid count; nationwide collection-gap days, whose record total is
under half the median of the positive totals of the 28 days before; and the
days from the storm's first own exposure of the county (tracks'
exposure_records rule on its fixes before issue) through the decision.
Other storms' days are kept. ha_valid_days counts the days used. When none
remains, or customers served is not positive, ha_q90_frac is empty and
ha_filled is 1, and the models fill the value when they are fitted.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import shapely
from pyproj import Transformer
from shapely import STRtree

from . import build, outages, tracks
from .forecasts import read_forecasts
from .regression import features_sidecar, sha256


RESULTS = build.OUTPUTS
OUTPUT = RESULTS / "candidate_features.csv"
ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ("storm_id", "fips_code", "pw_peak_kt", "ha_q90_frac", "ha_valid_days", "ha_filled")
# The only columns of county_storm.csv read here: keys, the decision advisory and the county's customers served.
ROSTER_COLUMNS = ("storm_id", "fips_code", "decision_cycle_utc", "decision_issued_utc", "decision_technique",
                  "customers_served")

# C1: parametric peak wind.
ISSUE_TAU = tracks.ISSUE_TAU_HOURS
FIRST_FORECAST_TAU = 12
THRESHOLDS = (34, 50, 64)
# The shortest wind-radii horizons NHC published in 2015-2025; longer published radii are never read.
RADII_HORIZONS = {34: 72, 50: 72, 64: 36}
KM_PER_NM = tracks.NAUTICAL_MILE_METERS / 1000
MAX_WIND_RADIUS_KM = 40.0
MAX_WIND_RADIUS_SHARE = 0.6
DECAY = 0.5
PW_DECIMALS = 2
_TO_LONLAT = Transformer.from_crs(5070, 4326, always_xy=True)

# C2: routine outage propensity.
FIRST_YEAR = 2014
DATA_START = date(2014, 11, 1)
LOOKBACK_DAYS = 365
GUARD_DAYS = 3
GAP_REFERENCE_DAYS = 28
GAP_RATIO = 0.5
QUANTILE = 0.9
FRACTION_DECIMALS = 8
_EPOCH = date(1970, 1, 1)


class HourlyTrack(NamedTuple):
    """Official centres and intensity on the hourly grid, h = TAU - 3 = 0, 1, ..., h_last."""

    hours: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vmax: np.ndarray
    longitude: np.ndarray
    latitude: np.ndarray


def parse_utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def hourly_track(forecast):
    """Interpolate the advisory's positions and intensity hourly from the public issue.

    Points are sorted by TAU. Longitude and latitude are projected to CONUS
    Albers (EPSG:5070) as in tracks.forecast_track_features, interpolated
    linearly in hours after issue together with the intensity, and the hourly
    centres are projected back to longitude and latitude.
    """
    track = sorted(forecast.track, key=lambda point: point.tau_hours)
    if not track or track[0].tau_hours != ISSUE_TAU:
        raise ValueError(f"{forecast.storm_id} advisory at {forecast.cycle_utc} lacks the TAU=3 issue position")
    hours = np.array([point.tau_hours - ISSUE_TAU for point in track], dtype=float)
    x, y = (np.asarray(values) for values in tracks._PROJECT.transform(
        [point.longitude for point in track], [point.latitude for point in track]))
    winds = np.array([point.max_wind_kt for point in track], dtype=float)
    grid = np.arange(0, hours[-1] + 0.5, 1.0)
    grid_x, grid_y, grid_winds = (np.interp(grid, hours, values) for values in (x, y, winds))
    longitude, latitude = (np.asarray(values) for values in _TO_LONLAT.transform(grid_x, grid_y))
    return HourlyTrack(grid, grid_x, grid_y, grid_winds, longitude, latitude)


def radii_series(forecast, grid, winds, horizons=RADII_HORIZONS):
    """Quadrant radii (km) of the 34-, 50- and 64-kt winds at each grid hour, from the advisory's radii.

    The knots of a threshold are TAU 3 and every track TAU from 12 to its
    horizon. A knot is zero where the advisory has no nonzero radii for the
    threshold at that TAU. Radii are linear in hours between knots, held after
    the last one, and zero wherever the hourly intensity ``winds`` is below
    the threshold. Returns {threshold: array (hours, 4)} with quadrants NE,
    SE, SW and NW.
    """
    published = {(radii.tau_hours, radii.threshold_kt): radii.radii_nm
                 for radii in (*forecast.initial_radii, *forecast.snapshots)}
    track_taus = sorted(point.tau_hours for point in forecast.track)
    series = {}
    for threshold in THRESHOLDS:
        taus = [tau for tau in track_taus
                if tau == ISSUE_TAU or FIRST_FORECAST_TAU <= tau <= horizons[threshold]]
        knots = np.array([published.get((tau, threshold), (0, 0, 0, 0)) for tau in taus], dtype=float) * KM_PER_NM
        knot_hours = np.array(taus, dtype=float) - ISSUE_TAU
        quadrants = np.column_stack([np.interp(grid, knot_hours, knots[:, quadrant]) for quadrant in range(4)])
        quadrants[winds < threshold] = 0.0
        series[threshold] = quadrants
    return series


def parametric_wind(vmax, distance_km, radii, decay=DECAY):
    """Sustained wind (kt) at ``distance_km`` from the centre, on a profile anchored on (r64, r50, r34) in km.

    Rm is min(40 km, 0.6 x the smallest positive radius), or 40 km when none
    is positive. The anchors are (0, vmax) and (Rm, vmax), then (r64, 64),
    (r50, 50) and (r34, 34) in that order, each kept only if its radius
    exceeds the last anchor's and its speed is below it. The wind is linear
    between anchors and v_L * (r_L / d) ** decay beyond the last one.
    """
    r64, r50, r34 = radii
    positive = [radius for radius in (r64, r50, r34) if radius > 0]
    rm = min(MAX_WIND_RADIUS_KM, MAX_WIND_RADIUS_SHARE * min(positive)) if positive else MAX_WIND_RADIUS_KM
    anchors = [(0.0, vmax), (rm, vmax)]
    for radius, speed in ((r64, 64.0), (r50, 50.0), (r34, 34.0)):
        if radius > anchors[-1][0] and speed < anchors[-1][1]:
            anchors.append((radius, speed))
    last_radius, last_speed = anchors[-1]
    if distance_km <= last_radius:
        radii_km, speeds = zip(*anchors)
        return float(np.interp(distance_km, radii_km, speeds))
    return float(last_speed * (last_radius / distance_km) ** decay)


def facing_quadrant(center_lon, center_lat, target_lon, target_lat):
    """Quadrant of the WGS84 forward azimuth from the centre to the target: 0 NE, 1 SE, 2 SW, 3 NW."""
    azimuth, _, _ = tracks._GEOD.inv(center_lon, center_lat, target_lon, target_lat)
    return _quadrant(azimuth)


def _quadrant(azimuth):
    # An azimuth a hair below zero gives 360.0 modulo 360; it still belongs to the NW quadrant.
    return min(int((float(azimuth) % 360) // 90), 3)


def hourly_county_wind(forecast, counties, horizons=RADII_HORIZONS, decay=DECAY):
    """Hourly parametric wind (kt) at each county over the advisory's track.

    Returns (hourly track, {fips: wind at each grid hour}). The distance is
    from the hourly centre to the county polygon in km, zero inside it, and
    the profile takes the radii of the quadrant that faces the county centroid
    from the centre.
    """
    track = hourly_track(forecast)
    radii = radii_series(forecast, track.hours, track.vmax, horizons)
    centres = shapely.points(track.x, track.y)
    winds = {}
    for county in counties:
        distance = shapely.distance(centres, county.geometry) / 1000
        centroid = county.geometry.centroid
        target_lon, target_lat = _TO_LONLAT.transform(centroid.x, centroid.y)
        azimuths, _, _ = tracks._GEOD.inv(track.longitude, track.latitude, np.full(len(track.hours), target_lon),
                                          np.full(len(track.hours), target_lat))
        wind = np.empty(len(track.hours))
        for hour in range(len(track.hours)):
            quadrant = _quadrant(azimuths[hour])
            facing = (radii[64][hour, quadrant], radii[50][hour, quadrant], radii[34][hour, quadrant])
            wind[hour] = parametric_wind(track.vmax[hour], distance[hour], facing, decay)
        winds[county.fips] = wind
    return track, winds


def parametric_peak_wind(forecast, counties):
    """Return {fips: pw_peak_kt}: each county's largest hourly parametric wind over the advisory (C1)."""
    _, winds = hourly_county_wind(forecast, counties)
    peaks = {}
    for fips, wind in winds.items():
        peak = float(np.max(wind))
        if not math.isfinite(peak):
            raise ValueError(f"Non-finite parametric wind for {forecast.storm_id}, county {fips}")
        peaks[fips] = peak
    return peaks


def decision_advisory(forecasts, cycle_utc, technique, issued_utc=None):
    """Pick the advisory the build chose, by its cycle as county_storm.csv writes it and its technique."""
    matches = [forecast for forecast in forecasts
               if build.utc(forecast.cycle_utc) == cycle_utc and forecast.technique == technique]
    if len(matches) != 1:
        raise ValueError(f"Expected one {technique} advisory for cycle {cycle_utc}, found {len(matches)}")
    if issued_utc is not None and build.utc(matches[0].issued_utc) != issued_utc:
        raise ValueError(f"The {cycle_utc} advisory was issued at {build.utc(matches[0].issued_utc)}, "
                         f"not {issued_utc}")
    return matches[0]


def nationwide_gap_days(coverage):
    """UTC dates whose nationwide record total is under half the median of the positive totals of the 28 before.

    ``coverage`` maps quarter-hour slot numbers to nationwide record counts,
    as outages.read_coverage returns them. Dates run from the first to the
    last date with coverage, and a date without records in that span totals
    zero. A date with no positive total before it is never a gap.
    """
    totals = defaultdict(int)
    for slot, records in coverage.items():
        totals[_EPOCH + timedelta(days=slot // outages.SLOTS_PER_DAY)] += records
    gaps = set()
    if not totals:
        return gaps
    day, last = min(totals), max(totals)
    while day <= last:
        previous = [totals.get(day - timedelta(days=offset), 0) for offset in range(1, GAP_REFERENCE_DAYS + 1)]
        previous = [total for total in previous if total > 0]
        if previous and totals.get(day, 0) < GAP_RATIO * float(np.median(previous)):
            gaps.add(day)
        day += timedelta(days=1)
    return gaps


def own_exposure_starts(fixes, issue, counties, county_index, candidates):
    """First hour each candidate county is exposed to the storm before issue, from fixes strictly before it.

    Exposure is tracks.exposure_records' rule (34-kt footprint or centre
    within 100 km) on the hourly grid of the pre-issue best track, so no fix
    at or after the decision enters. Returns {county index: time}.
    """
    before = [fix for fix in fixes if fix.time < issue]
    records = tracks.exposure_records(before, counties, county_index, candidates)
    starts = {}
    for index, hits in records.items():
        times = [hit.time for hit in hits if hit.time < issue]
        if times:
            starts[index] = times[0]
    return starts


def touched_dates(low, high):
    """UTC dates touched by the half-open period [low, high)."""
    day, dates = low.date(), set()
    while datetime.combine(day, datetime.min.time(), UTC) < high:
        dates.add(day)
        day += timedelta(days=1)
    return dates


def window_days(issue, first_record, gaps, own_exposure_start=None):
    """UTC dates that may enter the quantile for a decision issued at ``issue``, before unknown counts drop.

    They run from max(D - 365 days, 2014-11-01, ``first_record``) through
    D - 4 days, where D is the UTC date of ``issue``, without the nationwide
    ``gaps`` and the dates touched by the storm's own exposure from
    ``own_exposure_start`` to issue. A county with no record before D
    (``first_record`` None) has none.
    """
    if first_record is None:
        return []
    decision_date = issue.date()
    start = max(decision_date - timedelta(days=LOOKBACK_DAYS), DATA_START, first_record)
    stop = decision_date - timedelta(days=GUARD_DAYS)
    own = touched_dates(own_exposure_start, issue) if own_exposure_start is not None else set()
    days, day = [], start
    while day < stop:
        if day not in gaps and day not in own:
            days.append(day)
        day += timedelta(days=1)
    return days


def outage_quantile(days, maxima, customers):
    """Return (0.9 quantile of the daily maxima over ``customers``, or None, and the number of days used).

    ``maxima`` maps dates to the county's largest reported customers out, None
    when no count was valid; a date without records counts as zero. Unknown
    days are dropped. Without a day left, or without positive customers, the
    quantile is None.
    """
    known = [maximum for maximum in (maxima.get(day, 0) for day in days) if maximum is not None]
    if not known or not customers > 0:
        return None, len(known)
    return float(np.quantile(np.asarray([maximum / customers for maximum in known]), QUANTILE)), len(known)


def _customers(value):
    """Customers served as a float, NaN when the table leaves it empty."""
    if value is None or str(value).strip() == "":
        return math.nan
    return float(value)


def daily_outage_q90(rows, eaglei_dir, best_tracks, counties=None):
    """Return {(storm_id, fips_code): ha_q90_frac, ha_valid_days, ha_filled and own_exposure_start} (C2).

    ``rows`` hold storm_id, fips_code, decision_issued_utc and
    customers_served. ``best_tracks`` maps storm IDs to HURDAT2 fixes, as
    tracks.read_best_tracks returns them; a storm without fixes has no own
    exposure to drop. ``counties`` defaults to build.read_counties(). The
    county-day maxima, whose dates with any record also give each county's
    first record, and the nationwide coverage are read with the outages
    readers for 2014 through the latest decision year.
    """
    rows = list(rows)
    if not rows:
        return {}
    counties = build.read_counties() if counties is None else counties
    index_of = {county.fips: index for index, county in enumerate(counties)}
    unknown = sorted({row["fips_code"] for row in rows} - index_of.keys())
    if unknown:
        raise ValueError(f"No county boundary for {unknown[:5]}")
    issues = [parse_utc(row["decision_issued_utc"]) for row in rows]
    years = range(FIRST_YEAR, max(issue.year for issue in issues) + 1)
    maxima = outages.read_county_day_maxima(eaglei_dir, {row["fips_code"] for row in rows}, years)
    gaps = nationwide_gap_days(outages.read_coverage(eaglei_dir, years))

    county_index = STRtree([county.geometry for county in counties])
    decisions = defaultdict(set)
    for row, issue in zip(rows, issues):
        decisions[row["storm_id"], issue].add(index_of[row["fips_code"]])
    own_starts = {}
    for (storm_id, issue), candidates in decisions.items():
        starts = own_exposure_starts(best_tracks.get(storm_id, ()), issue, counties, county_index, candidates)
        own_starts.update({(storm_id, issue, counties[index].fips): start for index, start in starts.items()})

    results = {}
    for row, issue in zip(rows, issues):
        key = (row["storm_id"], row["fips_code"])
        if key in results:
            raise ValueError(f"Duplicate row for storm {key[0]} and county {key[1]}")
        county_maxima = maxima.get(row["fips_code"], {})
        first_record = min((day for day in county_maxima if day < issue.date()), default=None)
        own_start = own_starts.get((row["storm_id"], issue, row["fips_code"]))
        days = window_days(issue, first_record, gaps, own_start)
        q90, valid = outage_quantile(days, county_maxima, _customers(row["customers_served"]))
        results[key] = {"ha_q90_frac": q90, "ha_valid_days": valid, "ha_filled": int(q90 is None),
                        "own_exposure_start": own_start}
    return results


def read_roster(path):
    """Keys, decision advisory and customers served of each county_storm.csv row; no other column is kept."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = [column for column in ROSTER_COLUMNS if column not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{path} lacks the columns {missing}")
        return [{column: row[column] for column in ROSTER_COLUMNS} for row in reader]


def storm_decisions(rows):
    """Group rows by storm, in table order, checking that each storm has one decision advisory."""
    storms = {}
    for row in rows:
        decision = (row["decision_cycle_utc"], row["decision_technique"], row["decision_issued_utc"])
        stored = storms.setdefault(row["storm_id"], (decision, []))
        if stored[0] != decision:
            raise ValueError(f"Storm {row['storm_id']} has two decision advisories: {stored[0]} and {decision}")
        stored[1].append(row["fips_code"])
    return storms


def peak_winds(rows, counties):
    """Return {(storm_id, fips_code): pw_peak_kt} from each storm's decision advisory in the build's A-decks."""
    by_fips = {county.fips: county for county in counties}
    decks = {path.name[1:9].upper(): path for path in build.adeck_paths()}
    peaks = {}
    for storm_id, ((cycle, technique, issued), fips_codes) in storm_decisions(rows).items():
        if storm_id not in decks:
            raise ValueError(f"No A-deck for {storm_id}")
        advisory = decision_advisory(read_forecasts(decks[storm_id]), cycle, technique, issued)
        storm_peaks = parametric_peak_wind(advisory, [by_fips[fips] for fips in fips_codes])
        peaks.update({(storm_id, fips): value for fips, value in storm_peaks.items()})
    return peaks


def feature_rows(rows, peaks, history):
    """Output rows in table order, with wind speeds to 0.01 kt and fractions to 8 decimals, as the build rounds."""
    table = []
    for row in rows:
        key = (row["storm_id"], row["fips_code"])
        q90 = history[key]["ha_q90_frac"]
        table.append({
            "storm_id": key[0],
            "fips_code": key[1],
            "pw_peak_kt": round(peaks[key], PW_DECIMALS),
            "ha_q90_frac": "" if q90 is None else round(q90, FRACTION_DECIMALS),
            "ha_valid_days": history[key]["ha_valid_days"],
            "ha_filled": history[key]["ha_filled"],
        })
    return table


def own_exposure_audit(rows, history):
    """Rows with own best-track exposure before issue, and those whose exposure starts before D - 3 days.

    Only the latter can lose days to the own-exposure rule; the others' days
    already fall inside the 3-day guard.
    """
    exposed, early = [], []
    for row in rows:
        key = (row["storm_id"], row["fips_code"])
        start = history[key]["own_exposure_start"]
        if start is None:
            continue
        exposed.append(key)
        if start.date() < parse_utc(row["decision_issued_utc"]).date() - timedelta(days=GUARD_DAYS):
            early.append(key)
    return exposed, early


def shown_path(path):
    """A path relative to the project root when it lies inside it, so a committed sidecar names no machine."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def sidecar_record(input_path, input_sha256, path, written, rows):
    """What the sidecar of a features file records: the table it was built from and the file written, by SHA-256."""
    return {
        "input": shown_path(input_path), "input_sha256": input_sha256,
        "features": shown_path(path), "features_sha256": sha256(written), "rows": rows,
        "written_by": "python -m storm_join.candidate_features",
        "check": "the model commands refuse the features file when the input table's SHA-256 or the file's own "
                 "differs from these (regression.check_candidate_features)",
    }


def write_features(path, table, input_path=None, input_sha256=None):
    """Write the feature table through a temporary file, so a failed run leaves no partial table.

    With ``input_path``, the county_storm.csv the table was built from, the sidecar (regression.features_sidecar:
    same stem, .json) is written too, recording ``input_sha256`` (by default that file's SHA-256 now), the written
    table's SHA-256 and its row count. The table is replaced first, so a failure in between leaves a sidecar that
    no longer matches it, which the model commands refuse.
    """
    path = Path(path)
    sidecar = features_sidecar(path)
    if input_path is not None and sidecar.resolve() in (path.resolve(), Path(input_path).resolve()):
        raise ValueError(f"The sidecar {sidecar} would overwrite the features file or the input table; give the "
                         "features file another suffix, such as .csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(table)
        if input_path is None:
            staged.replace(path)
            return
        record = sidecar_record(input_path, input_sha256 or sha256(input_path), path, staged, len(table))
        staged_sidecar = Path(work) / f"sidecar_{sidecar.name}"
        staged_sidecar.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
        staged_sidecar.replace(sidecar)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("The output would overwrite the input table")
    if features_sidecar(args.output).resolve() in (args.output.resolve(), args.input.resolve()):
        raise SystemExit(f"The sidecar {features_sidecar(args.output)} would overwrite the output or the input; give "
                         "--output another suffix, such as .csv")

    input_sha256 = sha256(args.input)  # of the table as read, recorded in the sidecar
    rows = read_roster(args.input)
    storm_ids = {row["storm_id"] for row in rows}
    counties = build.read_counties()
    peaks = peak_winds(rows, counties)
    print(f"Parametric peak wind for {len(peaks):,} rows of {len(storm_ids)} storms", flush=True)

    best_tracks = tracks.read_best_tracks(build.BEST_TRACKS, storm_ids=storm_ids)
    missing = sorted(storm_ids - best_tracks.keys())
    if missing:
        print(f"WARNING: no HURDAT2 track for {missing}; no own exposure is dropped for them", flush=True)
    history = daily_outage_q90(rows, build.EAGLEI, best_tracks, counties)

    table = feature_rows(rows, peaks, history)
    write_features(args.output, table, args.input, input_sha256)
    exposed, early = own_exposure_audit(rows, history)
    print(f"Wrote {len(table):,} rows to {args.output} and its sidecar {features_sidecar(args.output)}", flush=True)
    print(f"Rows needing the fit-time fill (no valid day or no positive customers): "
          f"{sum(row['ha_filled'] for row in table)}", flush=True)
    print(f"Rows with own exposure before issue: {len(exposed)}; starting before D - 3: {len(early)} {early}",
          flush=True)


if __name__ == "__main__":
    main()
