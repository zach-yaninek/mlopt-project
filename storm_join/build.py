"""Build county-level outage labels and decision-time forecasts for Atlantic storms.

Run from the project root with `python -m storm_join.build` after installing
the dependencies in requirements.txt. The screen records all 2015–2025 decks.
Inputs are the compact extracts under storm_join/inputs written by
`storm_join/extract_inputs.py`. Raw A-decks in nhc_data/atcf also work.
"""

import csv
import gzip
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import shapefile
from pyproj import CRS, Transformer
from shapely import STRtree, make_valid, transform
from shapely.geometry import Point, shape
from shapely.geometry.base import BaseGeometry

from .forecasts import read_forecasts, wind_polygon
from .outages import BASELINE_LOOKBACK, OutageWindow, prior_record_days, read_county_days, summarize_outages
from .tracks import forecast_track_features, last_exposures, outcome_window_end, read_best_tracks


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUTS = HERE / "inputs"
OUTPUTS = HERE / "results"
COUNTIES = INPUTS / "cb_2021_us_county_500k.zip"
POPULATION = INPUTS / "co-est2019-alldata.csv"
BEST_TRACKS = INPUTS / "hurdat2-1851-2025-092326.txt"
EAGLEI = INPUTS / "eaglei"
ATCF_DIRECTORIES = (INPUTS / "atcf", ROOT / "nhc_data" / "atcf")
NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}
SEASONS = range(2015, 2026)
MIN_OVERLAP = 0.05
TRIGGER_STEPS = {12, 24, 36, 48}
FEATURE_STEPS = {34: {12, 24, 36, 48, 72}, 50: {12, 24, 36, 48, 72}}
LANDFALL_TOLERANCE_METERS = 15_000
FALLBACK_CUSTOMERS_PER_PERSON = 0.45
FIPS_COLUMNS = ("county_fips", "fips_code", "fips", "geoid", "countyfips")
CUSTOMER_COLUMNS = ("customers", "total_customers", "mcc", "customer_count", "modeled_customers")


@dataclass(frozen=True)
class County:
    fips: str
    name: str
    land_area_km2: float
    geometry: BaseGeometry
    area: float


def utc(value):
    return value.strftime("%Y-%m-%dT%H:%M:%SZ") if value else ""


def read_counties():
    """Use generalized shoreline boundaries and preserve legacy Connecticut FIPS."""
    with ZipFile(COUNTIES) as archive:
        crs = CRS.from_wkt(archive.read("cb_2021_us_county_500k.prj").decode())
    projection = Transformer.from_crs(crs, 5070, always_xy=True)
    counties = []
    with shapefile.Reader(str(COUNTIES)) as reader:
        for record in reader.iterRecords(fields=["STATEFP", "GEOID", "NAME", "ALAND"]):
            if record.STATEFP in NON_CONUS:
                continue
            geometry = shape(reader.shape(record.oid).__geo_interface__)
            polygon = transform(geometry, projection.transform, interleaved=False)
            if not polygon.is_valid:
                polygon = make_valid(polygon)
            if polygon.area <= 0:
                raise ValueError(f"County {record.GEOID} has no polygon area")
            counties.append(County(record.GEOID, record.NAME, record.ALAND / 1e6, polygon, polygon.area))
    if len({county.fips for county in counties}) != len(counties):
        raise ValueError("County FIPS must be unique")
    return counties


def read_population():
    """Extract published 2010 Census counts, available before every decision."""
    with POPULATION.open(encoding="latin-1", newline="") as stream:
        return {
            row["STATE"].zfill(2) + row["COUNTY"].zfill(3): int(row["CENSUS2010POP"])
            for row in csv.DictReader(stream)
            if row["SUMLEV"] == "050"
        }


def read_customers(eaglei_dir, population, fips_codes):
    """Return customers served per county and the source of each value.

    Use EAGLE-I modeled customer counts when the release's auxiliary file is
    present. Otherwise use the largest total_customers that the 2024–2025
    files report for the county. Remaining counties scale their 2010
    population by the median customers-per-person ratio of the others.
    """
    customers, source = {}, {}
    for path in sorted((Path(eaglei_dir) / "aux").glob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = {name.strip().lower(): name for name in reader.fieldnames or ()}
            fips_column = next((columns[name] for name in FIPS_COLUMNS if name in columns), None)
            customer_column = next((columns[name] for name in CUSTOMER_COLUMNS if name in columns), None)
            if fips_column is None or customer_column is None:
                continue
            for row in reader:
                fips = row[fips_column].strip().split(".")[0].zfill(5)
                try:
                    value = float(row[customer_column])
                except (TypeError, ValueError):
                    continue
                if fips in fips_codes and value > 0:
                    customers[fips] = int(round(value))
                    source[fips] = f"eaglei_aux:{path.name}"
        if customers:
            break
    if not customers:
        wanted = {fips.encode("ascii") for fips in fips_codes}
        for year in (2024, 2025):
            path = Path(eaglei_dir) / f"county_day_{year}.csv.gz"
            if not path.is_file():
                continue
            with gzip.open(path, "rb") as stream:
                stream.readline()
                for line in stream:
                    if line[:5] in wanted:
                        total = line.rstrip(b"\r\n").rsplit(b",", 1)[1]
                        if total:
                            fips = line[:5].decode()
                            customers[fips] = max(customers.get(fips, 0), int(total))
                            source[fips] = "eaglei_total_customers_2024_2025"
    ratios = [customers[fips] / population[fips] for fips in customers if population.get(fips)]
    ratio = statistics.median(ratios) if ratios else FALLBACK_CUSTOMERS_PER_PERSON
    for fips in fips_codes:
        if fips not in customers and population.get(fips):
            customers[fips] = int(round(population[fips] * ratio))
            source[fips] = f"population_2010_x_{ratio:.3f}"
    return customers, source


def read_landfall_audit(storm_ids, county_index):
    """Flag the first HURDAT2 landfall position within 15 km of a CONUS county.

    Positions are rounded to tenths of a degree. This approximation is an
    audit of event timing only and never used to construct forecast features.
    """
    projection = Transformer.from_crs(4326, 5070, always_xy=True)
    names, first_landfall = {}, {}
    storm_id = None
    with BEST_TRACKS.open(newline="") as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            if row[0].startswith("AL"):
                storm_id = row[0].strip()
                if storm_id in storm_ids:
                    names[storm_id] = row[1].strip()
                continue
            if storm_id not in storm_ids or row[2].strip() != "L" or storm_id in first_landfall:
                continue
            lat, lon = row[4].strip(), row[5].strip()
            x, y = projection.transform(
                float(lon[:-1]) * (-1 if lon[-1] == "W" else 1),
                float(lat[:-1]) * (-1 if lat[-1] == "S" else 1),
            )
            nearby = county_index.query(Point(x, y), predicate="dwithin", distance=LANDFALL_TOLERANCE_METERS)
            if len(nearby):
                first_landfall[storm_id] = datetime.strptime(row[0] + row[1], "%Y%m%d%H%M").replace(tzinfo=UTC)
    return names, first_landfall


def county_overlaps(snapshot, counties, county_index):
    """Yield county indices and shares intersecting one forecast wind contour."""
    polygon = wind_polygon(snapshot)
    for index in county_index.query(polygon, predicate="intersects"):
        county = counties[index]
        share = county.geometry.intersection(polygon).area / county.area
        if share > 0:
            yield index, min(1.0, share)


def choose_advisory(forecasts, counties, county_index):
    """Use the first routine issue forecasting at least 5% overlap within 45 hours."""
    for forecast in forecasts:
        for snapshot in forecast.snapshots:
            if snapshot.threshold_kt == 34 and snapshot.tau_hours in TRIGGER_STEPS:
                if any(share >= MIN_OVERLAP for _, share in county_overlaps(snapshot, counties, county_index)):
                    return forecast
    return None


def county_features(forecast, counties, county_index):
    """Construct same-horizon wind-field features from the frozen advisory only."""
    max_shares = defaultdict(lambda: dict.fromkeys(FEATURE_STEPS, 0.0))
    first_lead = {}
    max_wind = defaultdict(int)
    available_steps = set()
    for snapshot in forecast.snapshots:
        threshold = snapshot.threshold_kt
        if threshold not in FEATURE_STEPS or snapshot.tau_hours not in FEATURE_STEPS[threshold]:
            continue
        lead = (snapshot.valid_utc - forecast.issued_utc).total_seconds() / 3600
        if threshold == 34:
            available_steps.add(snapshot.tau_hours)
        for index, share in county_overlaps(snapshot, counties, county_index):
            max_shares[index][threshold] = max(max_shares[index][threshold], share)
            if threshold == 34 and share >= MIN_OVERLAP:
                first_lead[index] = min(first_lead.get(index, lead), lead)
                max_wind[index] = max(max_wind[index], snapshot.max_wind_kt)

    for index in sorted(first_lead, key=lambda index: counties[index].fips):
        yield index, {
            **{f"max_{threshold}kt_overlap_share": round(share, 8) for threshold, share in max_shares[index].items()},
            "first_34kt_overlap_hours": first_lead[index],
            "max_overlapping_forecast_wind_kt": max_wind[index],
            "available_34kt_forecast_steps": len(available_steps),
        }


def overlapping_windows(windows):
    """Flag all county–storm windows that share time with another storm's window."""
    by_county = defaultdict(list)
    for window in windows:
        by_county[window.fips_code].append(window)
    conflicts = set()
    for county_windows in by_county.values():
        active = []
        for window in sorted(county_windows, key=lambda window: window.start):
            active = [other for other in active if other.end > window.start]
            if active:
                conflicts.add((window.storm_id, window.fips_code))
                conflicts.update((other.storm_id, other.fips_code) for other in active)
            active.append(window)
    return conflicts


def adeck_paths():
    """Use the official-forecast extract when present, otherwise the raw archive."""
    for directory in ATCF_DIRECTORIES:
        decks = sorted(
            (path for path in directory.glob("aal[0-9][0-9]20[12][0-9].dat.gz") if int(path.name[5:9]) in SEASONS),
            key=lambda path: (path.name[5:9], path.name[3:5]),
        )
        if decks:
            if {int(path.name[5:9]) for path in decks} != set(SEASONS):
                raise ValueError(f"Expected Atlantic A-decks for every season 2015–2025 in {directory}")
            return decks
    raise ValueError("No Atlantic A-decks found; run storm_join/extract_inputs.py or place them in nhc_data/atcf")


def window_years(windows):
    """Return the years spanned by outcome and baseline periods."""
    years = set()
    for window in windows:
        day = (window.start - BASELINE_LOOKBACK).date()
        while day < window.end.date() + timedelta(days=1):
            years.add(day.year)
            day += timedelta(days=1)
    return years


def write_results(county_rows, storm_rows):
    """Publish the join and screening audit after both have been computed."""
    OUTPUTS.mkdir(exist_ok=True)
    tables = {"county_storm.csv": county_rows, "storm_screen.csv": storm_rows}
    with TemporaryDirectory(dir=OUTPUTS) as work:
        for name, rows in tables.items():
            with (Path(work) / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for name in tables:
            (Path(work) / name).replace(OUTPUTS / name)


def outcome_columns(row, summary, tracked):
    """Keep outcome labels only for counties EAGLE-I tracked before the decision."""
    labels = ("peak_customers_out", "first_peak_utc", "intervals_at_peak", "peak_in_final_6h", "baseline_customers_out")
    values = {key: ("" if value is None else value) for key, value in summary.items()}
    if not tracked:
        values.update(dict.fromkeys(labels, ""))
    peak, baseline = values["peak_customers_out"], values["baseline_customers_out"]
    values["peak_excess_customers_out"] = max(peak - baseline, 0) if "" not in (peak, baseline) else ""
    return values


def main():
    """Screen advisories, overlay forecasts, and join EAGLE-I once per year."""
    decks = adeck_paths()
    counties = read_counties()
    county_index = STRtree([county.geometry for county in counties])
    population = read_population()
    storm_ids = {path.name[1:9].upper() for path in decks}
    names, landfalls = read_landfall_audit(storm_ids, county_index)
    best_tracks = read_best_tracks(BEST_TRACKS, storm_ids)

    county_rows, storm_rows, windows = [], [], []
    for path in decks:
        storm_id = path.name[1:9].upper()
        season = int(storm_id[-4:])
        forecasts = read_forecasts(path)
        decision = choose_advisory(forecasts, counties, county_index)
        landfall = landfalls.get(storm_id)
        screen = {
            "storm_id": storm_id,
            "storm_name": names.get(storm_id, ""),
            "season": season,
            "routine_advisories": len(forecasts),
            "status": "no_conus_trigger" if forecasts else "no_routine_advisory",
            "decision_cycle_utc": "",
            "decision_issued_utc": "",
            "decision_technique": "",
            "first_landfall_near_conus_utc": utc(landfall),
            "issue_at_or_after_conus_landfall": "",
            "county_count": 0,
        }
        if decision is not None:
            issue = decision.issued_utc
            after_landfall = int(landfall is not None and issue >= landfall)
            screen.update({
                "status": "triggered",
                "decision_cycle_utc": utc(decision.cycle_utc),
                "decision_issued_utc": utc(issue),
                "decision_technique": decision.technique,
                "issue_at_or_after_conus_landfall": after_landfall,
            })
            roster = list(county_features(decision, counties, county_index))
            track = forecast_track_features(decision, [counties[index] for index, _ in roster])
            exposures = last_exposures(best_tracks.get(storm_id, []), issue, [index for index, _ in roster],
                                       counties, county_index)
            for index, features in roster:
                county = counties[index]
                end, rule = outcome_window_end(issue, exposures.get(index))
                windows.append(OutageWindow(storm_id, county.fips, issue, end))
                county_rows.append({
                    "storm_id": storm_id,
                    "storm_name": screen["storm_name"],
                    "season": season,
                    "fips_code": county.fips,
                    "county": county.name,
                    "state_fips": county.fips[:2],
                    "decision_cycle_utc": utc(decision.cycle_utc),
                    "decision_issued_utc": utc(issue),
                    "decision_technique": decision.technique,
                    "population_2010": population.get(county.fips),
                    "land_area_km2": round(county.land_area_km2, 6),
                    **features,
                    **track[county.fips],
                    "first_landfall_near_conus_utc": utc(landfall),
                    "issue_at_or_after_conus_landfall": after_landfall,
                    "best_track_exposed": int(index in exposures),
                    "best_track_last_exposure_utc": utc(exposures.get(index)),
                    "outage_window_start_utc": utc(issue),
                    "outage_window_end_exclusive_utc": utc(end),
                    "outage_window_rule": rule,
                })
                screen["county_count"] += 1
            print(f"{storm_id} {screen['storm_name']}: {screen['county_count']} counties, issue {utc(issue)}", flush=True)
        storm_rows.append(screen)

    if not county_rows:
        raise ValueError("No Atlantic storm triggered in the contiguous U.S.")
    conflicts = overlapping_windows(windows)
    roster_fips = {row["fips_code"] for row in county_rows}
    required = window_years(windows)
    lookback = {window.start.year - 1 for window in windows} - required
    available = {year for year in lookback if (EAGLEI / f"county_day_{year}.csv.gz").is_file()}
    county_days = read_county_days(EAGLEI, roster_fips, sorted(required | available))
    print(f"Joining {len(windows):,} county–storm windows to EAGLE-I", flush=True)
    outcomes = summarize_outages(EAGLEI, windows, county_days)
    customers, customer_source = read_customers(EAGLEI, population, roster_fips)
    for row in county_rows:
        key = (row["storm_id"], row["fips_code"])
        issue = datetime.fromisoformat(row["decision_issued_utc"].replace("Z", "+00:00"))
        record_days = prior_record_days(county_days, row["fips_code"], issue)
        row["overlapping_outage_window"] = int(key in conflicts)
        row["customers_served"] = customers.get(row["fips_code"], "")
        row["customers_source"] = customer_source.get(row["fips_code"], "")
        row["prior_record_days"] = record_days
        row["county_tracked"] = int(record_days > 0)
        row.update(outcome_columns(row, outcomes[key], record_days > 0))
    write_results(county_rows, storm_rows)
    sources = Counter(row["customers_source"].split(":")[0] for row in county_rows)
    untracked = Counter((row["state_fips"], row["season"]) for row in county_rows if not row["county_tracked"])
    print(f"Wrote {len(county_rows):,} county–storm rows and {len(storm_rows)} storm screening rows", flush=True)
    print(f"Customer sources: {dict(sources)}", flush=True)
    print(f"Untracked county–storm rows by (state, season): {dict(sorted(untracked.items()))}", flush=True)


if __name__ == "__main__":
    main()
