"""Build county-level outage labels and decision-time forecasts for Atlantic storms.

Run from the project root with `python -m storm_join.build` after installing
the dependencies in requirements.txt. The screen records all 2015–2025 decks.
"""

import csv
from collections import defaultdict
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
from .outages import OutageWindow, summarize_outages


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUTS = HERE / "inputs"
OUTPUTS = HERE / "results"
COUNTIES = INPUTS / "cb_2021_us_county_500k.zip"
POPULATION = INPUTS / "co-est2019-alldata.csv"
BEST_TRACKS = INPUTS / "hurdat2-1851-2025-092326.txt"
NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}
MIN_OVERLAP = 0.05
TRIGGER_STEPS = {12, 24, 36, 48}
FEATURE_STEPS = {34: {12, 24, 36, 48, 72}, 50: {12, 24, 36, 48, 72}, 64: {12, 24, 36}}
OUTCOME_LENGTH = timedelta(hours=96)
LANDFALL_TOLERANCE_METERS = 15_000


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
    """Construct same-horizon features from the frozen advisory only."""
    max_shares = defaultdict(lambda: dict.fromkeys(FEATURE_STEPS, 0.0))
    first_lead = {}
    max_wind = defaultdict(int)
    available_steps = set()
    for snapshot in forecast.snapshots:
        threshold = snapshot.threshold_kt
        if snapshot.tau_hours not in FEATURE_STEPS[threshold]:
            continue
        lead = (snapshot.valid_utc - forecast.issued_utc).total_seconds() / 3600
        if threshold == 34:
            available_steps.add(snapshot.tau_hours)
        for index, share in county_overlaps(snapshot, counties, county_index):
            max_shares[index][threshold] = max(max_shares[index][threshold], share)
            if threshold == 34 and share >= MIN_OVERLAP:
                first_lead[index] = min(first_lead.get(index, lead), lead)
                max_wind[index] = max(max_wind[index], snapshot.max_wind_kt)

    initial_shares = {}
    for snapshot in forecast.initial_radii:
        if snapshot.threshold_kt == 34:
            initial_shares.update(county_overlaps(snapshot, counties, county_index))

    for index in sorted(first_lead, key=lambda index: counties[index].fips):
        yield counties[index], {
            **{f"max_{threshold}kt_overlap_share": round(share, 8) for threshold, share in max_shares[index].items()},
            "first_34kt_overlap_hours": first_lead[index],
            "initial_34kt_overlap_share": round(initial_shares.get(index, 0.0), 8),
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


def main():
    """Screen advisories, overlay forecasts, and join EAGLE-I once per year."""
    paths = (ROOT / "nhc_data" / "atcf").glob("aal[0-9][0-9]20[12][0-9].dat.gz")
    decks = sorted(
        (path for path in paths if 2015 <= int(path.name[5:9]) <= 2025),
        key=lambda path: (path.name[5:9], path.name[3:5]),
    )
    if not decks or {int(path.name[5:9]) for path in decks} != set(range(2015, 2026)):
        raise ValueError("Expected Atlantic A-decks for every season 2015–2025")
    counties = read_counties()
    county_index = STRtree([county.geometry for county in counties])
    population = read_population()
    names, landfalls = read_landfall_audit({path.name[1:9].upper() for path in decks}, county_index)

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
            end = issue + OUTCOME_LENGTH
            after_landfall = int(landfall is not None and issue >= landfall)
            screen.update({
                "status": "triggered",
                "decision_cycle_utc": utc(decision.cycle_utc),
                "decision_issued_utc": utc(issue),
                "decision_technique": decision.technique,
                "issue_at_or_after_conus_landfall": after_landfall,
            })
            for county, features in county_features(decision, counties, county_index):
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
                    "first_landfall_near_conus_utc": utc(landfall),
                    "issue_at_or_after_conus_landfall": after_landfall,
                    "outage_window_start_utc": utc(issue),
                    "outage_window_end_exclusive_utc": utc(end),
                })
                screen["county_count"] += 1
            print(f"{storm_id} {screen['storm_name']}: {screen['county_count']} counties, issue {utc(issue)}", flush=True)
        storm_rows.append(screen)

    if not county_rows:
        raise ValueError("No Atlantic storm triggered in the contiguous U.S.")
    conflicts = overlapping_windows(windows)
    print(f"Joining {len(windows):,} county–storm windows to EAGLE-I", flush=True)
    outcomes = summarize_outages(ROOT / "outage_data", windows)
    for row in county_rows:
        key = (row["storm_id"], row["fips_code"])
        row["overlapping_outage_window"] = int(key in conflicts)
        row.update(outcomes[key])
    write_results(county_rows, storm_rows)
    print(f"Wrote {len(county_rows):,} county–storm rows and {len(storm_rows)} storm screening rows", flush=True)


if __name__ == "__main__":
    main()
