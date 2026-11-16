"""Build county-level outage labels and decision-time forecasts for Atlantic storms.

Run from the project root with `python -m storm_join.build` after installing
the dependencies in requirements.txt. The screen records all 2015–2025 decks.
Inputs are the compact extracts under storm_join/inputs written by
`storm_join/extract_inputs.py`. Raw A-decks in nhc_data/atcf also work.
"""

import csv
import gzip
import math
import re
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
from .outages import (
    BASELINE_LOOKBACK, RECENT_LOOKBACK_DAYS, TRACKING_LOOKBACK_DAYS, OutageWindow, _quantile, extract_years,
    prior_record_days, read_county_day_maxima, read_county_days, read_coverage, summarize_outages,
)
from .tracks import (
    MAX_WINDOW, POST_EXPOSURE, exposure_records, forecast_track_features, outcome_window_end, read_best_tracks,
)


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
CUSTOMER_RATIO_BAND = (0.2, 1.2)
CUSTOMER_AGREEMENT = 1.25
CUSTOMER_OUTLIER_FACTOR = 3.0
FIPS_COLUMNS = ("county_fips", "fips_code", "county_fips_code", "fips", "geoid", "countyfips")
CUSTOMER_COLUMNS = ("customers", "total_customers", "mcc", "customer_count", "modeled_customers", "customers_modeled")
CUSTOMER_FILE = re.compile(r"mcc", re.IGNORECASE)
STRONG_CONTACT_KT = 34
HURRICANE_KT = 64
HURRICANE_TAIL = timedelta(days=14)
# Another storm's background exclusion lasts until the county's daily maximum is back within its pre-storm range.
RESTORATION_REFERENCE_DAYS = 28
RESTORATION_QUANTILE = 0.9
RESTORATION_LIMIT = timedelta(days=60)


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


def _aux_customers(aux_dir, fips_codes):
    """Read modeled customer counts from the release's auxiliary CSV, preferring one named like MCC."""
    candidates = []
    for path in sorted(Path(aux_dir).glob("*.csv")):
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        rows = list(csv.reader(text.splitlines()))
        if not rows:
            continue
        columns = {name.strip().lower().replace(" ", "_"): position for position, name in enumerate(rows[0])}
        fips_column = next((columns[name] for name in FIPS_COLUMNS if name in columns), None)
        customer_column = next((columns[name] for name in CUSTOMER_COLUMNS if name in columns), None)
        if fips_column is not None and customer_column is not None:
            candidates.append((path, rows[1:], fips_column, customer_column))
    if not candidates:
        return {}, None
    named = [candidate for candidate in candidates if CUSTOMER_FILE.search(candidate[0].name)]
    if len(named) == 1:
        path, rows, fips_column, customer_column = named[0]
    elif len(candidates) == 1:
        path, rows, fips_column, customer_column = candidates[0]
    else:
        raise ValueError("Several auxiliary files could hold customer counts: "
                         f"{[candidate[0].name for candidate in candidates]}. Keep one, such as MCC.csv.")
    values = {}
    for row in rows:
        if len(row) <= max(fips_column, customer_column):
            continue
        fips = row[fips_column].strip().split(".")[0].zfill(5)
        try:
            value = float(row[customer_column].strip().replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(value) or value <= 0:
            continue
        value = int(round(value))
        if values.setdefault(fips, value) != value:
            raise ValueError(f"{path.name} lists county {fips} twice with different customer counts")
    return {fips: value for fips, value in values.items() if fips in fips_codes}, path.name


def _recent_total_customers(eaglei_dir, fips_codes):
    """Largest positive total_customers that the 2024–2025 county-day files report per county."""
    wanted = {fips.encode("ascii") for fips in fips_codes}
    totals = {}
    for year in (2024, 2025):
        path = Path(eaglei_dir) / f"county_day_{year}.csv.gz"
        if not path.is_file():
            continue
        with gzip.open(path, "rb") as stream:
            stream.readline()
            for line in stream:
                if line[:5] in wanted:
                    total = line.rstrip(b"\r\n").rsplit(b",", 1)[1]
                    if total.isdigit() and int(total) > 0:
                        fips = line[:5].decode()
                        totals[fips] = max(totals.get(fips, 0), int(total))
    return totals


def read_customers(eaglei_dir, population, fips_codes):
    """Return customers served per county and the source of each value.

    Three estimates count the same customers: the EAGLE-I modeled customer
    count in the release's auxiliary file, the largest total_customers that
    the 2024–2025 files report, and the 2010 population times the median
    customers per person of the counties whose two counts agree within 25%.
    Each count has gross errors in both directions: the modeled count gives
    New Hanover, NC, 2,544 customers and the 2024 totals give Pender, NC,
    281,637 for 52,217 residents. A county takes the median of its estimates,
    which no single gross error can move far. With only one count besides the
    population estimate, the count stands unless it lies outside a factor of 3
    of that estimate.
    """
    fips_codes = set(fips_codes)
    aux, name = _aux_customers(Path(eaglei_dir) / "aux", fips_codes)
    totals = _recent_total_customers(eaglei_dir, fips_codes)
    agreeing = [(aux[fips] + totals[fips]) / 2 / population[fips] for fips in fips_codes
                if fips in aux and fips in totals and population.get(fips)
                and max(aux[fips], totals[fips]) <= CUSTOMER_AGREEMENT * min(aux[fips], totals[fips])]
    single = [value / population[fips] for counts in (aux, totals) for fips, value in counts.items()
              if fips in fips_codes and population.get(fips)]
    ratio = statistics.median(agreeing or single) if agreeing or single else FALLBACK_CUSTOMERS_PER_PERSON
    low, high = CUSTOMER_RATIO_BAND
    if not low <= ratio <= high:
        raise ValueError(f"The median customers per person is {ratio:.3f}, outside {CUSTOMER_RATIO_BAND}; "
                         "check the customer counts in storm_join/inputs/eaglei")
    customers, source = {}, {}
    for fips in sorted(fips_codes):
        counts = [(aux[fips], f"eaglei_aux:{name}")] if fips in aux else []
        counts += [(totals[fips], "eaglei_total_customers_2024_2025")] if fips in totals else []
        estimate = (int(round(population[fips] * ratio)), f"population_2010_x_{ratio:.3f}") if population.get(fips) \
            else None
        if estimate and len(counts) == 2:
            customers[fips], source[fips] = sorted(counts + [estimate])[1]
        elif estimate and len(counts) == 1:
            value = counts[0][0]
            plausible = estimate[0] / CUSTOMER_OUTLIER_FACTOR <= value <= estimate[0] * CUSTOMER_OUTLIER_FACTOR
            customers[fips], source[fips] = counts[0] if plausible else estimate
        elif counts:
            customers[fips], source[fips] = sorted(counts)[len(counts) // 2]
        elif estimate:
            customers[fips], source[fips] = estimate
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
    """Map each county–storm window to the other storms whose windows for the county share time with it."""
    by_county = defaultdict(list)
    for window in windows:
        by_county[window.fips_code].append(window)
    overlaps = defaultdict(set)
    for county_windows in by_county.values():
        for window in county_windows:
            for other in county_windows:
                if other.storm_id != window.storm_id and other.start < window.end and window.start < other.end:
                    overlaps[window.storm_id, window.fips_code].add(other.storm_id)
    return overlaps


def restoration_end(maxima, first_contact, tail_end, stop):
    """Return when another storm's background exclusion ends for a county.

    Restoration can outlast any fixed tail: Laura's left tens of thousands of
    Calcasieu Parish customers out for four weeks. The exclusion therefore runs
    to ``tail_end`` at least, and on until the first UTC day whose largest
    reported customers out is back within the county's pre-storm range: at most
    the 0.9 quantile of its daily maxima over the 28 days before the storm's
    first contact. ``maxima`` maps dates to daily maxima, None where no count
    was valid; a date without records counts as zero, and an unknown day cannot
    end the exclusion. If no day before ``stop`` qualifies, it runs to ``stop``,
    the decision or 60 days after the last contact, so a county whose ordinary
    level rose for good cannot lose every later background.
    """
    first_day = first_contact.date()
    reference = [maxima.get(first_day - timedelta(days=offset), 0)
                 for offset in range(1, RESTORATION_REFERENCE_DAYS + 1)]
    reference = [value for value in reference if value is not None]
    if not reference:
        return tail_end
    threshold = _quantile(reference, RESTORATION_QUANTILE)
    day = tail_end.date()
    while (start := datetime.combine(day, datetime.min.time(), UTC)) < stop:
        value = maxima.get(day, 0)
        if value is not None and value <= threshold:
            return max(tail_end, start)
        day += timedelta(days=1)
    return max(tail_end, stop)


def exposure_periods(storm_id, index, issue, end, exposures, maxima=None):
    """Other storms' background exclusions for a county, and the storms overlapping its outcome window.

    ``exposures`` maps storm IDs to ``exposure_records`` results. Another
    storm overlaps the window when its strong contact with the county, a
    34-knot footprint or a center within 100 km of a storm of at least 34
    knots, comes within 72 hours of the window. The background skips every
    contact from first exposure to 72 hours after the last, or 14 days after
    it when a hurricane's footprint covered the county, since restoration
    can outlast three days, and on while the county's outages stay above
    their pre-storm range (``restoration_end`` with the county's daily
    ``maxima``). It also skips the storm's own exposure before issue.
    """
    maxima = maxima or {}
    periods, overlapping = [], set()
    for other_id, records in exposures.items():
        hits = records.get(index)
        if not hits:
            continue
        if other_id == storm_id:
            before = [hit.time for hit in hits if hit.time < issue]
            if before:
                periods.append((before[0], issue))
            continue
        severe = any(hit.footprint and hit.max_wind_kt >= HURRICANE_KT for hit in hits)
        low, high = hits[0].time, hits[-1].time + (HURRICANE_TAIL if severe else POST_EXPOSURE)
        if low < issue:
            high = restoration_end(maxima, low, high, min(issue, hits[-1].time + RESTORATION_LIMIT))
        if high > issue - BASELINE_LOOKBACK and low < issue:
            periods.append((low, high))
        strong = [hit.time for hit in hits if hit.footprint or hit.max_wind_kt >= STRONG_CONTACT_KT]
        if strong and strong[0] < end and strong[-1] + POST_EXPOSURE > issue:
            overlapping.add(other_id)
    return periods, overlapping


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


def write_roster(decisions, counties):
    """Write the forecast rosters the extractor needs, before any outage data is read."""
    OUTPUTS.mkdir(exist_ok=True)
    with (OUTPUTS / "roster.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["storm_id", "fips_code", "decision_issued_utc"])
        for storm_id, decision, roster in decisions:
            for index, _ in roster:
                writer.writerow([storm_id, counties[index].fips, utc(decision.issued_utc)])


def outcome_columns(summary, tracked):
    """Withhold outcome labels for untracked counties; feed gaps arrive without a peak."""
    labels = ("peak_censored", "peak_customers_out", "first_peak_utc", "intervals_at_peak", "peak_in_final_6h",
              "background_peak_customers_out", "baseline_median_customers_out")
    values = {key: ("" if value is None else value) for key, value in summary.items()}
    if not tracked:
        values.update(dict.fromkeys(labels, ""))
    peak, background = values["peak_customers_out"], values["background_peak_customers_out"]
    values["peak_excess_customers_out"] = max(peak - background, 0) if "" not in (peak, background) else ""
    return values


def main():
    """Screen advisories, overlay forecasts, and join EAGLE-I once per extract file."""
    decks = adeck_paths()
    counties = read_counties()
    county_index = STRtree([county.geometry for county in counties])
    population = read_population()
    storm_ids = {path.name[1:9].upper() for path in decks}
    names, landfalls = read_landfall_audit(storm_ids, county_index)

    storm_rows, decisions = [], []
    for path in decks:
        storm_id = path.name[1:9].upper()
        forecasts = read_forecasts(path)
        decision = choose_advisory(forecasts, counties, county_index)
        landfall = landfalls.get(storm_id)
        screen = {
            "storm_id": storm_id,
            "storm_name": names.get(storm_id, ""),
            "season": int(storm_id[-4:]),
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
            roster = list(county_features(decision, counties, county_index))
            screen.update({
                "status": "triggered",
                "decision_cycle_utc": utc(decision.cycle_utc),
                "decision_issued_utc": utc(decision.issued_utc),
                "decision_technique": decision.technique,
                "issue_at_or_after_conus_landfall": int(landfall is not None and decision.issued_utc >= landfall),
                "county_count": len(roster),
            })
            decisions.append((storm_id, decision, roster))
            print(f"{storm_id} {screen['storm_name']}: {len(roster)} counties, issue {utc(decision.issued_utc)}",
                  flush=True)
        storm_rows.append(screen)
    if not decisions:
        raise ValueError("No Atlantic storm triggered in the contiguous U.S.")
    write_roster(decisions, counties)

    best_tracks = read_best_tracks(BEST_TRACKS, seasons=SEASONS)
    candidates = {index for _, _, roster in decisions for index, _ in roster}
    exposures = {storm_id: exposure_records(fixes, counties, county_index, candidates)
                 for storm_id, fixes in sorted(best_tracks.items())}
    missing_tracks = sorted(storm_id for storm_id, _, _ in decisions if storm_id not in best_tracks)
    if missing_tracks:
        print(f"WARNING: no HURDAT2 track for {missing_tracks}; their windows use the 96-hour minimum", flush=True)

    screens = {row["storm_id"]: row for row in storm_rows}
    county_rows, windows, exclusions, exposure_overlaps, pending = [], [], {}, {}, {}
    for storm_id, decision, roster in decisions:
        issue, screen = decision.issued_utc, screens[storm_id]
        landfall = landfalls.get(storm_id)
        track = forecast_track_features(decision, [counties[index] for index, _ in roster])
        own = exposures.get(storm_id, {})
        for index, features in roster:
            county = counties[index]
            inside = [hit.time for hit in own.get(index, ()) if issue <= hit.time <= issue + MAX_WINDOW]
            last = inside[-1] if inside else None
            end, rule = outcome_window_end(issue, last)
            if storm_id not in best_tracks:
                rule = "no_best_track_96h"
            key = (storm_id, county.fips)
            windows.append(OutageWindow(storm_id, county.fips, issue, end))
            pending[key] = (storm_id, index, issue, end)
            county_rows.append({
                "storm_id": storm_id,
                "storm_name": screen["storm_name"],
                "season": screen["season"],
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
                "issue_at_or_after_conus_landfall": screen["issue_at_or_after_conus_landfall"],
                "best_track_available": int(storm_id in best_tracks),
                "best_track_exposed": int(last is not None),
                "best_track_last_exposure_utc": utc(last),
                "outage_window_start_utc": utc(issue),
                "outage_window_end_exclusive_utc": utc(end),
                "outage_window_rule": rule,
            })

    roster_overlaps = overlapping_windows(windows)
    roster_fips = {row["fips_code"] for row in county_rows}
    first_year = min(window.start - BASELINE_LOOKBACK for window in windows).year
    last_year = max(window.end for window in windows).year
    years = sorted(year for year in extract_years(EAGLEI) if first_year - 1 <= year <= last_year + 1)
    if not years:
        raise FileNotFoundError(f"No EAGLE-I extracts in {EAGLEI}; run storm_join/extract_inputs.py "
                                "--roster storm_join/results/roster.csv, which this build has just written")
    county_days = read_county_days(EAGLEI, roster_fips, years)
    maxima = read_county_day_maxima(EAGLEI, roster_fips, years)
    for key, (storm_id, index, issue, end) in pending.items():
        exclusions[key], exposure_overlaps[key] = exposure_periods(
            storm_id, index, issue, end, exposures, maxima.get(key[1], {}))
    coverage = read_coverage(EAGLEI, years)
    data_start = datetime.fromtimestamp(min(coverage) * 900, UTC).date() if coverage else None
    print(f"Joining {len(windows):,} county–storm windows to EAGLE-I extracts for {years[0]}–{years[-1]}", flush=True)
    outcomes = summarize_outages(EAGLEI, windows, county_days, exclusions, coverage)
    customers, customer_source = read_customers(EAGLEI, population, roster_fips)
    for row in county_rows:
        key = (row["storm_id"], row["fips_code"])
        issue = datetime.fromisoformat(row["decision_issued_utc"].replace("Z", "+00:00"))
        others = roster_overlaps.get(key, set()) | exposure_overlaps[key]
        recent = prior_record_days(county_days, row["fips_code"], issue, RECENT_LOOKBACK_DAYS)
        lookback = TRACKING_LOOKBACK_DAYS if data_start is None else min(
            TRACKING_LOOKBACK_DAYS, max(0, (issue.date() - data_start).days))
        row["overlapping_outage_window"] = int(bool(others))
        row["overlapping_storms"] = ";".join(sorted(others))
        row["customers_served"] = customers.get(row["fips_code"], "")
        row["customers_source"] = customer_source.get(row["fips_code"], "")
        row["prior_record_days"] = prior_record_days(county_days, row["fips_code"], issue)
        row["tracking_lookback_days"] = lookback
        row["recent_record_days"] = recent
        row["county_tracked"] = int(recent > 0)
        row.update(outcome_columns(outcomes[key], recent > 0))
    write_results(county_rows, storm_rows)

    print(f"Wrote {len(county_rows):,} county–storm rows and {len(storm_rows)} storm screening rows", flush=True)
    print(f"Customer sources: {dict(Counter(row['customers_source'].split(':')[0] for row in county_rows))}",
          flush=True)
    lapsed = sum(1 for row in county_rows if row["prior_record_days"] and not row["recent_record_days"])
    untracked = Counter((row["state_fips"], row["season"]) for row in county_rows if not row["county_tracked"])
    print(f"Untracked county–storm rows by (state, season): {dict(sorted(untracked.items()))}; "
          f"{lapsed} of them had records earlier in the year", flush=True)
    feed_gaps = Counter(row["feed_gap"] for row in county_rows if row["county_tracked"] and row["feed_gap"])
    print(f"Feed gaps among tracked rows: {dict(feed_gaps)}", flush=True)
    censored = Counter(row["storm_id"] for row in county_rows if row["peak_censored"] == 1)
    print(f"Lower-bound (censored) peaks by storm: {dict(sorted(censored.items()))}", flush=True)
    by_kind = Counter("roster window" if key in roster_overlaps else "best-track exposure"
                      for key in exposure_overlaps if roster_overlaps.get(key) or exposure_overlaps[key])
    print(f"Rows overlapping another storm: {dict(by_kind)}", flush=True)
    withheld = Counter((row["outage_window_rule"], row["feed_gap"]) for row in county_rows
                       if row["county_tracked"] and row["feed_gap"])
    print(f"Feed gaps by window rule: {dict(sorted(withheld.items()))}", flush=True)


if __name__ == "__main__":
    main()
