# /// script
# requires-python = ">=3.11"
# dependencies = ["pyproj==3.7.2", "pyshp==2.3.1", "shapely==2.1.2"]
# ///
"""Match Ian advisory 18 wind forecasts to EAGLE-I peaks in Florida.

Run with `uv run --python 3.13 hurricane_ian/run_pilot.py`. Forecast overlaps
use future snapshots and full 2022 TIGER/Line county boundaries, including
water. First overlap is a forecast snapshot time. The area share is the
maximum across individual snapshots. Outage outcomes use September 28 through
October 1, 2022, in UTC.
"""

import csv
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import shapefile
from pyproj import CRS, Transformer
from shapely import make_valid, transform
from shapely.geometry import shape


HERE = Path(__file__).resolve().parent
FORECAST = HERE / "al092022_fcst_018" / "al092022_2022092715_forecastradii.shp"
COUNTIES = HERE / "tl_2022_us_county.zip"
OUTAGES = HERE.parent / "outage_data" / "eaglei_outages_2022.csv"
OUTPUT = HERE / "ian_county_pilot.csv"

ISSUED = datetime(2022, 9, 27, 15, tzinfo=UTC)
START = datetime(2022, 9, 28, tzinfo=UTC)
END = datetime(2022, 10, 2, tzinfo=UTC)
INTERVAL = timedelta(minutes=15)
THRESHOLDS = (34, 50, 64)


def timestamp(value):
    return value.strftime("%Y-%m-%dT%H:%M:%SZ") if value is not None else ""


def projected_polygon(source_shape, projection):
    """Project polygon rings to CONUS Albers for intersections and area shares."""
    polygon = transform(shape(source_shape.__geo_interface__), projection.transform, interleaved=False)
    return polygon if polygon.is_valid else make_valid(polygon)


def read_forecasts():
    """Load the NHC polygons at valid times after advisory issuance."""
    projection = Transformer.from_crs(CRS.from_wkt(FORECAST.with_suffix(".prj").read_text()), 5070, always_xy=True)
    forecasts = {threshold: [] for threshold in THRESHOLDS}
    with shapefile.Reader(str(FORECAST)) as source:
        for item in source.iterShapeRecords():
            record = item.record
            if (record.STORMID, record.ADVNUM, record.TIMEZONE) != ("al092022", "18", "UTC"):
                raise ValueError("Unexpected storm, advisory, or timezone in the forecast file")
            if record.TAU == 0:
                continue
            valid = datetime.strptime(record.VALIDTIME, "%Y%m%d%H").replace(tzinfo=UTC)
            cycle = datetime.strptime(record.SYNOPTIME, "%Y%m%d%H").replace(tzinfo=UTC)
            if valid <= ISSUED or valid != cycle + timedelta(hours=record.TAU):
                raise ValueError(f"Invalid forecast valid time {record.VALIDTIME}")
            forecasts[record.RADII].append((valid, projected_polygon(item.shape, projection)))
    if [len(forecasts[threshold]) for threshold in THRESHOLDS] != [6, 6, 4]:
        raise ValueError("Unexpected count of forecast polygons by wind threshold")
    return forecasts


def read_counties():
    """Read Florida's county GEOIDs, names, and polygons from the Census ZIP."""
    with ZipFile(COUNTIES) as archive:
        crs = CRS.from_wkt(archive.read("tl_2022_us_county.prj").decode())
    projection = Transformer.from_crs(crs, 5070, always_xy=True)
    with shapefile.Reader(str(COUNTIES)) as source:
        counties = {
            record.GEOID: (record.NAME, projected_polygon(source.shape(record.oid), projection))
            for record in source.iterRecords(fields=["STATEFP", "GEOID", "NAME"])
            if record.STATEFP == "12"
        }
    if len(counties) != 67:
        raise ValueError(f"Expected 67 Florida counties, found {len(counties)}")
    return counties


def read_outages(counties):
    """Read observed 15-minute counts in the window, retaining reported zeros."""
    observations = {fips: {} for fips in counties}
    lower = START.strftime("%Y-%m-%d %H:%M:%S")
    upper = END.strftime("%Y-%m-%d %H:%M:%S")
    with OUTAGES.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        fips_col, count_col, time_col = map(header.index, ("fips_code", "customers_out", "run_start_time"))
        for row in rows:
            fips = row[fips_col]
            raw_time = row[time_col]
            if fips not in observations or not lower <= raw_time < upper:
                continue
            time = datetime.fromisoformat(raw_time).replace(tzinfo=UTC)
            count = int(row[count_col])
            county_counts = observations[fips]
            if time in county_counts or (time - START) % INTERVAL or count < 0:
                raise ValueError(f"Invalid or duplicate outage record for {fips} at {raw_time}")
            county_counts[time] = count
    return observations


def forecast_exposure(county, forecasts):
    """Summarize positive-area overlaps at the published forecast snapshots."""
    highest_threshold = None
    metrics = {}
    for threshold, snapshots in forecasts.items():
        shares = [(valid, county.intersection(polygon).area / county.area) for valid, polygon in snapshots]
        first = min((valid for valid, share in shares if share > 0), default=None)
        if first is not None:
            highest_threshold = threshold
        metrics[f"first_{threshold}kt_overlap_utc"] = timestamp(first)
        metrics[f"max_{threshold}kt_county_area_overlap_pct"] = round(100 * max(share for _, share in shares), 4)
    return {"highest_overlapping_threshold_kt": highest_threshold, **metrics}


def main():
    """Build one row per Florida county and replace the CSV after a successful run."""
    forecasts = read_forecasts()
    counties = read_counties()
    observations = read_outages(counties)
    rows = []
    for fips, (name, county) in sorted(counties.items()):
        counts = observations[fips]
        peak = max(counts.values(), default=None)
        peak_times = [time for time, count in counts.items() if count == peak]
        rows.append({
            "storm_id": "AL092022",
            "advisory_number": 18,
            "advisory_issued_utc": timestamp(ISSUED),
            "fips_code": fips,
            "county": name,
            **forecast_exposure(county, forecasts),
            "outage_window_start_utc": timestamp(START),
            "outage_window_end_exclusive_utc": timestamp(END),
            "expected_intervals": (END - START) // INTERVAL,
            "observed_intervals": len(counts),
            "reported_zero_intervals": sum(count == 0 for count in counts.values()),
            "peak_customers_out": peak,
            "first_peak_utc": timestamp(min(peak_times, default=None)),
            "intervals_at_peak": len(peak_times),
        })

    with TemporaryDirectory(dir=HERE) as work:
        temporary = Path(work) / OUTPUT.name
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(OUTPUT)
    print(f"Wrote {len(rows)} county rows to {OUTPUT}")


if __name__ == "__main__":
    main()
