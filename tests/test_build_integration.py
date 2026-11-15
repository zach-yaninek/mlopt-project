"""End-to-end build on real boundaries and best tracks with a synthetic Sally-like forecast and outages."""

import csv
import gzip
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest
from shapely import STRtree

from storm_join import build


ISSUE = datetime(2020, 9, 12, 3, tzinfo=UTC)
HEADER = "fips_code,county,state,customers_out,run_start_time"
DAY_HEADER = "fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers"
FORECAST = [  # TAU, latitude, longitude, wind, 34-kt radii, 50-kt radii
    (3, "256N", "802W", 30, (0, 0, 0, 0), None),
    (12, "260N", "815W", 40, (40, 40, 0, 30), None),
    (24, "270N", "835W", 45, (60, 60, 30, 40), None),
    (36, "280N", "855W", 55, (70, 70, 40, 50), None),
    (48, "290N", "870W", 65, (90, 90, 60, 60), (40, 40, 20, 20)),
    (72, "305N", "880W", 75, (100, 100, 60, 60), (40, 40, 20, 20)),
    (96, "325N", "870W", 40, (60, 60, 0, 0), None),
    (120, "345N", "840W", 25, (0, 0, 0, 0), None),
]


def adeck_lines():
    for tau, lat, lon, wind, radii34, radii50 in FORECAST:
        for rad, radii in ((34, radii34), (50, radii50)):
            if radii is not None:
                yield (f"AL, 19, 2020091200, 03, OFCL, {tau:3d}, {lat}, {lon}, {wind:3d}, 1000, TS, {rad:3d}, NEQ, "
                       + ", ".join(f"{r:4d}" for r in radii))


COVERAGE_START = datetime(2019, 11, 1, tzinfo=UTC)
COVERAGE_END = datetime(2021, 1, 1, tzinfo=UTC)


def write_outages(directory, records):
    """Write extracts, county-day summaries, and dense nationwide coverage for 2019 and 2020."""
    for year in (2019, 2020):
        rows = sorted((r for r in records if r[1].year == year), key=lambda r: (r[1], r[0]))
        with gzip.open(directory / f"eaglei_outages_{year}.csv.gz", "wt") as stream:
            stream.write(HEADER + "\n")
            stream.writelines(f"{fips},County,State,{count},{moment:%Y-%m-%d %H:%M:%S}\n" for fips, moment, count in rows)
        days = Counter((fips, moment.date().isoformat()) for fips, moment, _ in rows)
        with gzip.open(directory / f"county_day_{year}.csv.gz", "wt") as stream:
            stream.write(DAY_HEADER + "\n")
            stream.writelines(f"{fips},{day},{n},0,0,,\n" for (fips, day), n in sorted(days.items()))
        moment = max(COVERAGE_START, datetime(year, 1, 1, tzinfo=UTC))
        with gzip.open(directory / f"coverage_{year}.csv.gz", "wt") as stream:
            stream.write("quarter_hour_utc,records\n")
            while moment < min(COVERAGE_END, datetime(year + 1, 1, 1, tzinfo=UTC)):
                stream.write(f"{moment:%Y-%m-%d %H:%M},500\n")
                moment += timedelta(minutes=15)


def escambia_storm():
    """Continuous records rising to 200,000 at 2020-09-16T12Z, a blank slot, then gradual restoration."""
    records, moment = [], datetime(2020, 9, 14, tzinfo=UTC)
    peak = datetime(2020, 9, 16, 12, tzinfo=UTC)
    while moment < datetime(2020, 9, 19, 12, tzinfo=UTC):
        hours = (moment - peak).total_seconds() / 3600
        if hours < 0:
            records.append(("12033", moment, int(1_000 + 150_000 * (1 + hours / 60))))
        elif hours == 0:
            records.append(("12033", moment, 200_000))
        elif hours == 0.25:
            records.append(("12033", moment, ""))
        else:
            records.append(("12033", moment, max(40, int(180_000 * (1 - hours / 66)))))
        moment += timedelta(minutes=15)
    return records


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("build")
    atcf, eaglei, results = root / "atcf", root / "eaglei", root / "results"
    for directory in (atcf, eaglei, results):
        directory.mkdir()
    with gzip.open(atcf / "aal192020.dat.gz", "wt") as stream:
        stream.write("\n".join(adeck_lines()) + "\n")

    counties = build.read_counties()
    tree = STRtree([county.geometry for county in counties])
    decision = build.choose_advisory(build.read_forecasts(atcf / "aal192020.dat.gz"), counties, tree)
    roster = [counties[index].fips for index, _ in build.county_features(decision, counties, tree)]
    assert "12033" in roster  # Escambia, which Sally's Alabama landfall hit after the old 96-hour window

    tracked_quiet, untracked = [fips for fips in roster if fips != "12033"][:2]
    records = [(fips, datetime(2020, 9, 1, 6, tzinfo=UTC), 3) for fips in roster if fips != untracked]
    records += [(fips, moment, 2) for fips in roster if fips not in (untracked, "12033")
                for moment in (datetime(2020, 8, 16, 6, tzinfo=UTC), datetime(2020, 9, 11, 6, tzinfo=UTC))]
    records.append((untracked, datetime(2019, 12, 1, 6, tzinfo=UTC), 3))  # coverage lapsed months before the storm
    for i in range(7 * 96):  # Escambia background: 15 customers in two of every three slots of the last week
        if i % 3:
            records.append(("12033", ISSUE - timedelta(days=7) + timedelta(minutes=15 * i), 15))
    records += [("12033", datetime(2020, 9, 13, 6, tzinfo=UTC), 900), *escambia_storm(),
                (untracked, datetime(2020, 9, 14, 0, tzinfo=UTC), 400)]
    write_outages(eaglei, records)
    (eaglei / "aux").mkdir()
    (eaglei / "aux" / "MCC.csv").write_text("County_FIPS,Customers\n12033,160000\n")

    patches = {"SEASONS": range(2020, 2021), "ATCF_DIRECTORIES": (atcf,), "EAGLEI": eaglei, "OUTPUTS": results}
    saved = {name: getattr(build, name) for name in patches}
    try:
        for name, value in patches.items():
            setattr(build, name, value)
        build.main()
    finally:
        for name, value in saved.items():
            setattr(build, name, value)
    with (results / "county_storm.csv").open() as stream:
        rows = {row["fips_code"]: row for row in csv.DictReader(stream)}
    return rows, tracked_quiet, untracked, eaglei


def test_escambia_label_uses_storm_anchored_window(built):
    rows, *_ = built
    escambia = rows["12033"]
    assert escambia["outage_window_rule"] == "exposure_plus_72h" and escambia["best_track_available"] == "1"
    assert escambia["outage_window_end_exclusive_utc"] > "2020-09-19T00:00:00Z"
    assert escambia["peak_customers_out"] == "200000" and escambia["feed_gap"] == ""
    assert escambia["first_peak_utc"] == "2020-09-16T12:00:00Z"
    assert escambia["background_peak_customers_out"] == "15"  # high quantile of 21 quiet days and 7 days at 15
    assert escambia["baseline_median_customers_out"] == "15"
    assert escambia["peak_excess_customers_out"] == "199985"
    assert escambia["missing_count_intervals"] == "1" and escambia["collection_gap_intervals"] == "0"
    assert escambia["county_tracked"] == "1" and escambia["recent_record_days"] == "8"
    assert escambia["customers_served"] == "160000" and escambia["customers_source"] == "eaglei_aux:MCC.csv"


def test_quiet_and_untracked_counties(built):
    rows, quiet, untracked, _ = built
    assert rows[quiet]["county_tracked"] == "1" and rows[quiet]["feed_gap"] == ""
    assert rows[quiet]["peak_customers_out"] == "0" and rows[quiet]["peak_excess_customers_out"] == "0"
    assert rows[untracked]["county_tracked"] == "0" and rows[untracked]["recent_record_days"] == "0"
    assert rows[untracked]["prior_record_days"] == "1"  # tracked last December, silent since
    assert rows[untracked]["peak_customers_out"] == "" and rows[untracked]["peak_excess_customers_out"] == ""
    assert rows[untracked]["reported_intervals"] == "1"  # still audited, but not labeled
    assert rows[quiet]["customers_source"].startswith("population_2010_x_")


def test_roster_is_written_for_the_extractor(built):
    rows, _, _, eaglei = built
    with (eaglei.parent / "results" / "roster.csv").open() as stream:
        roster = list(csv.DictReader(stream))
    assert {row["fips_code"] for row in roster} == set(rows)
    assert {row["decision_issued_utc"] for row in roster} == {"2020-09-12T03:00:00Z"}


def test_forecast_track_features_present_and_dead_features_removed(built):
    rows, *_ = built
    escambia = rows["12033"]
    assert "max_64kt_overlap_share" not in escambia and "initial_34kt_overlap_share" not in escambia
    assert float(escambia["fcst_closest_approach_km"]) < 60
    assert 48 <= float(escambia["fcst_closest_approach_hours"]) <= 96
    assert 40 <= float(escambia["fcst_vmax_at_closest_approach_kt"]) <= 75
    assert float(escambia["fcst_forward_speed_kmh"]) > 0
    assert all(float(row["fcst_closest_approach_km"]) >= 0 for row in rows.values())


def test_stale_extract_is_detected(built, monkeypatch):
    _, _, _, eaglei = built
    with gzip.open(eaglei / "county_day_2020.csv.gz", "rt") as stream:
        lines = stream.read().splitlines()
    lines.append("12033,2020-09-17,5,0,0,,")
    tampered = eaglei.parent / "tampered"
    tampered.mkdir(exist_ok=True)
    for path in eaglei.glob("*.gz"):
        (tampered / path.name).write_bytes(path.read_bytes())
    with gzip.open(tampered / "county_day_2020.csv.gz", "wt") as stream:
        stream.write("\n".join(lines) + "\n")
    monkeypatch.setattr(build, "SEASONS", range(2020, 2021))
    monkeypatch.setattr(build, "ATCF_DIRECTORIES", (eaglei.parent / "atcf",))
    monkeypatch.setattr(build, "EAGLEI", tampered)
    monkeypatch.setattr(build, "OUTPUTS", eaglei.parent / "tampered_results")
    with pytest.raises(ValueError, match="does not match the county-day summary"):
        build.main()
