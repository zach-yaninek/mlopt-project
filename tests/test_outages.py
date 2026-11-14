"""Outcome labels with absent slots as zero, the pre-storm baseline, and extract consistency."""

import gzip
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest

from storm_join import outages
from storm_join.outages import OutageWindow


HEADER = "fips_code,county,state,customers_out,run_start_time"
DAY_HEADER = "fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers"


def write_extract(directory, year, records):
    """Write an annual extract and a matching county-day summary from (fips, time, count) records."""
    lines = [HEADER] + [f"{fips},County,State,{count},{moment:%Y-%m-%d %H:%M:%S}" for fips, moment, count in records]
    with gzip.open(directory / f"eaglei_outages_{year}.csv.gz", "wt") as stream:
        stream.write("\n".join(lines) + "\n")
    per_day = Counter((fips, moment.date().isoformat()) for fips, moment, _ in records)
    with gzip.open(directory / f"county_day_{year}.csv.gz", "wt") as stream:
        stream.write(DAY_HEADER + "\n")
        for (fips, day), records_on_day in sorted(per_day.items()):
            stream.write(f"{fips},{day},{records_on_day},0,0,,\n")


ISSUE = datetime(2022, 9, 26, 3, tzinfo=UTC)


def quarter_hours(start, count, step=1):
    return [start + timedelta(minutes=15 * step * i) for i in range(count)]


@pytest.fixture
def extract(tmp_path):
    records = []
    # Lee: background of 20 customers in 75% of baseline slots, then a storm peak.
    for i, moment in enumerate(quarter_hours(ISSUE - timedelta(days=7), 7 * 96)):
        if i % 4:
            records.append(("12071", moment, 20))
    records += [("12071", ISSUE + timedelta(hours=40), 456_573), ("12071", ISSUE + timedelta(hours=41), 400_000)]
    # Collier: one blank count and one conflicting duplicate; otherwise absent (zero).
    records += [("12021", ISSUE + timedelta(hours=10), ""), ("12021", ISSUE + timedelta(hours=11), 50),
                ("12021", ISSUE + timedelta(hours=11), 60), ("12021", ISSUE + timedelta(hours=12), 30)]
    # Charlotte: a large outage from an earlier storm inside the baseline period.
    for moment in quarter_hours(ISSUE - timedelta(days=4), 3 * 96):
        records.append(("12015", moment, 5_000))
    records.sort(key=lambda record: record[1])
    write_extract(tmp_path, 2022, records)
    return tmp_path


def test_peak_counts_absent_slots_as_zero(extract):
    windows = [OutageWindow("AL092022", "12071", ISSUE, ISSUE + timedelta(hours=96)),
               OutageWindow("AL092022", "12087", ISSUE, ISSUE + timedelta(hours=96))]
    summary = outages.summarize_outages(extract, windows)
    lee, monroe = summary["AL092022", "12071"], summary["AL092022", "12087"]
    assert lee["peak_customers_out"] == 456_573
    assert lee["first_peak_utc"] == "2022-09-27T19:00:00Z"
    assert lee["baseline_customers_out"] == 20  # median of 75% twenties and 25% zeros
    assert lee["baseline_intervals"] == 7 * 96
    assert monroe["peak_customers_out"] == 0 and monroe["reported_intervals"] == 0
    assert monroe["absent_intervals"] == 384 and monroe["first_peak_utc"] == ""
    assert monroe["baseline_customers_out"] == 0


def test_blank_and_conflicting_slots_are_unknown(extract):
    windows = [OutageWindow("AL092022", "12021", ISSUE, ISSUE + timedelta(hours=96))]
    collier = outages.summarize_outages(extract, windows)["AL092022", "12021"]
    assert collier["missing_count_intervals"] == 1
    assert collier["conflicting_intervals"] == 1
    assert collier["peak_customers_out"] == 30


def test_baseline_skips_other_storm_windows(extract):
    earlier = OutageWindow("AL072022", "12015", ISSUE - timedelta(days=4), ISSUE - timedelta(days=1))
    current = OutageWindow("AL092022", "12015", ISSUE, ISSUE + timedelta(hours=96))
    summary = outages.summarize_outages(extract, [earlier, current])
    charlotte = summary["AL092022", "12015"]
    assert charlotte["baseline_customers_out"] == 0  # the 5,000-customer storm is skipped, not averaged in
    assert charlotte["baseline_skipped_storm_intervals"] == 3 * 96
    assert charlotte["baseline_intervals"] == 7 * 96


def test_baseline_requires_two_clean_days(extract):
    blocker = OutageWindow("AL072022", "12087", ISSUE - timedelta(days=28), ISSUE - timedelta(hours=24))
    current = OutageWindow("AL092022", "12087", ISSUE, ISSUE + timedelta(hours=96))
    summary = outages.summarize_outages(extract, [blocker, current])["AL092022", "12087"]
    assert summary["baseline_customers_out"] is None
    assert summary["baseline_intervals"] == 96


def test_extract_must_match_county_day_summary(extract):
    days = outages.read_county_days(extract, {"12071"}, [2022])
    windows = [OutageWindow("AL092022", "12071", ISSUE, ISSUE + timedelta(hours=96))]
    outages.summarize_outages(extract, windows, days)
    days["12071"][(ISSUE + timedelta(days=2)).date()] = 99
    with pytest.raises(ValueError, match="does not match the county-day summary"):
        outages.summarize_outages(extract, windows, days)


def test_prior_record_days(extract):
    days = outages.read_county_days(extract, {"12071", "12087"}, [2022])
    assert outages.prior_record_days(days, "12071", ISSUE) == 7
    assert outages.prior_record_days(days, "12087", ISSUE) == 0
