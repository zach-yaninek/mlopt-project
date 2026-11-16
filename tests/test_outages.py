"""Outcome labels with absent slots as zero, feed gaps, the background peak, and extract consistency."""

import gzip
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest

from storm_join import outages
from storm_join.outages import OutageWindow


HEADER = "fips_code,county,state,customers_out,run_start_time"
DAY_HEADER = "fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers"
ISSUE = datetime(2022, 9, 26, 3, tzinfo=UTC)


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


def quarter_hours(start, count, step=1):
    return [start + timedelta(minutes=15 * step * i) for i in range(count)]


def window(fips, hours=96, storm="AL092022", start=ISSUE):
    return OutageWindow(storm, fips, start, start + timedelta(hours=hours))


def every(fips, days, count=3):
    """One record every ``days`` days back from a day before the decision: a quiet but healthy county."""
    return [(fips, ISSUE - timedelta(days=1 + days * i), count) for i in range(int(27 // days) + 1)]


def storm_profile(fips, peak=456_573):
    """Records every quarter hour from +30 h to +90 h: a rise to the peak at +40 h, then restoration."""
    records = []
    for moment in quarter_hours(ISSUE + timedelta(hours=30), 60 * 4):
        hours = (moment - ISSUE).total_seconds() / 3600
        count = 1_000 + (peak - 1_000) * (hours - 30) / 10 if hours <= 40 else peak * (90 - hours) / 51 + 20
        records.append((fips, moment, int(count)))
    return records


@pytest.fixture
def extract(tmp_path):
    records = []
    # Lee: background of 20 customers in 75% of the last week's slots, then a storm with gradual restoration.
    for i, moment in enumerate(quarter_hours(ISSUE - timedelta(days=7), 7 * 96)):
        if i % 4:
            records.append(("12071", moment, 20))
    records += storm_profile("12071")
    # Collier: one blank count and one conflicting duplicate; otherwise absent (zero). Quiet for days at a time.
    records += [("12021", ISSUE + timedelta(hours=10), ""), ("12021", ISSUE + timedelta(hours=11), 50),
                ("12021", ISSUE + timedelta(hours=11), 60), ("12021", ISSUE + timedelta(hours=12), 30),
                *every("12021", 5)]
    # Polk: quiet for six days at a time, and quiet through the storm: a genuine zero.
    records += every("12105", 6)
    # Charlotte: a large outage from an earlier storm inside the background period.
    for moment in quarter_hours(ISSUE - timedelta(days=4), 3 * 96):
        records.append(("12015", moment, 5_000))
    # Hendry: reports in every slot before the decision, then nothing at all.
    for moment in quarter_hours(ISSUE - timedelta(days=28), 28 * 96):
        records.append(("12051", moment, 12))
    # Glades: reports every slot, ramps to 4,960 at +20 h, then its feed goes silent for the rest of the window.
    for moment in quarter_hours(ISSUE - timedelta(days=28), 28 * 96 + 20 * 4 + 1):
        hours = (moment - ISSUE).total_seconds() / 3600
        records.append(("12043", moment, 30 if hours < 0 else int(30 + 4_930 * hours / 20)))
    # Okeechobee: a long quiet history, but 2,500 customers out vanish behind a blank slot for the rest of the window.
    records += [("12093", ISSUE + timedelta(hours=10), 2_500), ("12093", ISSUE + timedelta(hours=10, minutes=15), "")]
    # Highlands: quiet for six days at a time, and a 400-customer outage restored at once; plausible.
    records += [("12055", ISSUE + timedelta(hours=10), 400), *every("12055", 6)]
    # Broward: steady reporting, but 23 hours of blank counts in the middle of the storm.
    for moment in quarter_hours(ISSUE - timedelta(days=28), 28 * 96 + 384):
        hours = (moment - ISSUE).total_seconds() / 3600
        records.append(("12011", moment, "" if 28 <= hours < 51 else (40 if hours < 28 else 60)))
    # Sarasota: explicit zeros in every slot for 28 days, then one count of 30 and silence.
    records += [("12115", moment, 0) for moment in quarter_hours(ISSUE - timedelta(days=28), 28 * 96)]
    records.append(("12115", ISSUE, 30))
    # Manatee: reports every slot until its feed stops six days before the decision.
    records += [("12081", moment, 25) for moment in quarter_hours(ISSUE - timedelta(days=28), 22 * 96)]
    # DeSoto: only blank counts in the window.
    records += [("12027", moment, "") for moment in quarter_hours(ISSUE + timedelta(hours=20), 8)]
    # Hardee: blank counts over 40% of the window around a small reported count.
    records += [("12049", moment, "") for moment in quarter_hours(ISSUE, 160)]
    records += [("12049", ISSUE + timedelta(hours=50), 75)]
    records.sort(key=lambda record: record[1])
    write_extract(tmp_path, 2022, records)
    return tmp_path


def test_peak_counts_absent_slots_as_zero(extract):
    summary = outages.summarize_outages(extract, [window("12071"), window("12105"), window("12087")])
    lee, polk, monroe = (summary["AL092022", code] for code in ("12071", "12105", "12087"))
    assert lee["peak_customers_out"] == 456_573 and lee["feed_gap"] == ""
    assert lee["first_peak_utc"] == "2022-09-27T19:00:00Z"
    assert lee["baseline_median_customers_out"] == 20  # median of 75% twenties and 25% zeros
    assert lee["background_peak_customers_out"] == 20  # 0.84 quantile of 21 zero days and 7 twenty days
    assert lee["baseline_days"] == 28 and lee["baseline_reported_intervals"] == 7 * 72
    assert polk["peak_customers_out"] == 0 and polk["reported_intervals"] == 0 and polk["feed_gap"] == ""
    assert polk["absent_intervals"] == 384 and polk["first_peak_utc"] == ""
    # Five days with a 3-customer record among 28: the 0.84 quantile interpolates to 2.
    assert polk["background_peak_customers_out"] == 2 and polk["baseline_longest_absent_run_hours"] == 6 * 24 - 0.25
    # Monroe has no record in 32 days, so no quiet spell shows that its silence is ordinary.
    assert monroe["feed_gap"] == "no_window_records" and monroe["peak_customers_out"] is None


def test_blank_and_conflicting_slots_are_unknown(extract):
    collier = outages.summarize_outages(extract, [window("12021")])["AL092022", "12021"]
    assert collier["missing_count_intervals"] == 1
    assert collier["conflicting_intervals"] == 1
    assert collier["unknown_intervals"] == 2
    assert collier["peak_customers_out"] == 30 and collier["feed_gap"] == ""


def test_background_skips_other_storm_windows(extract):
    earlier = OutageWindow("AL072022", "12015", ISSUE - timedelta(days=4), ISSUE - timedelta(days=1))
    summary = outages.summarize_outages(extract, [earlier, window("12015")])
    charlotte = summary["AL092022", "12015"]
    assert charlotte["background_peak_customers_out"] == 0  # the 5,000-customer storm is skipped, not counted
    assert charlotte["baseline_skipped_intervals"] == 3 * 96
    assert charlotte["baseline_days"] == 25


def test_background_skips_exposure_periods_passed_in(extract):
    period = [(ISSUE - timedelta(days=4), ISSUE - timedelta(days=1))]
    charlotte = outages.summarize_outages(extract, [window("12015")], exclusions={("AL092022", "12015"): period})
    assert charlotte["AL092022", "12015"]["background_peak_customers_out"] == 0
    unexcluded = outages.summarize_outages(extract, [window("12015")])["AL092022", "12015"]
    assert unexcluded["baseline_days"] == 28 and unexcluded["baseline_median_customers_out"] == 0


def test_storm_window_ending_before_the_background_changes_nothing(extract):
    """Regression: a period ending before the 28-day background once deleted most of it."""
    alone = outages.summarize_outages(extract, [window("12071")])["AL092022", "12071"]
    for days in (29, 40, 55):
        earlier = OutageWindow("AL012022", "12071", ISSUE - timedelta(days=days + 4), ISSUE - timedelta(days=days))
        both = outages.summarize_outages(extract, [earlier, window("12071")])["AL092022", "12071"]
        for key in ("background_peak_customers_out", "baseline_days", "baseline_reported_intervals",
                    "baseline_longest_absent_run_hours", "feed_gap", "peak_customers_out"):
            assert both[key] == alone[key], (days, key)


def test_background_requires_seven_clean_days(extract):
    blocker = OutageWindow("AL072022", "12087", ISSUE - timedelta(days=28), ISSUE - timedelta(hours=24))
    summary = outages.summarize_outages(extract, [blocker, window("12087")])["AL092022", "12087"]
    assert summary["background_peak_customers_out"] is None and summary["baseline_days"] == 1
    assert summary["baseline_median_customers_out"] is None


def test_background_grows_with_window_length(tmp_path):
    # Daily maxima 10, 20, ..., 280 over the 28 days before the decision.
    records = [("12086", ISSUE - timedelta(days=day + 1) + timedelta(hours=12), 10 * (28 - day)) for day in range(28)]
    records.sort(key=lambda record: record[1])
    write_extract(tmp_path, 2022, records)
    short = outages.summarize_outages(tmp_path, [window("12086", 96)])["AL092022", "12086"]
    long = outages.summarize_outages(tmp_path, [window("12086", 240)])["AL092022", "12086"]
    # 0.5 ** (1 / 4) = 0.841 and 0.5 ** (1 / 10) = 0.933 of the way through the 28 sorted maxima.
    assert short["background_peak_customers_out"] == 237 and long["background_peak_customers_out"] == 262


def test_feed_gaps_withhold_the_outcome(extract):
    fips = ("12051", "12043", "12027", "12049", "12093", "12055", "12011", "12115", "12081")
    summary = outages.summarize_outages(extract, [window(code) for code in fips])
    hendry, glades, desoto, hardee, okeechobee, highlands, broward, sarasota, manatee = (
        summary["AL092022", code] for code in fips)
    assert hendry["feed_gap"] == "no_window_records" and hendry["peak_customers_out"] is None
    assert hendry["baseline_longest_absent_run_hours"] == 0 and hendry["longest_absent_run_hours"] == 96
    assert glades["feed_gap"] == "absent_run_after_outage" and glades["max_reported_customers_out"] == 4_960
    assert desoto["feed_gap"] == "unknown_counts_only" and desoto["peak_customers_out"] is None
    assert hardee["feed_gap"] == "unknown_share" and hardee["max_reported_customers_out"] == 75
    assert okeechobee["feed_gap"] == "absent_run_after_outage"
    assert highlands["feed_gap"] == "" and highlands["peak_customers_out"] == 400
    assert broward["feed_gap"] == "unknown_run_during_outage" and broward["unknown_intervals"] == 92
    assert sarasota["feed_gap"] == "silent_until_window_end" and sarasota["baseline_longest_absent_run_hours"] == 0
    assert manatee["feed_gap"] == "no_window_records"  # silent since six days before the decision


def test_collection_gaps_join_a_silence_instead_of_splitting_it(tmp_path):
    records = []
    for i in range(12):  # Quiet spells just under 60 hours, the last ending 4 hours before the decision.
        records.append(("12086", ISSUE - timedelta(hours=4 + 60 * i), 5))
    for moment in quarter_hours(ISSUE - timedelta(days=28), 28 * 96 + 30 * 4 + 1):
        records.append(("12099", moment, 6_000))  # Busy until +30 h, then silent.
    records.sort(key=lambda record: record[1])
    write_extract(tmp_path, 2022, records)
    start, end = outages.slot_number(ISSUE - timedelta(days=40)), outages.slot_number(ISSUE + timedelta(days=5))
    coverage = {slot: 1_000 for slot in range(start, end)}
    coverage[outages.slot_number(ISSUE + timedelta(hours=48))] = 0
    coverage[outages.slot_number(ISSUE + timedelta(hours=30, minutes=15))] = 0
    coverage[outages.slot_number(ISSUE + timedelta(hours=30, minutes=30))] = 0
    summary = outages.summarize_outages(tmp_path, [window("12086"), window("12099")], coverage=coverage)
    quiet, busy = summary["AL092022", "12086"], summary["AL092022", "12099"]
    assert quiet["collection_gap_intervals"] == 3 and quiet["feed_gap"] == "no_window_records"
    assert busy["feed_gap"] == "absent_run_after_outage"


def test_multi_day_partial_collapse_is_a_collection_gap(extract):
    start, end = outages.slot_number(ISSUE - timedelta(days=40)), outages.slot_number(ISSUE + timedelta(days=5))
    coverage = {slot: 1_000 for slot in range(start, end)}
    collapse = range(outages.slot_number(ISSUE + timedelta(hours=10)), outages.slot_number(ISSUE + timedelta(hours=46)))
    coverage.update({slot: 100 for slot in collapse})
    hendry = outages.summarize_outages(extract, [window("12051")], coverage=coverage)["AL092022", "12051"]
    assert hendry["collection_gap_intervals"] == 36 * 4 and hendry["feed_gap"] == "unknown_share"


def test_collection_gaps_and_data_end_are_unknown(extract):
    # Nationwide coverage: steady reporting until +60 h, then nothing (the data ends).
    start = outages.slot_number(ISSUE - timedelta(days=30))
    end = outages.slot_number(ISSUE + timedelta(hours=60))
    coverage = {slot: 1_000 for slot in range(start, end)}
    coverage[outages.slot_number(ISSUE + timedelta(hours=5))] = 50  # a partial collapse of reporting
    summary = outages.summarize_outages(extract, [window("12087")], coverage=coverage)["AL092022", "12087"]
    assert summary["collection_gap_intervals"] == 36 * 4 + 1
    assert summary["absent_intervals"] == 384 - 145
    assert summary["feed_gap"] == "unknown_share" and summary["peak_customers_out"] is None
    lee = outages.summarize_outages(extract, [window("12071", 72)], coverage=coverage)["AL092022", "12071"]
    assert lee["collection_gap_intervals"] == 1  # reported slots after the data end stay reported
    assert lee["peak_customers_out"] == 456_573


def test_records_filed_with_the_neighboring_year_still_count(tmp_path):
    issue = datetime(2022, 12, 29, 3, tzinfo=UTC)
    write_extract(tmp_path, 2022, [("12086", issue - timedelta(days=2), 10)])
    write_extract(tmp_path, 2023, [("12086", datetime(2022, 12, 31, 23, 45, tzinfo=UTC), 9_000),
                                   ("12086", datetime(2023, 1, 1, 0, 0, tzinfo=UTC), 8_000)])
    days = outages.read_county_days(tmp_path, {"12086"}, [2022, 2023])
    assert days["12086"][datetime(2022, 12, 31).date()] == 1
    summary = outages.summarize_outages(tmp_path, [window("12086", 96, "AL302022", issue)], days)
    assert summary["AL302022", "12086"]["max_reported_customers_out"] == 9_000


def test_county_day_maxima_keep_the_larger_known_value(tmp_path):
    header = "fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers\n"
    files = {2022: ["12086,2022-12-30,4,0,0,250,", "12086,2022-12-31,2,0,2,,", "12087,2022-12-31,1,0,0,9,"],
             2023: ["12086,2022-12-31,1,0,0,7,", "12086,2023-01-01,3,1,0,0,"]}
    for year, lines in files.items():
        with gzip.open(tmp_path / f"county_day_{year}.csv.gz", "wt") as stream:
            stream.write(header + "\n".join(lines) + "\n")
    maxima = outages.read_county_day_maxima(tmp_path, {"12086"}, [2022, 2023])
    day = datetime(2022, 12, 31).date()
    assert set(maxima) == {"12086"}
    assert maxima["12086"][day] == 7  # a blank-only day in one file takes the other file's known count
    assert maxima["12086"][day - timedelta(days=1)] == 250 and maxima["12086"][day + timedelta(days=1)] == 0


def test_invalid_counts_and_off_grid_records_are_unknown(tmp_path):
    lines = [HEADER, *(f"12086,County,State,4,{ISSUE - timedelta(days=2 + 5 * i):%Y-%m-%d %H:%M:%S}" for i in range(5)),
             "12086,County,State,-3,2022-09-26 05:00:00", "12086,County,State,None,2022-09-26 05:15:00",
             "12086,County,State,40,2022-09-26 05:37:00", "12086,County,State,12.0,2022-09-26 06:00:00"]
    lines[1:6] = sorted(lines[1:6], key=lambda line: line[-19:])
    with gzip.open(tmp_path / "eaglei_outages_2022.csv.gz", "wt") as stream:
        stream.write("\n".join(lines) + "\n")
    summary = outages.summarize_outages(tmp_path, [window("12086")])["AL092022", "12086"]
    assert summary["missing_count_intervals"] == 3 and summary["reported_intervals"] == 1
    assert summary["feed_gap"] == "" and summary["peak_customers_out"] == 12


def test_extract_must_match_county_day_summary(extract):
    days = outages.read_county_days(extract, {"12071"}, [2022])
    windows = [window("12071")]
    outages.summarize_outages(extract, windows, days)
    days["12071"][(ISSUE + timedelta(days=2)).date()] = 99
    with pytest.raises(ValueError, match="does not match the county-day summary"):
        outages.summarize_outages(extract, windows, days)


def test_prior_record_days(extract):
    days = outages.read_county_days(extract, {"12071", "12087", "12051"}, [2022])
    assert outages.prior_record_days(days, "12071", ISSUE) == 7
    assert outages.prior_record_days(days, "12087", ISSUE) == 0
    assert outages.prior_record_days(days, "12051", ISSUE, outages.RECENT_LOOKBACK_DAYS) == 28


def outage_with_blank_run(fips, blank_start, blank_hours, tail=3, peak=5_000):
    """A 5,000-customer outage peaking at +10 h and restored to a few customers by +30 h, with blank counts."""
    records = every(fips, 2)
    for moment in quarter_hours(ISSUE, 96 * 4):
        hours = (moment - ISSUE).total_seconds() / 3600
        if blank_start <= hours < blank_start + blank_hours:
            count = ""
        elif hours < 10:
            count = int(100 + (peak - 100) * hours / 10)
        elif hours < 30:
            count = int(peak - (peak - tail) * (hours - 10) / 20)
        else:
            count = tail
        records.append((fips, moment, count))
    return sorted(records, key=lambda record: record[1])


@pytest.mark.parametrize("blank_start, blank_hours, feed_gap, censored, peak", [
    (40, 12, "", 0, 5_000),  # half a day of blank counts after restoration: the peak cannot hide there
    (40, 23.75, "", 0, 5_000),
    (40, 24, "unknown_run_during_outage", 0, None),  # a day or more could hold a whole new outage
    (8, 6.5, "", 1, 3_897),  # blank near the height for 6-12 hours: the largest count is a lower bound
    (5, 12, "unknown_run_during_outage", 0, None),  # blank near the height for 12 hours
    (8, 5.75, "", 0, 4_063),  # under 6 hours never counts, even when it covers the peak at +10 h
])
def test_unknown_runs_withhold_or_censor_only_where_they_could_hide_the_peak(tmp_path, blank_start, blank_hours,
                                                                             feed_gap, censored, peak):
    write_extract(tmp_path, 2022, outage_with_blank_run("12086", blank_start, blank_hours))
    summary = outages.summarize_outages(tmp_path, [window("12086")])["AL092022", "12086"]
    assert summary["feed_gap"] == feed_gap and summary["peak_censored"] == censored
    assert summary["missing_count_intervals"] == int(blank_hours * 4)
    assert summary["peak_customers_out"] == peak


def test_an_unknown_run_bordered_by_the_background_counts_its_border(tmp_path):
    records = [("12086", moment, 800) for moment in quarter_hours(ISSUE - timedelta(days=3), 3 * 96)]
    records += [("12086", moment, "") for moment in quarter_hours(ISSUE, 8 * 4)]  # blank from issue
    records += [("12086", moment, 300) for moment in quarter_hours(ISSUE + timedelta(hours=8), 88 * 4)]
    write_extract(tmp_path, 2022, records)
    summary = outages.summarize_outages(tmp_path, [window("12086")])["AL092022", "12086"]
    # 800 out just before issue and at most 300 after: even 8 hours could hide a peak far above the label.
    assert summary["feed_gap"] == "unknown_run_during_outage" and summary["peak_censored"] == 0


def test_window_series_reads_the_raw_states(tmp_path):
    write_extract(tmp_path, 2022, outage_with_blank_run("12086", 40, 2))
    series = outages.window_series(tmp_path, [window("12086")])["AL092022", "12086"]
    assert len(series) == 96 * 4 and series[40] == 5_000
    assert series[160:168] == [outages.UNAVAILABLE] * 8 and series[168] == 3


def test_a_day_long_unknown_run_withholds_even_between_zero_counts(tmp_path):
    records = every("12086", 2)
    for moment in quarter_hours(ISSUE, 240 * 4):
        hours = (moment - ISSUE).total_seconds() / 3600
        if 40 <= hours < 41 or 65.25 <= hours < 66.25:
            continue  # absent hours around the blanks: zero for a tracked county
        records.append(("12086", moment, "" if 41 <= hours < 65.25 else (50 if hours == 5 else 2)))
    write_extract(tmp_path, 2022, sorted(records, key=lambda record: record[1]))
    summary = outages.summarize_outages(tmp_path, [window("12086", 240)])["AL092022", "12086"]
    assert summary["missing_count_intervals"] == 97 and summary["feed_gap"] == "unknown_run_during_outage"


def test_one_surviving_count_does_not_split_an_unknown_run(tmp_path):
    records = [(fips, moment, count) for fips, moment, count in outage_with_blank_run("12086", 4, 23.75)
               if moment != ISSUE + timedelta(hours=15, minutes=45)]
    records.append(("12086", ISSUE + timedelta(hours=15, minutes=45), 3_563))
    write_extract(tmp_path, 2022, sorted(records, key=lambda record: record[1]))
    summary = outages.summarize_outages(tmp_path, [window("12086")])["AL092022", "12086"]
    # Two 11.75-hour runs around one count are one 23.75-hour run near the peak: withheld, not censored.
    assert summary["feed_gap"] == "unknown_run_during_outage" and summary["peak_censored"] == 0


def test_half_a_day_next_to_a_tenth_of_the_peak_withholds(tmp_path):
    write_extract(tmp_path, 2022, outage_with_blank_run("12086", 22, 14))  # borders 2,064 and 3 against 5,000
    summary = outages.summarize_outages(tmp_path, [window("12086")])["AL092022", "12086"]
    assert summary["feed_gap"] == "unknown_run_during_outage"


def test_scattered_blank_slots_do_not_add_up_to_a_long_run(tmp_path):
    records = every("12086", 2)
    for i, moment in enumerate(quarter_hours(ISSUE, 96 * 4)):
        hours = (moment - ISSUE).total_seconds() / 3600
        blank = 24 <= hours < 84 and i % 8 == 0  # one blank quarter hour every 2 hours for 2.5 days
        records.append(("12086", moment, "" if blank else (900 if 30 <= hours < 31 else 50)))
    write_extract(tmp_path, 2022, sorted(records, key=lambda record: record[1]))
    summary = outages.summarize_outages(tmp_path, [window("12086")])["AL092022", "12086"]
    assert summary["missing_count_intervals"] == 30  # 7.5 hours of blanks, spread over 60 hours
    assert summary["feed_gap"] == "" and summary["peak_censored"] == 0 and summary["peak_customers_out"] == 900
