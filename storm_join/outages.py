"""Summarize reported EAGLE-I outages over county-by-storm UTC windows.

The 2015-2021 EAGLE-I files contain no explicit zero counts, and how often a
county appears tracks how many of its customers lost power. EAGLE-I therefore
writes a record when a county reports customers out, and an absent quarter
hour means that no outage was reported. For a county EAGLE-I tracks, an absent
slot counts as zero customers out. An explicitly blank count stays unknown,
and duplicate records that disagree invalidate their slot.

Each annual file is streamed once. Only the slots in requested outcome and
baseline windows are retained. The outcome is the peak over the window. The
baseline is the median of the 7 days of clean slots closest before the
decision, skipping time inside other storms' outcome windows for that county.
"""

import csv
import gzip
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


QUARTER_HOUR = timedelta(minutes=15)
DAY = timedelta(days=1)
ABSENT = -1
UNAVAILABLE = -2
CONFLICT = -3
MISSING_COUNTS = {b"", b"na", b"nan", b"null"}
BASELINE_LOOKBACK = timedelta(days=28)
BASELINE_SLOTS = 7 * 96
MIN_BASELINE_SLOTS = 2 * 96
FINAL_HOURS = timedelta(hours=6)
TRACKING_LOOKBACK_DAYS = 365


@dataclass(frozen=True)
class OutageWindow:
    """A half-open, quarter-hour-aligned outcome window for a county and storm."""

    storm_id: str
    fips_code: str
    start: datetime
    end: datetime

    def __post_init__(self):
        if len(self.fips_code) != 5 or not self.fips_code.isascii() or not self.fips_code.isdigit():
            raise ValueError(f"Invalid county FIPS: {self.fips_code!r}")
        for timestamp in (self.start, self.end):
            if timestamp.utcoffset() != timedelta(0) or timestamp.minute % 15 or timestamp.second or timestamp.microsecond:
                raise ValueError(f"Window boundary is not aligned to a UTC quarter-hour: {timestamp}")
        if self.end <= self.start:
            raise ValueError(f"Outage window ends before or at its start: {self}")


@dataclass
class _SlotCounts:
    """Track distinct slots and duplicate records over one half-open period."""

    start: datetime
    end: datetime
    counts: list[int] = field(init=False)
    duplicate_records: int = 0

    def __post_init__(self):
        self.counts = [ABSENT] * ((self.end - self.start) // QUARTER_HOUR)

    def add(self, timestamp, count):
        index = (timestamp - self.start) // QUARTER_HOUR
        previous = self.counts[index]
        if previous != ABSENT:
            self.duplicate_records += 1
        if previous in (ABSENT, UNAVAILABLE):
            self.counts[index] = count
        elif previous >= 0 and count >= 0 and previous != count:
            self.counts[index] = CONFLICT


def _round_half_up(value):
    return int(math.floor(value + 0.5))


def _outcome_summary(state):
    """Peak customers out with absent slots counted as zero."""
    counts = state.counts
    reported = [count for count in counts if count >= 0]
    absent = counts.count(ABSENT)
    unknown = counts.count(UNAVAILABLE) + counts.count(CONFLICT)
    values = reported + ([0] if absent else [])
    peak = max(values, default=None)
    first_peak, at_peak, final = "", 0, 0
    if peak is not None and peak > 0:
        first = state.start + QUARTER_HOUR * counts.index(peak)
        first_peak = first.strftime("%Y-%m-%dT%H:%M:%SZ")
        at_peak = counts.count(peak)
        final = int(first >= state.end - FINAL_HOURS)
    elif peak == 0:
        at_peak = absent + reported.count(0)
    return {
        "expected_intervals": len(counts),
        "reported_intervals": len(reported),
        "absent_intervals": absent,
        "reported_zero_intervals": reported.count(0),
        "missing_count_intervals": counts.count(UNAVAILABLE),
        "conflicting_intervals": counts.count(CONFLICT),
        "unknown_intervals": unknown,
        "duplicate_records": state.duplicate_records,
        "peak_customers_out": peak,
        "first_peak_utc": first_peak,
        "intervals_at_peak": at_peak,
        "peak_in_final_6h": final,
    }


def _baseline_summary(state, exclusions):
    """Median of up to 7 days of clean slots, newest first, outside other storms' windows."""
    values, skipped = [], 0
    for index in range(len(state.counts) - 1, -1, -1):
        moment = state.start + index * QUARTER_HOUR
        if any(start <= moment < end for start, end in exclusions):
            skipped += 1
            continue
        count = state.counts[index]
        if count == ABSENT:
            values.append(0)
        elif count >= 0:
            values.append(count)
        else:
            continue
        if len(values) == BASELINE_SLOTS:
            break
    baseline = _round_half_up(statistics.median(values)) if len(values) >= MIN_BASELINE_SLOTS else None
    return {
        "baseline_customers_out": baseline,
        "baseline_intervals": len(values),
        "baseline_skipped_storm_intervals": skipped,
        "baseline_duplicate_records": state.duplicate_records,
    }


def _count_or_unavailable(raw_count, path, fips, timestamp):
    """Parse nonnegative integral customer counts, including decimal encodings."""
    try:
        count = int(raw_count)
    except ValueError:
        token = raw_count.strip().lower()
        if token in MISSING_COUNTS:
            return UNAVAILABLE
        try:
            decimal = Decimal(token.decode("ascii"))
        except (InvalidOperation, UnicodeError):
            decimal = Decimal("NaN")
        if not decimal.is_finite() or decimal != decimal.to_integral_value():
            raise ValueError(f"Invalid outage count in {path.name} for {fips!r} at {timestamp}: {raw_count!r}")
        count = int(decimal)
    if count < 0:
        raise ValueError(f"Negative outage count in {path.name} for {fips!r} at {timestamp}: {count}")
    return count


def annual_path(eaglei_dir, year):
    """Prefer the compact gzip extract, then a raw annual CSV."""
    for name in (f"eaglei_outages_{year}.csv.gz", f"eaglei_outages_{year}.csv"):
        path = Path(eaglei_dir) / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No EAGLE-I file for {year} in {eaglei_dir}; run storm_join/extract_inputs.py")


def _open(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb", buffering=1024 * 1024)


def _scan_year(path, by_day, tallies):
    """Read the documented annual formats without parsing irrelevant county names."""
    selected_fips = {fips for counties in by_day.values() for fips in counties}
    with _open(path) as stream:
        header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        if (header[:3] != ["fips_code", "county", "state"]
                or header[3:4] not in (["customers_out"], ["sum"])
                or header[4:] not in (["run_start_time"], ["run_start_time", "total_customers"])):
            raise ValueError(f"Unrecognized EAGLE-I header in {path.name}: {header}")
        tail_fields = len(header) - 3
        for line in stream:
            fips = line[:5]
            if fips not in selected_fips or line[5:6] != b",":
                continue
            # Split from the right so commas in quoted county names stay intact.
            fields = line.rsplit(b",", tail_fields)
            raw_timestamp = fields[2].strip()
            day = raw_timestamp[:10]
            states = by_day.get(day, {}).get(fips)
            if not states:
                continue
            tallies[fips, day] += 1
            timestamp = datetime.fromisoformat(raw_timestamp.decode("ascii")).replace(tzinfo=UTC)
            if timestamp.minute % 15 or timestamp.second or timestamp.microsecond:
                raise ValueError(f"Invalid outage timestamp in {path.name} for {fips!r}: {timestamp}")
            count = _count_or_unavailable(fields[1], path, fips, timestamp)
            for state in states:
                if state.start <= timestamp < state.end:
                    state.add(timestamp, count)


def read_county_days(eaglei_dir, fips_codes, years):
    """Load nationwide county-day record counts for the requested counties.

    Returns ``{fips: {date: records}}`` from the extract's county_day files.
    """
    wanted = {fips.encode("ascii") for fips in fips_codes}
    days = defaultdict(dict)
    for year in years:
        path = Path(eaglei_dir) / f"county_day_{year}.csv.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in {eaglei_dir}; run storm_join/extract_inputs.py")
        with gzip.open(path, "rb") as stream:
            if stream.readline().strip() != (b"fips_code,date,records,zero_records,blank_records,"
                                             b"max_customers_out,max_total_customers"):
                raise ValueError(f"Unrecognized header in {path.name}")
            for line in stream:
                fips = line[:5]
                if fips in wanted:
                    fields = line.split(b",", 3)
                    days[fips.decode()][date.fromisoformat(fields[1].decode())] = int(fields[2])
    return days


def prior_record_days(county_days, fips_code, issue):
    """Count days with any EAGLE-I record in the 365 days before the decision date."""
    first = issue.date() - timedelta(days=TRACKING_LOOKBACK_DAYS)
    return sum(1 for day in county_days.get(fips_code, {}) if first <= day < issue.date())


def summarize_outages(eaglei_dir: Path, windows: Iterable[OutageWindow], county_days=None) -> dict[tuple[str, str], dict]:
    """Return outcome and baseline summaries keyed by ``(storm_id, fips_code)``.

    Exact duplicate records contribute one interval. If counts disagree for a
    slot, the slot is excluded from the peak and the baseline and tracked as a
    conflict. A reported count supersedes a duplicate record with a blank
    count. When ``county_days`` is given, every requested county-day must
    contain exactly the records the nationwide summary reports, which guards
    against an extract built for a different roster.
    """
    windows = list(windows)
    by_year = defaultdict(dict)
    outcomes, baselines = {}, {}
    by_county = defaultdict(list)
    for window in windows:
        key = (window.storm_id, window.fips_code)
        if key in outcomes:
            raise ValueError(f"Duplicate outage window for storm {window.storm_id} and county {window.fips_code}")
        outcomes[key] = _SlotCounts(window.start, window.end)
        baselines[key] = _SlotCounts(window.start - BASELINE_LOOKBACK, window.start)
        by_county[window.fips_code].append(window)
        fips = window.fips_code.encode("ascii")
        for state in (outcomes[key], baselines[key]):
            day = state.start.replace(hour=0, minute=0)
            while day < state.end:
                counties = by_year[day.year].setdefault(day.strftime("%Y-%m-%d").encode("ascii"), {})
                counties.setdefault(fips, []).append(state)
                day += DAY

    tallies = defaultdict(int)
    for year, by_day in sorted(by_year.items()):
        _scan_year(annual_path(eaglei_dir, year), by_day, tallies)

    if county_days is not None:
        mismatches = []
        for year, by_day in by_year.items():
            for day, counties in by_day.items():
                for fips in counties:
                    expected = county_days.get(fips.decode(), {}).get(date.fromisoformat(day.decode()), 0)
                    if tallies.get((fips, day), 0) != expected:
                        mismatches.append((fips.decode(), day.decode(), tallies.get((fips, day), 0), expected))
        if mismatches:
            raise ValueError(
                f"The outage extract does not match the county-day summary for {len(mismatches)} county-days, "
                f"for example {sorted(mismatches)[:5]} (fips, day, extract rows, summary records). "
                "Rerun storm_join/extract_inputs.py with the current roster."
            )

    summaries = {}
    for key, outcome in outcomes.items():
        storm_id, fips_code = key
        exclusions = [(other.start, other.end) for other in by_county[fips_code] if other.storm_id != storm_id]
        summaries[key] = {**_outcome_summary(outcome), **_baseline_summary(baselines[key], exclusions)}
    return summaries
