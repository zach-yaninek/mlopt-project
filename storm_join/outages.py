"""Summarize reported EAGLE-I outages over county-by-storm UTC windows.

Each required annual CSV is streamed once. Only the quarter-hour slots in
requested windows are retained, with unavailable intervals distinct from
explicitly reported zero outages.
"""

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


QUARTER_HOUR = timedelta(minutes=15)
DAY = timedelta(days=1)
ABSENT = -1
UNAVAILABLE = -2
CONFLICT = -3
MISSING_COUNTS = {b"", b"na", b"nan", b"null"}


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
class _WindowCounts:
    """Track distinct slots and duplicate records for one outcome window."""

    window: OutageWindow
    counts: list[int] = field(init=False)
    duplicate_records: int = 0

    def __post_init__(self):
        self.counts = [ABSENT] * ((self.window.end - self.window.start) // QUARTER_HOUR)

    def add(self, timestamp, count):
        index = (timestamp - self.window.start) // QUARTER_HOUR
        previous = self.counts[index]
        if previous != ABSENT:
            self.duplicate_records += 1
        if previous in (ABSENT, UNAVAILABLE):
            self.counts[index] = count
        elif previous >= 0 and count >= 0 and previous != count:
            self.counts[index] = CONFLICT

    def summarize(self):
        reported = [count for count in self.counts if count >= 0]
        peak = max(reported, default=None)
        first_peak = ""
        if peak is not None:
            first_peak = self.window.start + QUARTER_HOUR * self.counts.index(peak)
            first_peak = first_peak.strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "expected_intervals": len(self.counts),
            "observed_intervals": len(reported),
            "reported_zero_intervals": reported.count(0),
            "missing_count_intervals": self.counts.count(UNAVAILABLE),
            "conflicting_intervals": self.counts.count(CONFLICT),
            "duplicate_records": self.duplicate_records,
            "peak_customers_out": peak,
            "first_peak_utc": first_peak,
            "intervals_at_peak": reported.count(peak),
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


def _scan_year(path, by_day):
    """Read the documented annual formats without parsing irrelevant county names."""
    selected_fips = {fips for counties in by_day.values() for fips in counties}
    with path.open("rb", buffering=1024 * 1024) as stream:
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
            raw_timestamp = fields[2]
            states = by_day.get(raw_timestamp[:10], {}).get(fips)
            if not states:
                continue
            timestamp = datetime.fromisoformat(raw_timestamp.strip().decode("ascii")).replace(tzinfo=UTC)
            if timestamp.minute % 15 or timestamp.second or timestamp.microsecond:
                raise ValueError(f"Invalid outage timestamp in {path.name} for {fips!r}: {timestamp}")
            count = _count_or_unavailable(fields[1], path, fips, timestamp)
            for state in states:
                if state.window.start <= timestamp < state.window.end:
                    state.add(timestamp, count)


def summarize_outages(outage_dir: Path, windows: Iterable[OutageWindow]) -> dict[tuple[str, str], dict]:
    """Return outcome summaries keyed by ``(storm_id, fips_code)``.

    Exact duplicate records contribute one interval. If counts disagree for a
    slot, the slot is excluded from the peak and tracked as a conflict. A
    reported count supersedes a duplicate record with a blank count.
    """
    by_year = defaultdict(dict)
    summaries = {}
    for window in windows:
        key = (window.storm_id, window.fips_code)
        if key in summaries:
            raise ValueError(f"Duplicate outage window for storm {window.storm_id} and county {window.fips_code}")
        state = summaries[key] = _WindowCounts(window)
        fips = window.fips_code.encode("ascii")
        day = window.start.replace(hour=0, minute=0)
        while day < window.end:
            counties = by_year[day.year].setdefault(day.strftime("%Y-%m-%d").encode("ascii"), {})
            counties.setdefault(fips, []).append(state)
            day += DAY

    for year, by_day in sorted(by_year.items()):
        _scan_year(Path(outage_dir) / f"eaglei_outages_{year}.csv", by_day)
    return {key: state.summarize() for key, state in summaries.items()}
