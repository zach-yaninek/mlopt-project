"""Summarize reported EAGLE-I outages over county-by-storm UTC windows.

The 2015-2021 EAGLE-I files contain no explicit zero counts, and how often a
county appears tracks how many of its customers lost power. EAGLE-I therefore
writes a record when a county reports customers out, and an absent quarter
hour means that no outage was reported. For a county EAGLE-I tracks, an absent
slot counts as zero customers out, unless reporting collapsed nationwide in
that quarter hour, which marks a collection gap or the end of the data. Blank
or invalid counts, records off the quarter-hour grid, and duplicate records
that disagree make their slot unknown.

A county's own feed can fail too. A silent spell is a run of absent slots,
joined across nationwide collection gaps; its length counts the absent slots,
including any part before the decision. The outcome is withheld, with the
reason in ``feed_gap``, when:

- unknown slots exceed a quarter of the window (``unknown_share``);
- no record reports a positive count but some counts are blank or conflicting
  (``unknown_counts_only``);
- unknown slots run where they could hide much of the peak: for a day or
  more, for 12 hours or more next to a count of at least a tenth of the
  window's largest reported count, or next to a count above all of them
  (``unknown_run_during_outage``). Known stretches of up to 2 hours do not
  split a run when shorter than the unknown time on both sides;
- the window has no records at all and its silence outlasts every quiet spell
  that ended in the 28 days before it (``no_window_records``);
- a silence of at least 12 hours inside the window starts right after a
  reported count, skipping unknown slots, of at least 1,000 customers out, or
  of at least 100 if the feed later returns and the silence outlasts every
  earlier quiet spell (``absent_run_after_outage``);
- the window ends in a silence of at least 12 hours that outlasts every
  earlier quiet spell (``silent_until_window_end``).

A run of 6 to 12 hours next to a count at least half the window's largest
keeps that largest count as a lower-bound label and sets ``peak_censored``.

Restoration takes counts down gradually, so a large count that vanishes at once
means the feed stopped, and a busy county that falls silent for longer than
ever before has more likely lost its feed than all its outages.

The background peak is what the county's ordinary outages reach over a period
as long as the window. Each of the 28 days before the decision gives a daily
maximum. Treating them as independent draws, the median of the largest of D
draws is the 0.5^(1/D) quantile of the daily maxima, where D is the window
length in days. Days skip time inside other storms' outcome windows and
best-track exposure periods for the county; the build extends each exposure
period until the county's outages are back within their pre-storm range.

Each extract file is streamed once. Records are routed by their own
timestamps, so a record filed with the neighboring year still counts.
"""

import csv
import gzip
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Iterable

import numpy as np

from .extract_inputs import COVERAGE_HEADER, DAY_HEADER, INVALID, check_header, parse_count, quarter_hour


QUARTER_HOUR = timedelta(minutes=15)
SLOT_SECONDS = 900
SLOTS_PER_DAY = 96
DAY = timedelta(days=1)
ABSENT = -1
UNAVAILABLE = -2
CONFLICT = -3
GAP = -4
EXCLUDED = -5
BASELINE_LOOKBACK = timedelta(days=28)
BASELINE_DAYS = 28
MIN_BASELINE_DAYS = 7
MIN_DAY_SLOTS = 48
MEDIAN_SLOTS = 7 * 96
MIN_MEDIAN_SLOTS = 2 * 96
FINAL_HOURS = timedelta(hours=6)
TRACKING_LOOKBACK_DAYS = 365
RECENT_LOOKBACK_DAYS = 28
MAX_UNKNOWN_SHARE = 0.25
GAP_RUN_SLOTS = 48
GAP_PRIOR_COUNT = 100
GAP_ABRUPT_COUNT = 1_000
CENSOR_RUN_SLOTS = 24
CENSOR_WITHHOLD_SLOTS = 48
CENSOR_LONG_RUN_SLOTS = 96
CENSOR_BORDER_SHARE = 0.5
CENSOR_SMALL_SHARE = 0.1
CENSOR_MERGE_SLOTS = 8
COVERAGE_REFERENCE_SLOTS = 7 * 96
COVERAGE_GAP_RATIO = 0.2
UNKNOWN = (UNAVAILABLE, CONFLICT, GAP)
EXTRACT_FILE = re.compile(r"eaglei_outages_(\d{4})\.csv\.gz$")
COVERAGE_FILE = re.compile(r"coverage_(\d{4})\.csv\.gz$")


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


def slot_number(moment):
    """Index a UTC quarter hour since the epoch."""
    return int(moment.timestamp()) // SLOT_SECONDS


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

    def mark_gaps(self, gaps):
        """Make absent slots unknown where ``gaps``, a sorted slot-number array, has them."""
        first = slot_number(self.start)
        low, high = np.searchsorted(gaps, [first, first + len(self.counts)])
        for slot in gaps[low:high]:
            index = int(slot) - first
            if self.counts[index] == ABSENT:
                self.counts[index] = GAP


def _round_half_up(value):
    return int(math.floor(value + 0.5))


def _quantile(values, probability):
    """Linear-interpolation quantile, rounded half up."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return _round_half_up(ordered[low] + (position - low) * (ordered[high] - ordered[low]))


def _silent_runs(values):
    """Yield ``(start, stop, absent)`` for maximal runs of absent and collection-gap slots.

    A run must hold at least one absent slot; ``absent`` counts them, so a
    nationwide gap neither splits a silence nor lengthens it.
    """
    start, absent = None, 0
    for index, value in enumerate(values):
        if value == ABSENT or value == GAP:
            if start is None:
                start, absent = index, 0
            absent += value == ABSENT
        elif start is not None:
            if absent:
                yield start, index, absent
            start = None
    if start is not None and absent:
        yield start, len(values), absent


def _unknown_runs(values):
    """Yield ``(start, stop)`` for maximal runs of unknown slots."""
    start = None
    for index, value in enumerate(values):
        if value in UNKNOWN:
            if start is None:
                start = index
        elif start is not None:
            yield start, index
            start = None
    if start is not None:
        yield start, len(values)


def _merged_unknown_runs(values):
    """Yield ``(start, stop, border)`` for unknown runs, joining runs split by a few known slots.

    A known stretch of at most ``CENSOR_MERGE_SLOTS`` that is shorter than the unknown runs on both sides
    does not split them, so one surviving count cannot reset a run's length, while scattered blank slots stay
    apart. A joined run's length is the unknown time it holds.
    ``border`` is the largest count next to or inside the joined run, with absent slots as zero.
    """
    runs = []
    for start, stop in _unknown_runs(values):
        gap = start - runs[-1][1] if runs else None
        if gap is not None and gap <= CENSOR_MERGE_SLOTS and gap < min(runs[-1][2], stop - start):
            runs[-1][1:] = [stop, runs[-1][2] + stop - start]
        else:
            runs.append([start, stop, stop - start])
    for start, stop, _ in runs:
        neighbors = [values[start - 1] if start > 0 else ABSENT, values[stop] if stop < len(values) else ABSENT]
        inside = [value for value in values[start:stop] if value not in UNKNOWN]
        yield start, stop, max(0, *neighbors, *inside)


def _censoring(series, offset, top):
    """Return ``(withheld, censored)`` from the unknown runs that reach the window at ``offset``.

    The share of a run is its border over the window's largest reported count (or the border, if larger).
    Runs under 6 hours never count. A run withholds the label if it lasts a day or more, if its border
    exceeds every reported count, or if it lasts 12 hours or more next to at least a tenth of the peak. A
    6-12 hour run next to at least half the peak leaves the largest reported count as a lower bound.
    """
    withheld = censored = False
    for start, stop, border in _merged_unknown_runs(series):
        length = sum(1 for value in series[max(start, offset):stop] if value in UNKNOWN)
        if stop <= offset or length < CENSOR_RUN_SLOTS:
            continue
        share = border / max(top, border) if border > 0 else 0.0
        if (length >= CENSOR_LONG_RUN_SLOTS or border > top
                or (length >= CENSOR_WITHHOLD_SLOTS and share >= CENSOR_SMALL_SHARE)):
            withheld = True
        elif share >= CENSOR_BORDER_SHARE:
            censored = True
    return withheld, censored


def _preceding_count(values, start):
    """Return the last reported count before ``start``, skipping unknown slots, or ABSENT."""
    position = start - 1
    while position >= 0 and values[position] in UNKNOWN:
        position -= 1
    return values[position] if position >= 0 and values[position] >= 0 else ABSENT


def _exclude(counts, start, periods):
    """Copy baseline slots, marking those that start inside any period as excluded."""
    values = list(counts)
    for low, high in periods:
        first = max(0, math.ceil((low - start) / QUARTER_HOUR))
        stop = min(len(values), max(0, math.ceil((high - start) / QUARTER_HOUR)))
        if stop > first:
            values[first:stop] = [EXCLUDED] * (stop - first)
    return values


def _summarize(outcome, baseline, periods):
    """Outcome, feed-health, and background summaries for one county-storm window."""
    window = outcome.counts
    before = _exclude(baseline.counts, baseline.start, periods)
    if len(before) != len(baseline.counts):
        raise AssertionError("Excluding periods changed the length of the background")
    reported = [count for count in window if count >= 0]
    absent = window.count(ABSENT)
    blank, conflicts, gaps = window.count(UNAVAILABLE), window.count(CONFLICT), window.count(GAP)
    unknown = blank + conflicts + gaps

    # Quiet spells that ended before the decision; a silence still running at issue belongs to the window.
    continuing = bool(window) and window[0] in (ABSENT, GAP)
    quiet_before = max((count for _, stop, count in _silent_runs(before)
                        if not (continuing and stop == len(before))), default=0)
    # Runs and preceding counts use the raw background, so excluded periods cannot hide a dying feed.
    series = baseline.counts + window
    offset = len(baseline.counts)
    longest, run_after_outage, silent_end = 0, False, False
    for start, stop, count in _silent_runs(series):
        if stop <= offset:
            continue
        inside = sum(1 for value in series[max(start, offset):stop] if value == ABSENT)
        longest = max(longest, inside)
        if inside < GAP_RUN_SLOTS:
            continue
        preceding = _preceding_count(series, start)
        terminal = stop == len(series)
        outlasts = count > quiet_before
        if preceding >= GAP_ABRUPT_COUNT or (not terminal and preceding >= GAP_PRIOR_COUNT and outlasts):
            run_after_outage = True
        if terminal and outlasts:
            silent_end = True
    # An unknown run can hide the peak when the outage around it is near its height, or when it is long
    # enough to hold a whole outage; one bordered only by small counts cannot. A short run near the height
    # leaves the largest reported count as a lower bound. See _censoring for the tiers.
    withheld, censored = _censoring(series, offset, max(reported, default=0))
    feed_gap = ""
    if unknown > MAX_UNKNOWN_SHARE * len(window):
        feed_gap = "unknown_share"
    elif max(reported, default=0) == 0 and blank + conflicts:
        feed_gap = "unknown_counts_only"
    elif withheld:
        feed_gap = "unknown_run_during_outage"
    elif not reported and not blank and not conflicts and silent_end:
        feed_gap = "no_window_records"
    elif run_after_outage:
        feed_gap = "absent_run_after_outage"
    elif silent_end:
        feed_gap = "silent_until_window_end"

    peak = None if feed_gap else max(reported + ([0] if absent else []), default=None)
    first_peak, at_peak, final = "", 0, 0
    if peak is not None and peak > 0:
        first = outcome.start + QUARTER_HOUR * window.index(peak)
        first_peak = first.strftime("%Y-%m-%dT%H:%M:%SZ")
        at_peak = window.count(peak)
        final = int(first >= outcome.end - FINAL_HOURS)
    elif peak == 0:
        at_peak = absent + reported.count(0)

    clean = [0 if value == ABSENT else value for value in before]
    maxima = []
    for day in range(BASELINE_DAYS):
        stop = len(clean) - day * SLOTS_PER_DAY
        values = [value for value in clean[max(0, stop - SLOTS_PER_DAY):stop] if value >= 0]
        if len(values) >= MIN_DAY_SLOTS:
            maxima.append(max(values))
    window_days = len(window) / SLOTS_PER_DAY
    background = _quantile(maxima, 0.5 ** (1 / window_days)) if len(maxima) >= MIN_BASELINE_DAYS else None
    newest = [value for value in reversed(clean) if value >= 0][:MEDIAN_SLOTS]
    median = _round_half_up(statistics.median(newest)) if len(newest) >= MIN_MEDIAN_SLOTS else None
    return {
        "expected_intervals": len(window),
        "reported_intervals": len(reported),
        "absent_intervals": absent,
        "reported_zero_intervals": reported.count(0),
        "missing_count_intervals": blank,
        "conflicting_intervals": conflicts,
        "collection_gap_intervals": gaps,
        "unknown_intervals": unknown,
        "duplicate_records": outcome.duplicate_records,
        "longest_absent_run_hours": longest / 4,
        "max_reported_customers_out": max(reported, default=None),
        "feed_gap": feed_gap,
        "peak_censored": int(censored and not feed_gap),
        "peak_customers_out": peak,
        "first_peak_utc": first_peak,
        "intervals_at_peak": at_peak,
        "peak_in_final_6h": final,
        "background_peak_customers_out": background,
        "baseline_days": len(maxima),
        "baseline_median_customers_out": median,
        "baseline_reported_intervals": sum(1 for value in before if value >= 0),
        "baseline_longest_absent_run_hours": quiet_before / 4,
        "baseline_skipped_intervals": sum(1 for value in before if value in (GAP, EXCLUDED)),
        "baseline_duplicate_records": baseline.duplicate_records,
    }


def _open(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb", buffering=1024 * 1024)


def _scan_extract(path, by_day, tallies):
    """Route one extract's records to the requested county-day states by their own timestamps."""
    selected = {fips for counties in by_day.values() for fips in counties}
    valid_days, moments = {}, {}
    with _open(path) as stream:
        header = check_header(next(csv.reader([stream.readline().decode("utf-8-sig")])), path.name)
        tail = len(header) - 3
        for line in stream:
            fips = line[:5]
            if fips not in selected or line[5:6] != b",":
                continue
            # Split from the right so commas in quoted county names stay intact.
            fields = line.rsplit(b",", tail)
            if len(fields) != tail + 1:
                continue
            slot, aligned = quarter_hour(fields[2].strip(), valid_days)
            if slot is None:
                continue
            states = by_day.get(slot[:10], {}).get(fips)
            if not states:
                continue
            tallies[fips, slot[:10]] += 1
            moment = moments.get(slot)
            if moment is None:
                moment = moments[slot] = datetime.fromisoformat(slot.decode("ascii")).replace(tzinfo=UTC)
            count = parse_count(fields[1].strip()) if aligned else None
            if count is None or count == INVALID:
                count = UNAVAILABLE
            for state in states:
                if state.start <= moment < state.end:
                    state.add(moment, count)


def extract_years(eaglei_dir):
    """Map each year with an extract file to its path."""
    years = {}
    for path in Path(eaglei_dir).glob("eaglei_outages_*.csv.gz"):
        match = EXTRACT_FILE.match(path.name)
        if match:
            years[int(match.group(1))] = path
    return years


def read_county_days(eaglei_dir, fips_codes, years):
    """Sum nationwide county-day record counts for the requested counties over the years' files.

    Returns ``{fips: {date: records}}``. A day can appear in two files when a
    record was filed with the neighboring year, so counts are added.
    """
    wanted = {fips.encode("ascii") for fips in fips_codes}
    days = defaultdict(lambda: defaultdict(int))
    for year in sorted(years):
        path = Path(eaglei_dir) / f"county_day_{year}.csv.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in {eaglei_dir}; run storm_join/extract_inputs.py")
        with gzip.open(path, "rb") as stream:
            if stream.readline().strip() != DAY_HEADER.strip():
                raise ValueError(f"Unrecognized header in {path.name}")
            for line in stream:
                fips = line[:5]
                if fips in wanted:
                    fields = line.split(b",", 3)
                    days[fips.decode()][date.fromisoformat(fields[1].decode())] += int(fields[2])
    return {fips: dict(by_date) for fips, by_date in days.items()}


def read_county_day_maxima(eaglei_dir, fips_codes, years):
    """Largest reported customers out per county and UTC date over the years' county-day files.

    Returns ``{fips: {date: maximum}}``. A date whose records hold no valid
    count maps to None, since its level is unknown. A date can appear in two
    files when a record was filed with the neighboring year; the larger known
    maximum is kept. A date without records is absent: nothing was out.
    """
    wanted = {fips.encode("ascii") for fips in fips_codes}
    maxima = defaultdict(dict)
    for year in sorted(years):
        path = Path(eaglei_dir) / f"county_day_{year}.csv.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in {eaglei_dir}; run storm_join/extract_inputs.py")
        with gzip.open(path, "rb") as stream:
            if stream.readline().strip() != DAY_HEADER.strip():
                raise ValueError(f"Unrecognized header in {path.name}")
            for line in stream:
                fips = line[:5]
                if fips not in wanted:
                    continue
                fields = line.rstrip(b"\r\n").split(b",")
                day, value = date.fromisoformat(fields[1].decode()), fields[5]
                known = int(value) if value else None
                by_date = maxima[fips.decode()]
                previous = by_date.get(day)
                by_date[day] = known if previous is None else previous if known is None else max(previous, known)
    return {fips: dict(by_date) for fips, by_date in maxima.items()}


def read_coverage(eaglei_dir, years):
    """Sum nationwide records per quarter-hour slot number over the years' coverage files."""
    coverage = defaultdict(int)
    for year in sorted(years):
        path = Path(eaglei_dir) / f"coverage_{year}.csv.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in {eaglei_dir}; rerun storm_join/extract_inputs.py, "
                                    "whose version 2 writes coverage files")
        with gzip.open(path, "rb") as stream:
            if stream.readline().strip() != COVERAGE_HEADER.strip():
                raise ValueError(f"Unrecognized header in {path.name}")
            for line in stream:
                slot, records = line.rstrip(b"\r\n").split(b",")
                moment = datetime.fromisoformat(slot.decode("ascii")).replace(tzinfo=UTC)
                coverage[slot_number(moment)] += int(records)
    return dict(coverage)


def _merge(spans):
    merged = []
    for low, high in sorted(spans):
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return merged


def collection_gaps(coverage, spans):
    """Return the sorted slot numbers within ``spans`` where nationwide reporting collapsed.

    A slot is a gap when no county reported in it, which includes time before
    the first and after the last record, or when its nationwide count is below
    a fifth of the median over the 7 days before it. The trailing reference
    keeps a collapse lasting days from setting its own baseline.
    """
    gaps = []
    for low, high in _merge(spans):
        counts = np.array([coverage.get(slot, 0) for slot in range(low - COVERAGE_REFERENCE_SLOTS, high)],
                          dtype=float)
        for chunk in range(0, high - low, 4096):
            stop = min(chunk + 4096, high - low)
            reference = np.median(np.lib.stride_tricks.sliding_window_view(
                counts[chunk:stop + COVERAGE_REFERENCE_SLOTS - 1], COVERAGE_REFERENCE_SLOTS), axis=1)
            center = counts[chunk + COVERAGE_REFERENCE_SLOTS:stop + COVERAGE_REFERENCE_SLOTS]
            flagged = (center == 0) | (center < COVERAGE_GAP_RATIO * reference)
            gaps.append(low + chunk + np.flatnonzero(flagged))
    return np.unique(np.concatenate(gaps)) if gaps else np.empty(0, dtype=np.int64)


def prior_record_days(county_days, fips_code, issue, lookback_days=TRACKING_LOOKBACK_DAYS):
    """Count days with any EAGLE-I record in the ``lookback_days`` before the decision date."""
    first = issue.date() - timedelta(days=lookback_days)
    return sum(1 for day in county_days.get(fips_code, {}) if first <= day < issue.date())


def window_series(eaglei_dir, windows):
    """Return each window's quarter-hour states keyed by ``(storm_id, fips_code)``.

    The states are the raw counts and ``ABSENT``, ``UNAVAILABLE`` and
    ``CONFLICT`` markers, before nationwide collection gaps are marked, so a
    caller should keep to windows the build found free of unknown slots.
    """
    by_day, states = defaultdict(dict), {}
    for window in windows:
        key = (window.storm_id, window.fips_code)
        states[key] = state = _SlotCounts(window.start, window.end)
        fips, day = window.fips_code.encode("ascii"), window.start.replace(hour=0, minute=0)
        while day < window.end:
            by_day[day.strftime("%Y-%m-%d").encode("ascii")].setdefault(fips, []).append(state)
            day += DAY
    if not by_day:
        return {}
    required = {int(day[:4]) for day in by_day}
    tallies = defaultdict(int)
    for year, path in sorted(extract_years(eaglei_dir).items()):
        if min(required) - 1 <= year <= max(required) + 1:
            _scan_extract(path, by_day, tallies)
    return {key: state.counts for key, state in states.items()}


def summarize_outages(eaglei_dir: Path, windows: Iterable[OutageWindow], county_days=None, exclusions=None,
                      coverage=None) -> dict[tuple[str, str], dict]:
    """Return outcome, feed-health, and background summaries keyed by ``(storm_id, fips_code)``.

    Exact duplicate records contribute one interval. If counts disagree for a
    slot, the slot is unknown and tracked as a conflict. A reported count
    supersedes a duplicate record with a blank count. ``exclusions`` maps keys
    to extra ``(start, end)`` periods the background skips, beyond the other
    windows given for the county. ``coverage`` (from ``read_coverage``) marks
    nationwide collection gaps as unknown. When ``county_days`` is given, every
    requested county-day must contain exactly the records the nationwide
    summary reports, which guards against an extract built for another roster.
    """
    windows = list(windows)
    exclusions = exclusions or {}
    by_day = defaultdict(dict)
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
                by_day[day.strftime("%Y-%m-%d").encode("ascii")].setdefault(fips, []).append(state)
                day += DAY
    if not by_day:
        return {}

    required = {int(day[:4]) for day in by_day}
    available = extract_years(eaglei_dir)
    missing = sorted(required - available.keys())
    if missing:
        raise FileNotFoundError(f"No EAGLE-I extract for {missing} in {eaglei_dir}; run storm_join/extract_inputs.py")
    tallies = defaultdict(int)
    for year, path in sorted(available.items()):
        if min(required) - 1 <= year <= max(required) + 1:
            _scan_extract(path, by_day, tallies)

    if county_days is not None:
        mismatches = []
        for day, counties in by_day.items():
            for fips in counties:
                expected = county_days.get(fips.decode(), {}).get(date.fromisoformat(day.decode()), 0)
                if tallies.get((fips, day), 0) != expected:
                    mismatches.append((fips.decode(), day.decode(), tallies.get((fips, day), 0), expected))
        if mismatches:
            raise ValueError(
                f"The outage extract does not match the county-day summary for {len(mismatches)} county-days, "
                f"for example {sorted(mismatches)[:5]} (fips, day, extract rows, summary records). Rerun "
                "storm_join/extract_inputs.py --roster storm_join/results/roster.csv, which the build has just written."
            )

    if coverage is not None:
        spans = [(slot_number(state.start), slot_number(state.end))
                 for states in (outcomes.values(), baselines.values()) for state in states]
        gaps = collection_gaps(coverage, spans)
        for states in (outcomes.values(), baselines.values()):
            for state in states:
                state.mark_gaps(gaps)

    summaries = {}
    for key, outcome in outcomes.items():
        storm_id, fips_code = key
        periods = [(other.start, other.end) for other in by_county[fips_code] if other.storm_id != storm_id]
        summaries[key] = _summarize(outcome, baselines[key], periods + list(exclusions.get(key, ())))
    return summaries
