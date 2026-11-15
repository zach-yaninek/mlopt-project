"""Extract the compact, committable inputs the storm join needs from the raw archives.

Run from the project root with Python 3.9 or newer (on a Mac, the command is
``python3``). Only the standard library is required, so no environment setup is
needed:

    python3 storm_join/extract_inputs.py --outage-dir outage_data --atcf-dir nhc_data/atcf

The raw EAGLE-I annual CSVs are up to 1.5 GB each, too large for GitHub. This
script writes these files under ``storm_join/inputs``:

``atcf/aalNNYYYY.dat.gz``
    A-deck lines for the official forecast (``OFCL``), the original regular
    forecast replaced by a special advisory (``OFCO``), and the operational
    initial conditions (``CARQ``). Lines are copied verbatim.
``eaglei/eaglei_outages_YYYY.csv.gz``
    Every quarter-hour record in the YYYY annual file for a forecast-roster
    county from 35 days before to 14 days after its decision advisory. Rows
    are copied verbatim, except that a FIPS code missing its leading zero is
    padded. A record dated in another year stays with the file it came from.
``eaglei/county_day_YYYY.csv.gz``
    For every county and UTC day with any record in the YYYY file, nationwide:
    the number of records, explicit zeros, and blank counts, and the daily
    maximum customers out (and total customers, in years whose files report
    them).
``eaglei/coverage_YYYY.csv.gz``
    The number of records nationwide in each quarter hour of the YYYY file. A
    quarter hour with no record anywhere marks a collection gap or the end of
    the data, which the build treats as unknown rather than as zero outages.
``eaglei/aux/``
    Small data files from the EAGLE-I release (CSV, text, JSON and R files),
    such as modeled customer counts, copied unchanged. Other files are left
    out, and a general folder such as Downloads is refused as
    ``--outage-dir``, so personal files never reach the commit.
``eaglei/MANIFEST.json``
    Sources, parameters, row counts, data time ranges, anomaly counts with
    examples, and output checksums.

A line whose FIPS code, field count, or timestamp cannot be parsed stops the
run, because a dropped record would otherwise read as zero customers out. Pass
``--max-malformed`` to accept a known number of such lines. Counts that are
not nonnegative integers are kept and reported; the build treats them as
unknown.

Timestamps are read the same way on every Python version: ``YYYY-MM-DD``,
optionally followed by ``T`` or a space and ``HH[:MM[:SS[.fraction]]]``, and
then optionally by ``Z`` or a zero UTC offset such as ``+00``, ``+0000`` or
``+00:00``. Anything else counts as unparseable.

The roster comes from ``storm_join/results/roster.csv`` when the build has
written it, otherwise from ``storm_join/results/county_storm.csv``. The
decision rule and roster do not depend on outage data, so the windows cover
any outcome window ending within 14 days of the decision.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import multiprocessing
import os
import re
import shlex
import shutil
import signal
import sys
import zlib
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path


VERSION = 2
MIN_PYTHON = (3, 9)
LOOKBACK_DAYS = 35
HORIZON_DAYS = 14
SEASONS = range(2015, 2026)
TECHNIQUES = (b"OFCL", b"OFCO", b"CARQ")
AUX_LIMIT_BYTES = 50 * 1024 * 1024
AUX_SUFFIXES = (".csv", ".csv.gz", ".txt", ".md", ".json", ".r")  # the release ships CSVs and R scripts
GENERAL_FOLDERS = ("", "Downloads", "Desktop", "Documents")  # under the home folder
WARN_FILE_BYTES = 95 * 1024 * 1024
SUGGEST_MAX_MALFORMED = 1000
MISSING_TOKENS = frozenset({b"", b"na", b"nan", b"null", b"none"})
ANNUAL_FILE = re.compile(r"eaglei_outages_(\d{4})\.csv(\.gz)?", re.IGNORECASE)
NEAR_MISS = re.compile(r"eaglei_outages_\d{4}", re.IGNORECASE)
ADECK_FILE = re.compile(r"aal\d{2}(\d{4})\.dat\.gz$")
GENERATED_FILE = re.compile(r"((eaglei_outages|county_day|coverage)_\d{4}\.csv\.gz|.*\.tmp|MANIFEST\.json)$")
GENERATED_DECK = re.compile(r"(aal\d{6}\.dat\.gz|.*\.tmp)$")
INVALID = -1
QUARTERS = frozenset({b"00", b"15", b"30", b"45"})
HOURS = frozenset(b"%02d" % hour for hour in range(24))
# Timestamps off the fast path. datetime.fromisoformat is not used: what it accepts
# changed in Python 3.11 (Z, +0000, any number of fraction digits) and 3.14 (24:00).
STAMP = re.compile(
    rb"(\d{4})-(\d\d)-(\d\d)"
    rb"(?:[Tt ](\d\d)(?::(\d\d)(?::(\d\d)(?:\.(\d+))?)?)?"
    rb"(?: ?(?:Z|[+-]00(?:00|:00(?::00(?:\.0+)?)?)?))?)?"
)
EXAMPLES = 5
DAY_HEADER = b"fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers\n"
COVERAGE_HEADER = b"quarter_hour_utc,records\n"


class ExtractError(ValueError):
    """A problem with the inputs or arguments, reported as a message without a traceback."""


def sha256(path):
    """Hash a file in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gzip_writer(path):
    """Open a reproducible gzip stream: no embedded file name or timestamp."""
    raw = open(path, "wb")
    return raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)


def opener(path):
    """``gzip.open`` for a ``.gz`` file, whatever the case of its suffix, otherwise ``open``."""
    return gzip.open if path.name.lower().endswith(".gz") else open


def unreadable(path, exc):
    """Explain why an annual file could not be read."""
    if isinstance(exc, PermissionError):
        return (f"Cannot read {path}: permission denied. On a Mac, allow your terminal app under System "
                "Settings > Privacy & Security > Files and Folders (or Full Disk Access), then rerun.")
    return (f"Reading {path} failed with {type(exc).__name__}: {exc}. The file is incomplete or damaged; "
            "download it again.")


def check_header(header, name):
    """Accept the documented EAGLE-I annual layouts."""
    if (header[:3] != ["fips_code", "county", "state"]
            or header[3:4] not in (["customers_out"], ["sum"])
            or header[4:] not in (["run_start_time"], ["run_start_time", "total_customers"])):
        raise ExtractError(f"Unrecognized EAGLE-I header in {name}: {header}")
    return header


def read_header(path):
    """Read and validate the header row of an annual file."""
    try:
        with opener(path)(path, "rb") as source:
            line = source.readline()
    except (OSError, EOFError, zlib.error) as exc:
        raise ExtractError(unreadable(path, exc)) from exc
    if not line.strip():
        raise ExtractError(f"{path.name} is empty ({path.stat().st_size} bytes), so its download or copy did not "
                           "finish. Download it again.")
    header = next(csv.reader([line.decode("utf-8-sig", "replace")]))
    return check_header(header, path.name)


def roster_days(roster_path, lookback_days, horizon_days):
    """Return the county-day keys covered by any roster window, and the roster row count."""
    keys = set()
    rows = 0
    with open(roster_path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            rows += 1
            fips = row["fips_code"].strip().zfill(5).encode("ascii")
            issue = datetime.strptime(row["decision_issued_utc"], "%Y-%m-%dT%H:%M:%SZ")
            day = (issue - timedelta(days=lookback_days)).date()
            last = (issue + timedelta(days=horizon_days)).date()
            while day <= last:
                keys.add(fips + day.isoformat().encode("ascii"))
                day += timedelta(days=1)
    if not rows:
        raise ExtractError(f"No roster rows in {roster_path}")
    return keys, rows


def parse_count(raw):
    """Return a nonnegative integer, None for a blank count, or INVALID."""
    if raw.isdigit():
        return int(raw)
    token = raw.strip().lower()
    if token in MISSING_TOKENS:
        return None
    try:
        value = float(token)
    except ValueError:
        return INVALID
    if not math.isfinite(value) or value < 0 or value != int(value):
        return INVALID
    return int(value)


def valid_day(day):
    """Whether ``day`` is ``b'YYYY-MM-DD'`` naming a real calendar date."""
    if not (len(day) == 10 and day[4:5] == b"-" and day[7:8] == b"-"
            and day[:4].isdigit() and day[5:7].isdigit() and day[8:].isdigit()):
        return False
    try:
        date(int(day[:4]), int(day[5:7]), int(day[8:]))
    except ValueError:
        return False
    return True


def quarter_hour(stamp, valid_days=None):
    """Return ``(b'YYYY-MM-DD HH:MM', aligned)`` for a UTC timestamp, or ``(None, False)``.

    A timestamp off the quarter-hour grid maps to the quarter hour containing
    it, with ``aligned`` false; fractions of a second are truncated to
    microseconds. The result is the same on every Python version.
    ``valid_days`` caches date checks for speed.
    """
    day = stamp[:10]
    known = None if valid_days is None else valid_days.get(day)
    if known is None:
        known = valid_day(day)
        if valid_days is not None:
            valid_days[day] = known
    if (known and len(stamp) == 19 and stamp[10:11] in (b" ", b"T") and stamp[11:13] in HOURS
            and stamp[13:14] == b":" and stamp[14:16] in QUARTERS and stamp[16:] == b":00"):
        return day + b" " + stamp[11:16], True
    match = STAMP.fullmatch(stamp)
    if match is None:
        return None, False
    year, month, mday, hour, minute, second, fraction = match.groups()
    try:
        moment = datetime(int(year), int(month), int(mday), int(hour or 0), int(minute or 0), int(second or 0))
    except ValueError:
        return None, False
    aligned = moment.minute % 15 == 0 and moment.second == 0 and not (fraction or b"")[:6].strip(b"0")
    return b"%04d-%02d-%02d %02d:%02d" % (moment.year, moment.month, moment.day, moment.hour,
                                          moment.minute - moment.minute % 15), aligned


def _example(stats, key, line):
    examples = stats[key]
    if len(examples) < EXAMPLES:
        examples.append(line[:160].decode("utf-8", "replace").rstrip("\r\n"))


def _malformed(stats, line):
    stats["malformed_lines"] += 1
    _example(stats, "malformed_examples", line)
    return stats["lines"]


def scan_year(path, year, header, keys, out_dir):
    """Stream one annual file once, writing roster windows, county-day totals, and coverage.

    Returns the year, its statistics, and whether the file ends in an unparseable
    line without a newline, the mark of a download that was cut short.
    """
    window_path = out_dir / f"eaglei_outages_{year}.csv.gz"
    day_path = out_dir / f"county_day_{year}.csv.gz"
    coverage_path = out_dir / f"coverage_{year}.csv.gz"
    days, slots, valid_days = {}, defaultdict(int), {}
    stats = {"source": path.name, "source_bytes": path.stat().st_size, "header": header, "lines": 0,
             "empty_lines": 0, "window_rows": 0, "malformed_lines": 0, "invalid_counts": 0,
             "misaligned_timestamps": 0, "padded_fips_lines": 0, "other_year_lines": 0,
             "malformed_examples": [], "invalid_count_examples": [], "misaligned_examples": []}
    tail = len(header) - 3
    has_total = tail == 3
    prefix = str(year).encode("ascii")
    last_malformed, line = 0, b"\n"
    raw, window = gzip_writer(window_path)
    try:
        with opener(path)(path, "rb") as source:
            source.readline()
            window.write(",".join(header).encode("ascii") + b"\n")
            for line in source:
                stats["lines"] += 1
                if len(line) <= 2 and not line.strip():
                    stats["empty_lines"] += 1
                    continue
                comma = line.find(b",")
                if comma == 5 and line[:5].isdigit():
                    fips = line[:5]
                elif 0 < comma < 5 and line[:comma].isdigit():
                    fips = line[:comma].zfill(5)
                    line = fips + line[comma:]
                    stats["padded_fips_lines"] += 1
                else:
                    last_malformed = _malformed(stats, line)
                    continue
                fields = line.rsplit(b",", tail)
                if len(fields) != tail + 1:
                    last_malformed = _malformed(stats, line)
                    continue
                slot, aligned = quarter_hour(fields[2].strip(), valid_days)
                if slot is None:
                    last_malformed = _malformed(stats, line)
                    continue
                if not aligned:
                    stats["misaligned_timestamps"] += 1
                    _example(stats, "misaligned_examples", line)
                day = slot[:10]
                if day[:4] != prefix:
                    stats["other_year_lines"] += 1
                count = parse_count(fields[1].strip())
                if count == INVALID:
                    stats["invalid_counts"] += 1
                    _example(stats, "invalid_count_examples", line)
                total = parse_count(fields[3].strip()) if has_total else None
                slots[slot] += 1
                key = fips + day
                entry = days.get(key)
                if entry is None:
                    entry = days[key] = [0, 0, 0, -1, -1]
                entry[0] += 1
                if count is None:
                    entry[2] += 1
                elif count >= 0:
                    entry[1] += count == 0
                    if count > entry[3]:
                        entry[3] = count
                if total is not None and total > entry[4]:
                    entry[4] = total
                if key in keys:
                    window.write(line if line.endswith(b"\n") else line + b"\n")
                    stats["window_rows"] += 1
    finally:
        window.close()
        raw.close()
    cut_off = 0 < last_malformed == stats["lines"] and not line.endswith(b"\n")

    raw, out = gzip_writer(day_path)
    try:
        out.write(DAY_HEADER)
        for key in sorted(days):
            records, zeros, blanks, peak, total = days[key]
            out.write(b"%s,%s,%d,%d,%d,%s,%s\n" % (
                key[:5], key[5:], records, zeros, blanks,
                b"" if peak < 0 else str(peak).encode("ascii"),
                b"" if total < 0 else str(total).encode("ascii"),
            ))
    finally:
        out.close()
        raw.close()
    raw, out = gzip_writer(coverage_path)
    try:
        out.write(COVERAGE_HEADER)
        for slot in sorted(slots):
            out.write(b"%s,%d\n" % (slot, slots[slot]))
    finally:
        out.close()
        raw.close()
    stats["county_days"] = len(days)
    stats["counties"] = len({key[:5] for key in days})
    stats["quarter_hours_with_records"] = len(slots)
    stats["first_quarter_hour"] = min(slots).decode() if slots else None
    stats["last_quarter_hour"] = max(slots).decode() if slots else None
    return year, stats, cut_off


def filter_adecks(atcf_dir, out_dir):
    """Write official-forecast and initial-condition lines from each A-deck into ``out_dir``."""
    decks = sorted(
        (path for path in Path(atcf_dir).glob("aal*.dat.gz")
         if ADECK_FILE.search(path.name) and int(ADECK_FILE.search(path.name).group(1)) in SEASONS),
        key=lambda path: path.name,
    )
    seasons = {int(ADECK_FILE.search(path.name).group(1)) for path in decks}
    if seasons != set(SEASONS):
        raise ExtractError(f"Expected Atlantic A-decks for every season {SEASONS.start}-{SEASONS.stop - 1}, "
                           f"found {sorted(seasons)} in {atcf_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"decks": len(decks), "source_bytes": 0, "lines": 0, "kept_lines": 0}
    written = []
    for path in decks:
        target = out_dir / path.name
        tmp = target.with_suffix(".tmp")
        stats["source_bytes"] += path.stat().st_size
        raw, out = gzip_writer(tmp)
        try:
            with gzip.open(path, "rb") as source:
                for line in source:
                    stats["lines"] += 1
                    parts = line.split(b",", 5)
                    if len(parts) > 4 and parts[4].strip() in TECHNIQUES:
                        out.write(line)
                        stats["kept_lines"] += 1
        finally:
            out.close()
            raw.close()
        os.replace(tmp, target)
        written.append(target)
    return stats, written


def copy_aux(outage_dir, out_dir):
    """Copy small data files from the release, such as modeled customer counts.

    Only data-like suffixes are copied, so a photo or document in the same folder
    never reaches the commit. Returns the copied files, those over 50 MB, and the
    names of files left out for their type.
    """
    copied, skipped, ignored = [], [], []
    for path in sorted(Path(outage_dir).iterdir()):
        if not path.is_file() or path.name.startswith(".") or NEAR_MISS.search(path.name):
            continue
        if not path.name.lower().endswith(AUX_SUFFIXES):
            ignored.append(path.name)
            continue
        if path.stat().st_size > AUX_LIMIT_BYTES:
            skipped.append({"file": path.name, "bytes": path.stat().st_size})
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out_dir / path.name)
        copied.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    return copied, skipped, ignored


def _ignore_sigint():
    """Leave Ctrl-C to the main process, which then stops every worker at once."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _children():
    return {process.pid for process in multiprocessing.active_children()}


def scan_all(annual, headers, keys, staging, jobs):
    """Scan every annual file in parallel; on an error or Ctrl-C, stop every worker at once.

    ``multiprocessing.Pool`` rather than ``ProcessPoolExecutor``: ``terminate()`` stops
    running workers immediately, whereas the executor lets queued years run to the end
    and a second Ctrl-C can deadlock it. A pool replaces a worker that dies silently, so
    a new worker process is reported as an error rather than waited on forever.
    Returns the statistics and the cut-off flag of each year.
    """
    year_stats, cut_off = {}, {}
    pool = multiprocessing.Pool(processes=jobs, initializer=_ignore_sigint)
    try:
        workers = _children()
        pending = [(year, path, pool.apply_async(scan_year, (path, year, headers[year], keys, staging)))
                   for year, path in sorted(annual.items())]
        for year, path, result in pending:
            while not result.ready():
                result.wait(1)
                if _children() - workers:
                    raise ExtractError("A worker process stopped unexpectedly, perhaps for lack of memory, so not "
                                       "every annual file was read. Rerun, adding --jobs 2.")
            try:
                _, stats, cut_off[year] = result.get()
            except (OSError, EOFError, zlib.error) as exc:
                raise ExtractError(unreadable(path, exc)) from exc
            year_stats[year] = stats
            span = f"{stats['first_quarter_hour']} to {stats['last_quarter_hour']}"
            print(f"  {year}: {stats['lines']:,} lines ({span}), {stats['window_rows']:,} roster-window rows, "
                  f"{stats['county_days']:,} county-days; malformed {stats['malformed_lines']:,}, "
                  f"invalid counts {stats['invalid_counts']:,}, misaligned {stats['misaligned_timestamps']:,}, "
                  f"other-year {stats['other_year_lines']:,}, padded FIPS {stats['padded_fips_lines']:,}",
                  flush=True)
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    pool.close()
    pool.join()
    return year_stats, cut_off


def install(staging, target, generated):
    """Move this run's files from ``staging`` into ``target`` and remove stale generated ones.

    A manifest is removed first, so an interrupted install never leaves one
    describing files that are gone. Returns the installed files.
    """
    target.mkdir(parents=True, exist_ok=True)
    manifest = target / "MANIFEST.json"
    if manifest.exists():
        manifest.unlink()
    names = {path.name for path in staging.iterdir()}
    for path in sorted(staging.iterdir()):
        destination = target / path.name
        if path.is_dir() and destination.exists():
            shutil.rmtree(destination)
        os.replace(path, destination)
    for path in target.iterdir():
        if path.name not in names and ((path.is_file() and generated.match(path.name)) or path.name == "aux"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    installed = []
    for name in sorted(names):
        path = target / name
        installed.extend(sorted(item for item in path.rglob("*") if item.is_file()) if path.is_dir() else [path])
    return installed


def user_path(text):
    """Read a path argument as typed: expand ``~`` even when it was quoted, and undo a Finder
    drag typed inside quotes (backslash escapes, a trailing space) when the path as given
    does not exist."""
    typed = Path(os.path.expanduser(text))
    if typed.exists():
        return typed
    stripped = text.strip()
    candidates = [Path(os.path.expanduser(stripped)), Path(os.path.expanduser(re.sub(r"\\(.)", r"\1", stripped)))]
    return next((path for path in candidates if path.exists()),
                next((path for path in candidates if path.parent.exists()), candidates[0]))


def _where(folder):
    return str(folder) if folder.is_absolute() else f"{folder} (full path {folder.resolve()})"


def _near_miss(path):
    name = path.name.lower()
    if name.endswith(".icloud"):
        return "kept in iCloud Drive and not downloaded to this Mac; in Finder, choose Download Now for it"
    if name.endswith(".zip"):
        return "a zip archive; double-click it in Finder to unzip it"
    if name.endswith((".download", ".crdownload", ".part", ".partial")):
        return "a download that did not finish; download it again"
    if path.is_dir():
        return "a folder, not a file"
    return "not named eaglei_outages_YYYY.csv or eaglei_outages_YYYY.csv.gz; rename it if it is the annual file"


def find_annual(outage_dir):
    """Map each year to its annual file in ``outage_dir``, or explain what is wrong with the folder.

    Names match whatever their case. Near misses, such as iCloud placeholders, zip
    archives, unfinished downloads and subfolders holding the files, are listed with
    the fix when a year is missing.
    """
    try:
        names = sorted(os.listdir(outage_dir))
    except FileNotFoundError:
        raise ExtractError(f"The outage folder {_where(outage_dir)} does not exist. Check the path, or type "
                           "--outage-dir and a space, then drag the folder from Finder into Terminal.") from None
    except NotADirectoryError:
        raise ExtractError(f"--outage-dir must be the folder that holds the annual files, not a file: "
                           f"{outage_dir}") from None
    except PermissionError:
        raise ExtractError(f"Cannot read the folder {_where(outage_dir)}: permission denied. On a Mac, allow your "
                           "terminal app under System Settings > Privacy & Security > Files and Folders (or Full "
                           "Disk Access), then rerun.") from None
    annual, notes = {}, []
    for name in names:
        path = outage_dir / name
        match = ANNUAL_FILE.fullmatch(name)
        if match and path.is_file():
            year = int(match.group(1))
            if year in annual:
                raise ExtractError(f"Two annual files for {year} in {outage_dir}: {annual[year].name} and {name}. "
                                   "Keep one.")
            annual[year] = path
        elif name.startswith("._"):
            continue  # AppleDouble metadata that macOS writes on non-Mac drives
        elif NEAR_MISS.search(name):
            notes.append(f"{name}: {_near_miss(path)}")
        elif path.is_dir() and not name.startswith("."):
            try:
                nested = sum(1 for inner in os.listdir(path) if ANNUAL_FILE.fullmatch(inner))
            except OSError:
                nested = 0
            if nested:
                notes.append(f"{name}/ holds {nested} annual files; pass --outage-dir {shlex.quote(str(path))}")
    missing = sorted(set(SEASONS) - annual.keys())
    if missing:
        found = f"annual files for {sorted(annual)}" if annual else "no annual files"
        message = (f"Missing EAGLE-I annual files for {missing} in {_where(outage_dir)}. Each year needs a file "
                   f"named like eaglei_outages_{missing[0]}.csv or eaglei_outages_{missing[0]}.csv.gz; found {found}.")
        if notes:
            message += " Also found:\n" + "\n".join(f"  {note}" for note in notes)
        raise ExtractError(message)
    return annual


def check_own_folder(outage_dir):
    """Refuse the home folder, Downloads, Desktop or Documents, whose other files would reach the commit."""
    home = os.path.expanduser("~")
    if not os.path.isabs(home):
        return
    for name in GENERAL_FOLDERS:
        folder = os.path.join(home, name)
        if os.path.isdir(folder) and os.path.samefile(outage_dir, folder):
            raise ExtractError(f"{outage_dir} is a general folder: its other small files would be copied into the "
                               "extract as auxiliary files and committed. Move the EAGLE-I files (the annual "
                               "files and small release files such as MCC.csv) into a folder of their own, such as "
                               "outage_data in the project folder, and pass that folder.")


def _shown(path):
    try:
        return os.path.relpath(path)
    except ValueError:
        return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    results = root / "storm_join" / "results"
    default_roster = results / "roster.csv" if (results / "roster.csv").is_file() else results / "county_storm.csv"
    parser.add_argument("--outage-dir", type=user_path, default=root / "outage_data")
    parser.add_argument("--atcf-dir", type=user_path, default=root / "nhc_data" / "atcf")
    parser.add_argument("--roster", type=user_path, default=default_roster)
    parser.add_argument("--out", type=user_path, default=root / "storm_join" / "inputs")
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    parser.add_argument("--horizon-days", type=int, default=HORIZON_DAYS)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-malformed", type=int, default=0,
                        help="number of unparseable lines to accept across all files (default 0)")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    annual = find_annual(args.outage_dir)
    check_own_folder(args.outage_dir)
    headers = {year: read_header(path) for year, path in annual.items()}
    if not args.roster.is_file():
        raise ExtractError(f"Roster file {_where(args.roster)} not found.")

    keys, roster_rows = roster_days(args.roster, args.lookback_days, args.horizon_days)
    eaglei_dir, atcf_out = args.out / "eaglei", args.out / "atcf"
    staging, atcf_staging = args.out / "eaglei.partial", args.out / "atcf.partial"
    for directory in (staging, atcf_staging):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)
    installing = False
    try:
        print(f"Filtering A-decks in {args.atcf_dir}", flush=True)
        adeck_stats, _ = filter_adecks(args.atcf_dir, atcf_staging)
        print(f"  kept {adeck_stats['kept_lines']:,} of {adeck_stats['lines']:,} lines "
              f"from {adeck_stats['decks']} decks", flush=True)

        print(f"Scanning {len(annual)} EAGLE-I annual files with {args.jobs} processes "
              f"for {roster_rows:,} roster rows from {args.roster.name}", flush=True)
        year_stats, cut_off = scan_all(annual, headers, keys, staging, args.jobs)
        for year, stats in sorted(year_stats.items()):
            first, last = stats["first_quarter_hour"], stats["last_quarter_hour"]
            # Complete seasons only; the 2015-2021 release files end at Dec 31 00:00.
            if year in SEASONS[:-1] and (first is None or first > f"{year}-01-02" or last < f"{year}-12-30"):
                print(f"WARNING: {annual[year].name} covers only {first} to {last}, not the whole year. If its "
                      "download was cut short, download it again.", file=sys.stderr)
        malformed = sum(stats["malformed_lines"] for stats in year_stats.values())
        if malformed > args.max_malformed:
            print(f"ERROR: {malformed:,} lines could not be parsed, more than --max-malformed {args.max_malformed}. "
                  "Their records would read as zero customers out, so nothing was written.", file=sys.stderr)
            for year, stats in sorted(year_stats.items()):
                for example in stats["malformed_examples"]:
                    print(f"  {year}: {example}", file=sys.stderr)
            cut = [annual[year].name for year in sorted(cut_off) if cut_off[year]]
            if cut:
                print(f"The last line of {', '.join(cut)} is cut off, so the file is incomplete. Download it again "
                      "rather than raising --max-malformed.", file=sys.stderr)
            elif malformed <= SUGGEST_MAX_MALFORMED:
                print("If these lines are junk rather than outage records, rerun with --max-malformed "
                      f"{malformed}.", file=sys.stderr)
            else:
                print("So many unparseable lines means a file uses a layout or timestamp format this script does not "
                      "read, not a few junk lines. Check the examples above rather than raising --max-malformed.",
                      file=sys.stderr)
            return 2
        aux, skipped, ignored = copy_aux(args.outage_dir, staging / "aux")
        installing = True
        outputs = install(staging, eaglei_dir, GENERATED_FILE) + install(atcf_staging, atcf_out, GENERATED_DECK)
        installing = False
    finally:
        if installing:
            print(f"ERROR: installing the new extract failed partway. The finished scan is kept in {staging} "
                  f"and {atcf_staging}; move their contents into {eaglei_dir} and {atcf_out}, or rerun.",
                  file=sys.stderr)
        else:
            for directory in (staging, atcf_staging):
                if directory.exists():
                    shutil.rmtree(directory)

    manifest = {
        "extract_version": VERSION,
        "parameters": {"lookback_days": args.lookback_days, "horizon_days": args.horizon_days,
                       "techniques": [t.decode() for t in TECHNIQUES], "seasons": [SEASONS.start, SEASONS.stop - 1],
                       "max_malformed": args.max_malformed},
        "roster": {"file": args.roster.name, "rows": roster_rows, "sha256": sha256(args.roster)},
        "eaglei_years": {str(year): stats for year, stats in sorted(year_stats.items())},
        "atcf": adeck_stats,
        "aux_files": aux,
        "aux_files_skipped_over_50MB": skipped,
        "outputs": {path.relative_to(args.out).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                    for path in sorted(outputs)},
    }
    (eaglei_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    total = sum(path.stat().st_size for path in outputs)
    large = [path for path in outputs if path.stat().st_size > WARN_FILE_BYTES]
    print(f"Wrote {len(outputs)} files, {total / 1e6:.1f} MB in total, to {args.out}")
    if aux:
        print("Copied auxiliary files: " + ", ".join(item["file"] for item in aux))
    if skipped:
        print("Skipped auxiliary files over 50 MB: " + ", ".join(item["file"] for item in skipped))
    if ignored:
        print("Left out (not data files): " + ", ".join(ignored))
    if malformed:
        print(f"Accepted {malformed:,} unparseable lines (--max-malformed {args.max_malformed}).")
    if large:
        print("WARNING: these files exceed 95 MB and GitHub will reject them: "
              + ", ".join(str(path) for path in large), file=sys.stderr)
        return 1
    if any((folder / ".git").exists() for folder in (args.out.resolve(), *args.out.resolve().parents)):
        targets = " ".join(shlex.quote(_shown(path)) for path in (eaglei_dir, atcf_out))
        print(f'Next: git add {targets} && git commit -m "Update the EAGLE-I extract" && git push')
        print("If git push is rejected because the remote has new commits, run git pull --rebase, then git push.")
    return 0


if __name__ == "__main__":
    if sys.version_info < MIN_PYTHON:
        sys.exit(f"This script needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer, but {sys.executable} is "
                 f"Python {sys.version.split()[0]}. Install a current Python from python.org, or run it through "
                 "uv: uv run --python 3.13 python storm_join/extract_inputs.py ...")
    try:
        sys.exit(main())
    except ExtractError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun the same command to start again.", file=sys.stderr)
        sys.exit(130)
