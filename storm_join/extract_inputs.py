"""Extract the compact, committable inputs the storm join needs from the raw archives.

Run from the project root with Python 3.10 or newer. Only the standard library
is required, so no environment setup is needed:

    python storm_join/extract_inputs.py --outage-dir outage_data --atcf-dir nhc_data/atcf

The raw EAGLE-I annual CSVs are several GB each, too large for GitHub. This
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
    Small auxiliary files from the EAGLE-I release, such as modeled customer
    counts, copied unchanged.
``eaglei/MANIFEST.json``
    Sources, parameters, row counts, data time ranges, anomaly counts with
    examples, and output checksums.

A line whose FIPS code, field count, or timestamp cannot be parsed stops the
run, because a dropped record would otherwise read as zero customers out. Pass
``--max-malformed`` to accept a known number of such lines. Counts that are
not nonnegative integers are kept and reported; the build treats them as
unknown.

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
import os
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path


VERSION = 2
LOOKBACK_DAYS = 35
HORIZON_DAYS = 14
SEASONS = range(2015, 2026)
TECHNIQUES = (b"OFCL", b"OFCO", b"CARQ")
AUX_LIMIT_BYTES = 50 * 1024 * 1024
WARN_FILE_BYTES = 95 * 1024 * 1024
MISSING_TOKENS = frozenset({b"", b"na", b"nan", b"null", b"none"})
ANNUAL_FILE = re.compile(r"eaglei_outages_(\d{4})\.csv(\.gz)?$")
ADECK_FILE = re.compile(r"aal\d{2}(\d{4})\.dat\.gz$")
GENERATED_FILE = re.compile(r"((eaglei_outages|county_day|coverage)_\d{4}\.csv\.gz|.*\.tmp|MANIFEST\.json)$")
GENERATED_DECK = re.compile(r"(aal\d{6}\.dat\.gz|.*\.tmp)$")
INVALID = -1
QUARTERS = frozenset({b"00", b"15", b"30", b"45"})
HOURS = frozenset(b"%02d" % hour for hour in range(24))
EXAMPLES = 5
DAY_HEADER = b"fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers\n"
COVERAGE_HEADER = b"quarter_hour_utc,records\n"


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


def check_header(header, name):
    """Accept the documented EAGLE-I annual layouts."""
    if (header[:3] != ["fips_code", "county", "state"]
            or header[3:4] not in (["customers_out"], ["sum"])
            or header[4:] not in (["run_start_time"], ["run_start_time", "total_customers"])):
        raise ValueError(f"Unrecognized EAGLE-I header in {name}: {header}")
    return header


def read_header(path):
    """Read and validate the header row of an annual file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as source:
        header = next(csv.reader([source.readline().decode("utf-8-sig")]))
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
        raise ValueError(f"No roster rows in {roster_path}")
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


def quarter_hour(stamp, valid_days=None):
    """Return ``(b'YYYY-MM-DD HH:MM', aligned)`` for a UTC timestamp, or ``(None, False)``.

    A timestamp off the quarter-hour grid maps to the quarter hour containing
    it, with ``aligned`` false. ``valid_days`` caches date checks for speed.
    """
    day = stamp[:10]
    known = None if valid_days is None else valid_days.get(day)
    if known is None:
        try:
            known = len(day) == 10 and day[4:5] == b"-" and day[7:8] == b"-" and bool(
                date.fromisoformat(day.decode("ascii")))
        except (ValueError, UnicodeDecodeError):
            known = False
        if valid_days is not None:
            valid_days[day] = known
    if (known and len(stamp) == 19 and stamp[10:11] in (b" ", b"T") and stamp[11:13] in HOURS
            and stamp[13:14] == b":" and stamp[14:16] in QUARTERS and stamp[16:] == b":00"):
        return day + b" " + stamp[11:16], True
    try:
        moment = datetime.fromisoformat(stamp.decode("ascii"))
    except (ValueError, UnicodeDecodeError):
        return None, False
    if moment.utcoffset() not in (None, timedelta(0)):
        return None, False
    aligned = moment.minute % 15 == 0 and moment.second == 0 and moment.microsecond == 0
    floor = moment.replace(minute=moment.minute - moment.minute % 15, second=0, microsecond=0, tzinfo=None)
    return floor.strftime("%Y-%m-%d %H:%M").encode("ascii"), aligned


def _example(stats, key, line):
    examples = stats[key]
    if len(examples) < EXAMPLES:
        examples.append(line[:160].decode("utf-8", "replace").rstrip("\r\n"))


def scan_year(path, year, header, keys, out_dir):
    """Stream one annual file once, writing roster windows, county-day totals, and coverage."""
    opener = gzip.open if path.suffix == ".gz" else open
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
    raw, window = gzip_writer(window_path)
    try:
        with opener(path, "rb") as source:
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
                    stats["malformed_lines"] += 1
                    _example(stats, "malformed_examples", line)
                    continue
                fields = line.rsplit(b",", tail)
                if len(fields) != tail + 1:
                    stats["malformed_lines"] += 1
                    _example(stats, "malformed_examples", line)
                    continue
                slot, aligned = quarter_hour(fields[2].strip(), valid_days)
                if slot is None:
                    stats["malformed_lines"] += 1
                    _example(stats, "malformed_examples", line)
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
    return year, stats


def filter_adecks(atcf_dir, out_dir):
    """Write official-forecast and initial-condition lines from each A-deck into ``out_dir``."""
    decks = sorted(
        (path for path in Path(atcf_dir).glob("aal*.dat.gz")
         if ADECK_FILE.search(path.name) and int(ADECK_FILE.search(path.name).group(1)) in SEASONS),
        key=lambda path: path.name,
    )
    seasons = {int(ADECK_FILE.search(path.name).group(1)) for path in decks}
    if seasons != set(SEASONS):
        raise ValueError(f"Expected Atlantic A-decks for every season {SEASONS.start}-{SEASONS.stop - 1}, "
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
    """Copy small non-annual files, such as modeled customer counts."""
    copied, skipped = [], []
    for path in sorted(Path(outage_dir).iterdir()):
        if not path.is_file() or ANNUAL_FILE.search(path.name) or path.name.startswith("."):
            continue
        if path.stat().st_size > AUX_LIMIT_BYTES:
            skipped.append({"file": path.name, "bytes": path.stat().st_size})
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out_dir / path.name)
        copied.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)})
    return copied, skipped


def scan_all(annual, headers, keys, staging, jobs):
    """Scan every annual file in parallel, cancelling the rest if one fails."""
    year_stats = {}
    pool = ProcessPoolExecutor(max_workers=jobs)
    try:
        futures = [pool.submit(scan_year, path, year, headers[year], keys, staging)
                   for year, path in sorted(annual.items())]
        for future in futures:
            year, stats = future.result()
            year_stats[year] = stats
            span = f"{stats['first_quarter_hour']} to {stats['last_quarter_hour']}"
            print(f"  {year}: {stats['lines']:,} lines ({span}), {stats['window_rows']:,} roster-window rows, "
                  f"{stats['county_days']:,} county-days; malformed {stats['malformed_lines']:,}, "
                  f"invalid counts {stats['invalid_counts']:,}, misaligned {stats['misaligned_timestamps']:,}, "
                  f"other-year {stats['other_year_lines']:,}, padded FIPS {stats['padded_fips_lines']:,}",
                  flush=True)
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return year_stats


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    results = root / "storm_join" / "results"
    default_roster = results / "roster.csv" if (results / "roster.csv").is_file() else results / "county_storm.csv"
    parser.add_argument("--outage-dir", type=Path, default=root / "outage_data")
    parser.add_argument("--atcf-dir", type=Path, default=root / "nhc_data" / "atcf")
    parser.add_argument("--roster", type=Path, default=default_roster)
    parser.add_argument("--out", type=Path, default=root / "storm_join" / "inputs")
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    parser.add_argument("--horizon-days", type=int, default=HORIZON_DAYS)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--max-malformed", type=int, default=0,
                        help="number of unparseable lines to accept across all files (default 0)")
    args = parser.parse_args(argv)

    annual = {}
    for path in sorted(args.outage_dir.glob("eaglei_outages_*")):
        match = ANNUAL_FILE.search(path.name)
        if match:
            year = int(match.group(1))
            if year in annual:
                raise ValueError(f"Two annual files for {year}: {annual[year].name} and {path.name}")
            annual[year] = path
    missing = sorted(set(SEASONS) - annual.keys())
    if missing:
        raise ValueError(f"Missing EAGLE-I annual files for {missing} in {args.outage_dir}")
    headers = {year: read_header(path) for year, path in annual.items()}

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
        year_stats = scan_all(annual, headers, keys, staging, args.jobs)
        malformed = sum(stats["malformed_lines"] for stats in year_stats.values())
        if malformed > args.max_malformed:
            print(f"ERROR: {malformed:,} lines could not be parsed, more than --max-malformed {args.max_malformed}. "
                  "Their records would read as zero customers out, so nothing was written.", file=sys.stderr)
            for year, stats in sorted(year_stats.items()):
                for example in stats["malformed_examples"]:
                    print(f"  {year}: {example}", file=sys.stderr)
            print("If these lines are junk rather than outage records, rerun with --max-malformed "
                  f"{malformed}.", file=sys.stderr)
            return 2
        aux, skipped = copy_aux(args.outage_dir, staging / "aux")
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
    if malformed:
        print(f"Accepted {malformed:,} unparseable lines (--max-malformed {args.max_malformed}).")
    if large:
        print("WARNING: these files exceed 95 MB and GitHub will reject them: "
              + ", ".join(str(path) for path in large), file=sys.stderr)
        return 1
    print("Next: git add storm_join/inputs/eaglei storm_join/inputs/atcf && git commit && git push")
    return 0


if __name__ == "__main__":
    sys.exit(main())
