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
    Every quarter-hour record for each forecast-roster county from 35 days
    before to 14 days after its decision advisory. Rows are copied verbatim,
    except that a FIPS code missing its leading zero is padded.
``eaglei/county_day_YYYY.csv.gz``
    For every county and UTC day with any record, nationwide: the number of
    records, explicit zeros, and blank counts, and the daily maximum customers
    out (and total customers, in years whose files report them).
``eaglei/aux/``
    Small auxiliary files from the EAGLE-I release, such as modeled customer
    counts, copied unchanged.
``eaglei/MANIFEST.json``
    Sources, parameters, row counts, and output checksums.

The roster comes from ``storm_join/results/county_storm.csv``. The decision
rule and roster do not depend on outage data, so the windows cover any outcome
window ending within 14 days of the decision.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path


VERSION = 1
LOOKBACK_DAYS = 35
HORIZON_DAYS = 14
SEASONS = range(2015, 2026)
TECHNIQUES = (b"OFCL", b"OFCO", b"CARQ")
AUX_LIMIT_BYTES = 50 * 1024 * 1024
WARN_FILE_BYTES = 95 * 1024 * 1024
MISSING_TOKENS = {b"", b"na", b"nan", b"null", b"none"}
ANNUAL_FILE = re.compile(r"eaglei_outages_(\d{4})\.csv(\.gz)?$")
ADECK_FILE = re.compile(r"aal\d{2}(\d{4})\.dat\.gz$")
INVALID = -1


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


def roster_days(roster_path, lookback_days, horizon_days):
    """Return, per year, the county-day keys covered by any roster window."""
    by_year = defaultdict(set)
    rows = 0
    with open(roster_path, newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            rows += 1
            fips = row["fips_code"].strip().zfill(5).encode("ascii")
            issue = datetime.strptime(row["decision_issued_utc"], "%Y-%m-%dT%H:%M:%SZ")
            day = (issue - timedelta(days=lookback_days)).date()
            last = (issue + timedelta(days=horizon_days)).date()
            while day <= last:
                by_year[day.year].add(fips + day.isoformat().encode("ascii"))
                day += timedelta(days=1)
    if not rows:
        raise ValueError(f"No roster rows in {roster_path}")
    return by_year, rows


def parse_count(raw):
    """Return a nonnegative integer, None for a blank count, or INVALID."""
    if raw.isdigit():
        return int(raw)
    token = raw.lower()
    if token in MISSING_TOKENS:
        return None
    try:
        value = float(token)
    except ValueError:
        return INVALID
    if value != value or value < 0 or value != int(value):
        return INVALID
    return int(value)


def scan_year(path, year, keys, out_dir):
    """Stream one annual file once, writing roster windows and county-day totals."""
    opener = gzip.open if path.suffix == ".gz" else open
    window_path = out_dir / f"eaglei_outages_{year}.csv.gz"
    day_path = out_dir / f"county_day_{year}.csv.gz"
    window_tmp = window_path.with_suffix(".tmp")
    day_tmp = day_path.with_suffix(".tmp")
    days = {}
    stats = {"source": path.name, "source_bytes": path.stat().st_size, "lines": 0, "window_rows": 0,
             "malformed_lines": 0, "invalid_counts": 0, "padded_fips_lines": 0, "other_year_lines": 0}
    raw, window = gzip_writer(window_tmp)
    try:
        with opener(path, "rb") as source:
            header_line = source.readline()
            header = next(csv.reader([header_line.decode("utf-8-sig")]))
            if (header[:3] != ["fips_code", "county", "state"]
                    or header[3:4] not in (["customers_out"], ["sum"])
                    or header[4:] not in (["run_start_time"], ["run_start_time", "total_customers"])):
                raise ValueError(f"Unrecognized EAGLE-I header in {path.name}: {header}")
            stats["header"] = header
            tail = len(header) - 3
            has_total = tail == 3
            window.write(",".join(header).encode("ascii") + b"\n")
            for line in source:
                stats["lines"] += 1
                comma = line.find(b",")
                if comma == 5:
                    fips = line[:5]
                elif 0 < comma < 5 and line[:comma].isdigit():
                    fips = line[:comma].zfill(5)
                    line = fips + line[comma:]
                    stats["padded_fips_lines"] += 1
                else:
                    stats["malformed_lines"] += 1
                    continue
                fields = line.rsplit(b",", tail)
                if len(fields) != tail + 1:
                    stats["malformed_lines"] += 1
                    continue
                stamp = fields[2].strip()
                day = stamp[:10]
                if len(day) != 10 or day[4:5] != b"-" or day[7:8] != b"-":
                    stats["malformed_lines"] += 1
                    continue
                if day[:4] != str(year).encode("ascii"):
                    stats["other_year_lines"] += 1
                count = parse_count(fields[1].strip())
                if count == INVALID:
                    stats["invalid_counts"] += 1
                total = parse_count(fields[3].strip()) if has_total else None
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

    raw, out = gzip_writer(day_tmp)
    try:
        out.write(b"fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers\n")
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
    os.replace(window_tmp, window_path)
    os.replace(day_tmp, day_path)
    stats["county_days"] = len(days)
    stats["counties"] = len({key[:5] for key in days})
    return year, stats


def filter_adecks(atcf_dir, out_dir):
    """Keep official-forecast and initial-condition lines from each A-deck."""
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
    return stats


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--outage-dir", type=Path, default=root / "outage_data")
    parser.add_argument("--atcf-dir", type=Path, default=root / "nhc_data" / "atcf")
    parser.add_argument("--roster", type=Path, default=root / "storm_join" / "results" / "county_storm.csv")
    parser.add_argument("--out", type=Path, default=root / "storm_join" / "inputs")
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    parser.add_argument("--horizon-days", type=int, default=HORIZON_DAYS)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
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

    keys_by_year, roster_rows = roster_days(args.roster, args.lookback_days, args.horizon_days)
    eaglei_dir = args.out / "eaglei"
    eaglei_dir.mkdir(parents=True, exist_ok=True)

    print(f"Filtering A-decks in {args.atcf_dir}", flush=True)
    adeck_stats = filter_adecks(args.atcf_dir, args.out / "atcf")
    print(f"  kept {adeck_stats['kept_lines']:,} of {adeck_stats['lines']:,} lines from {adeck_stats['decks']} decks",
          flush=True)

    print(f"Scanning {len(annual)} EAGLE-I annual files with {args.jobs} processes", flush=True)
    year_stats = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(scan_year, path, year, keys_by_year.get(year, set()), eaglei_dir)
                   for year, path in sorted(annual.items())]
        for future in futures:
            year, stats = future.result()
            year_stats[year] = stats
            print(f"  {year}: {stats['lines']:,} lines, {stats['window_rows']:,} roster-window rows, "
                  f"{stats['county_days']:,} county-days, {stats['malformed_lines']:,} malformed", flush=True)

    aux, skipped = copy_aux(args.outage_dir, eaglei_dir / "aux")
    outputs = sorted(path for path in [*eaglei_dir.rglob("*"), *(args.out / "atcf").glob("*")]
                     if path.is_file() and path.name != "MANIFEST.json")
    manifest = {
        "extract_version": VERSION,
        "parameters": {"lookback_days": args.lookback_days, "horizon_days": args.horizon_days,
                       "techniques": [t.decode() for t in TECHNIQUES], "seasons": [SEASONS.start, SEASONS.stop - 1]},
        "roster": {"file": args.roster.name, "rows": roster_rows, "sha256": sha256(args.roster)},
        "eaglei_years": {str(year): stats for year, stats in sorted(year_stats.items())},
        "atcf": adeck_stats,
        "aux_files": aux,
        "aux_files_skipped_over_50MB": skipped,
        "outputs": {str(path.relative_to(args.out)): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                    for path in outputs},
    }
    (eaglei_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    total = sum(path.stat().st_size for path in outputs)
    large = [path for path in outputs if path.stat().st_size > WARN_FILE_BYTES]
    print(f"Wrote {len(outputs)} files, {total / 1e6:.1f} MB in total, to {args.out}")
    if aux:
        print("Copied auxiliary files: " + ", ".join(item["file"] for item in aux))
    if skipped:
        print("Skipped auxiliary files over 50 MB: " + ", ".join(item["file"] for item in skipped))
    if large:
        print("WARNING: these files exceed 95 MB and GitHub will reject them: "
              + ", ".join(str(path) for path in large), file=sys.stderr)
        return 1
    print("Next: git add storm_join/inputs/eaglei storm_join/inputs/atcf && git commit && git push")
    return 0


if __name__ == "__main__":
    sys.exit(main())
