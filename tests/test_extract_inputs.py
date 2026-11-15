"""Synthetic end-to-end checks for the compact input extractor."""

import csv
import gzip
import json
import multiprocessing
import os
import shutil
import time
from pathlib import Path

import pytest

from storm_join import extract_inputs


ROSTER_FIELDS = ["storm_id", "fips_code", "decision_issued_utc"]


def write_annual(directory, year, rows, total_customers=False):
    header = "fips_code,county,state,customers_out,run_start_time"
    if total_customers:
        header += ",total_customers"
    lines = [header] + rows
    (directory / f"eaglei_outages_{year}.csv").write_bytes(("\r\n".join(lines) + "\r\n").encode())


def read_gzip_lines(path):
    with gzip.open(path, "rt", newline="") as stream:
        return stream.read().splitlines()


@pytest.fixture
def archive(tmp_path):
    outage_dir = tmp_path / "outage_data"
    atcf_dir = tmp_path / "atcf"
    outage_dir.mkdir()
    atcf_dir.mkdir()
    for year in range(2015, 2026):
        write_annual(outage_dir, year, [], total_customers=year >= 2024)
        with gzip.open(atcf_dir / f"aal01{year}.dat.gz", "wb") as stream:
            stream.write(
                f"AL, 01, {year}060100, 03, OFCL,   3, 250N,  800W,  50, 1000, TS,  34, NEQ,  60,  60,   0,  30\n"
                f"AL, 01, {year}060100, 03, AVNO,  12, 251N,  801W,  45, 1002, TS,  34, NEQ,   0,   0,   0,   0\n"
                f"AL, 01, {year}060100, 01, CARQ,   0, 249N,  799W,  50, 1000, TS,  34, NEQ,  60,  60,   0,  30\n"
                f"AL, 01, {year}060100, 03, OFCO,  12, 252N,  802W,  55,  998, TS,  34, NEQ,  70,  70,  20,  40\n"
                .encode()
            )
    # Roster: Baldwin AL (01003) decision 2020-09-12T03:00Z; Lee FL (12071) decision 2024-10-07T21:00Z.
    write_annual(outage_dir, 2020, [
        "1003,Baldwin,Alabama,23972,2020-09-16 02:45:00",          # unpadded FIPS, in window
        '01003,"Baldwin, County",Alabama,0,2020-09-16 03:00:00',   # quoted comma, explicit zero
        "01003,Baldwin,Alabama,,2020-09-16 03:15:00",               # blank count
        "01003,Baldwin,Alabama,12.0,2020-08-09 00:00:00",           # decimal, first lookback day
        "01003,Baldwin,Alabama,5,2020-08-07 23:45:00",              # before lookback: summary only
        "01003,Baldwin,Alabama,7,2020-09-26 23:45:00",              # last horizon day
        "01003,Baldwin,Alabama,8,2020-09-27 00:00:00",              # after horizon: summary only
        "48201,Harris,Texas,900,2020-09-16 03:00:00",               # not on the roster
        "48201,Harris,Texas,950,2020-09-16 03:15:00",
        "12086,Miami-Dade,Florida,40,2021-01-02 06:00:00",          # next year's date in this file
    ])
    write_annual(outage_dir, 2021, [
        "12086,Miami-Dade,Florida,55,2020-12-31 23:45:00",          # previous year's date in this file
        "12086,Miami-Dade,Florida,60,2021-01-01 00:00:00",
    ])
    write_annual(outage_dir, 2024, [
        "12071,Lee,Florida,273470,2024-10-10 05:45:00,550000",
        "12071,Lee,Florida,na,2024-10-10 06:00:00,550000",
        "12071,Lee,Florida,1000,2024-10-10 06:15:00,",
    ], total_customers=True)
    (outage_dir / "MCC.csv").write_text("County_FIPS,Customers\n12071,550000\n01003,120000\n")
    roster = tmp_path / "county_storm.csv"
    with roster.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ROSTER_FIELDS)
        writer.writeheader()
        writer.writerow({"storm_id": "AL192020", "fips_code": "01003", "decision_issued_utc": "2020-09-12T03:00:00Z"})
        writer.writerow({"storm_id": "AL142024", "fips_code": "12071", "decision_issued_utc": "2024-10-07T21:00:00Z"})
        writer.writerow({"storm_id": "AL302020", "fips_code": "12086", "decision_issued_utc": "2020-12-28T03:00:00Z"})
    return outage_dir, atcf_dir, roster, tmp_path / "inputs"


def test_extract_end_to_end(archive):
    outage_dir, atcf_dir, roster, out = archive
    status = extract_inputs.main([
        "--outage-dir", str(outage_dir), "--atcf-dir", str(atcf_dir),
        "--roster", str(roster), "--out", str(out), "--jobs", "2",
    ])
    assert status == 0

    window = read_gzip_lines(out / "eaglei" / "eaglei_outages_2020.csv.gz")
    assert window[0] == "fips_code,county,state,customers_out,run_start_time"
    body = window[1:]
    assert body[0] == "01003,Baldwin,Alabama,23972,2020-09-16 02:45:00"  # padded, CR stripped by reader
    assert any('"Baldwin, County"' in line for line in body)
    assert any(line.endswith("2020-08-09 00:00:00") for line in body)
    assert any(line.endswith("2020-09-26 23:45:00") for line in body)
    assert not any("2020-08-07" in line or "2020-09-27" in line or line.startswith("48201") for line in body)
    assert body[-1] == "12086,Miami-Dade,Florida,40,2021-01-02 06:00:00"  # routed by the record's own date
    assert len(body) == 6
    assert read_gzip_lines(out / "eaglei" / "eaglei_outages_2021.csv.gz")[1:] == [
        "12086,Miami-Dade,Florida,55,2020-12-31 23:45:00", "12086,Miami-Dade,Florida,60,2021-01-01 00:00:00"]

    days = list(csv.DictReader(read_gzip_lines(out / "eaglei" / "county_day_2020.csv.gz")))
    sept16 = {row["fips_code"]: row for row in days if row["date"] == "2020-09-16"}
    assert sept16["01003"] == {"fips_code": "01003", "date": "2020-09-16", "records": "3", "zero_records": "1",
                               "blank_records": "1", "max_customers_out": "23972", "max_total_customers": ""}
    assert sept16["48201"]["max_customers_out"] == "950"
    assert {row["date"] for row in days if row["fips_code"] == "01003"} == {
        "2020-08-07", "2020-08-09", "2020-09-16", "2020-09-26", "2020-09-27"}
    assert [row["date"] for row in days if row["fips_code"] == "12086"] == ["2021-01-02"]

    coverage = list(csv.DictReader(read_gzip_lines(out / "eaglei" / "coverage_2020.csv.gz")))
    by_slot = {row["quarter_hour_utc"]: int(row["records"]) for row in coverage}
    assert by_slot["2020-09-16 03:00"] == 2 and by_slot["2020-09-16 03:15"] == 2
    assert sum(by_slot.values()) == 10

    lee = list(csv.DictReader(read_gzip_lines(out / "eaglei" / "county_day_2024.csv.gz")))
    assert lee == [{"fips_code": "12071", "date": "2024-10-10", "records": "3", "zero_records": "0",
                    "blank_records": "1", "max_customers_out": "273470", "max_total_customers": "550000"}]
    assert read_gzip_lines(out / "eaglei" / "eaglei_outages_2024.csv.gz")[0].endswith(",total_customers")

    techniques = [line.split(",")[4].strip() for line in read_gzip_lines(out / "atcf" / "aal012022.dat.gz")]
    assert techniques == ["OFCL", "CARQ", "OFCO"]
    assert (out / "eaglei" / "aux" / "MCC.csv").read_text().startswith("County_FIPS")

    manifest = json.loads((out / "eaglei" / "MANIFEST.json").read_text())
    assert manifest["eaglei_years"]["2020"]["padded_fips_lines"] == 1
    assert manifest["eaglei_years"]["2020"]["window_rows"] == 6
    assert manifest["eaglei_years"]["2020"]["other_year_lines"] == 1
    assert manifest["eaglei_years"]["2020"]["first_quarter_hour"] == "2020-08-07 23:45"
    assert manifest["eaglei_years"]["2021"]["last_quarter_hour"] == "2021-01-01 00:00"
    assert manifest["roster"]["rows"] == 3
    assert "eaglei/coverage_2020.csv.gz" in manifest["outputs"] and "eaglei/aux/MCC.csv" in manifest["outputs"]
    assert all(len(item["sha256"]) == 64 for item in manifest["outputs"].values())


def test_extract_is_reproducible(archive):
    outage_dir, atcf_dir, roster, out = archive
    arguments = ["--outage-dir", str(outage_dir), "--atcf-dir", str(atcf_dir), "--roster", str(roster), "--jobs", "1"]
    extract_inputs.main([*arguments, "--out", str(out)])
    first = json.loads((out / "eaglei" / "MANIFEST.json").read_text())["outputs"]
    extract_inputs.main([*arguments, "--out", str(out.parent / "again")])
    second = json.loads((out.parent / "again" / "eaglei" / "MANIFEST.json").read_text())["outputs"]
    assert first == second


def test_missing_season_is_reported(archive):
    outage_dir, atcf_dir, roster, out = archive
    (outage_dir / "eaglei_outages_2019.csv").unlink()
    with pytest.raises(ValueError, match="2019"):
        extract_inputs.main(["--outage-dir", str(outage_dir), "--atcf-dir", str(atcf_dir),
                             "--roster", str(roster), "--out", str(out)])


def run(archive, *extra):
    outage_dir, atcf_dir, roster, out = archive
    return extract_inputs.main(["--outage-dir", str(outage_dir), "--atcf-dir", str(atcf_dir),
                                "--roster", str(roster), "--out", str(out), "--jobs", "1", *extra])


def test_malformed_lines_stop_the_run_unless_allowed(archive, capsys):
    outage_dir, _, _, out = archive
    write_annual(outage_dir, 2019, [
        "01003,Baldwin,Alabama,60000,9/16/2019 2:45",  # US date: unparseable
        "01003,Baldwin,Alabama,5,2019-09-16 03:00:00",
        "",
    ])
    assert run(archive) == 2
    assert "9/16/2019" in capsys.readouterr().err
    assert not (out / "eaglei").exists() and not (out / "eaglei.partial").exists()
    assert not (out / "atcf").exists() and not (out / "atcf.partial").exists()  # decks are staged too
    assert run(archive, "--max-malformed", "1") == 0
    manifest = json.loads((out / "eaglei" / "MANIFEST.json").read_text())
    assert manifest["eaglei_years"]["2019"]["malformed_lines"] == 1
    assert manifest["eaglei_years"]["2019"]["empty_lines"] == 1


def test_odd_counts_and_timestamps_are_reported_not_fatal(archive):
    outage_dir, _, _, out = archive
    write_annual(outage_dir, 2020, [
        "01003,Baldwin,Alabama,-3,2020-09-16 01:00:00",
        "01003,Baldwin,Alabama,inf,2020-09-16 01:15:00",
        "01003,Baldwin,Alabama,1e999,2020-09-16 01:30:00",
        "01003,Baldwin,Alabama,None,2020-09-16 01:45:00",
        "01003,Baldwin,Alabama,12.5,2020-09-16 02:00:00",
        "01003,Baldwin,Alabama,30,2020-09-16 02:47:00",          # off the quarter-hour grid
        "01003,Baldwin,Alabama,31,2020-09-16T03:00:00.000",       # ISO variant
    ])
    assert run(archive) == 0
    stats = json.loads((out / "eaglei" / "MANIFEST.json").read_text())["eaglei_years"]["2020"]
    assert stats["invalid_counts"] == 4 and stats["misaligned_timestamps"] == 1 and stats["malformed_lines"] == 0
    days = list(csv.DictReader(read_gzip_lines(out / "eaglei" / "county_day_2020.csv.gz")))
    assert days == [{"fips_code": "01003", "date": "2020-09-16", "records": "7", "zero_records": "0",
                     "blank_records": "1", "max_customers_out": "31", "max_total_customers": ""}]
    coverage = {row["quarter_hour_utc"]: row["records"]
                for row in csv.DictReader(read_gzip_lines(out / "eaglei" / "coverage_2020.csv.gz"))}
    assert coverage["2020-09-16 02:45"] == "1" and coverage["2020-09-16 03:00"] == "1"
    assert len(read_gzip_lines(out / "eaglei" / "eaglei_outages_2020.csv.gz")) == 8


def test_quarter_hour_and_count_parsing():
    assert extract_inputs.quarter_hour(b"2020-09-16 02:45:00") == (b"2020-09-16 02:45", True)
    assert extract_inputs.quarter_hour(b"2020-09-16 02:47:00") == (b"2020-09-16 02:45", False)
    assert extract_inputs.quarter_hour(b"2020-09-16T02:45:00+00:00") == (b"2020-09-16 02:45", True)
    assert extract_inputs.quarter_hour(b"2020-09-16 02:45:00-05:00") == (None, False)
    assert extract_inputs.quarter_hour(b"2020-02-30 02:45:00") == (None, False)
    assert extract_inputs.quarter_hour(b"9/16/2020 2:45") == (None, False)
    assert [extract_inputs.parse_count(raw) for raw in (b"12", b"12.0", b"", b"NA", b"None", b"-1", b"inf", b"2.5")] == [
        12, 12, None, None, None, extract_inputs.INVALID, extract_inputs.INVALID, extract_inputs.INVALID]


def test_rerun_replaces_stale_outputs(archive):
    _, _, _, out = archive
    assert run(archive) == 0
    stale = out / "eaglei" / "eaglei_outages_2013.csv.gz"
    stale.write_bytes(b"stale")
    (out / "eaglei" / "aux" / "old.csv").write_text("x")
    (out / "eaglei" / "notes.txt").write_text("keep")
    assert run(archive) == 0
    assert not stale.exists() and not (out / "eaglei" / "aux" / "old.csv").exists()
    assert (out / "eaglei" / "notes.txt").exists()
    outputs = json.loads((out / "eaglei" / "MANIFEST.json").read_text())["outputs"]
    assert not any("2013" in name or "old.csv" in name or "notes" in name for name in outputs)


def test_bad_header_fails_before_scanning(archive):
    outage_dir, _, _, out = archive
    (outage_dir / "eaglei_outages_2017.csv").write_text("fips,county,state,customers_out,run_start_time\n")
    with pytest.raises(ValueError, match="Unrecognized EAGLE-I header in eaglei_outages_2017.csv"):
        run(archive)
    assert not (out / "eaglei").exists()


def test_failed_install_keeps_the_finished_scan(archive, monkeypatch, capsys):
    _, _, _, out = archive
    assert run(archive) == 0
    replace, calls = extract_inputs.os.replace, []

    def flaky(source, destination):
        if Path(destination).parent == out / "eaglei":  # fail on the third file moved into place
            calls.append(destination)
            if len(calls) == 3:
                raise PermissionError("file in use")
        return replace(source, destination)

    monkeypatch.setattr(extract_inputs.os, "replace", flaky)
    with pytest.raises(PermissionError):
        run(archive)
    assert "finished scan is kept" in capsys.readouterr().err
    assert any((out / "eaglei.partial").iterdir())
    assert not (out / "eaglei" / "MANIFEST.json").exists()  # no manifest describing a half-installed extract
    monkeypatch.setattr(extract_inputs.os, "replace", replace)
    assert run(archive) == 0 and not (out / "eaglei.partial").exists()
    assert (out / "eaglei" / "MANIFEST.json").exists()


# One classification per shape on every supported Python. datetime.fromisoformat, which the
# extractor used before, rejected the "3.11+" shapes on Python 3.9 and 3.10 (Apple's python3 is
# 3.9) and accepted 24:00 only on 3.14.
ALIGNED_0300 = (b"2020-09-16 03:00", True)
TIMESTAMP_SHAPES = [
    (b"2020-09-16 03:00:00", ALIGNED_0300),                     # as released (fast path)
    (b"2020-09-16T03:00:00", ALIGNED_0300),
    (b"2020-09-16t03:00:00", ALIGNED_0300),
    (b"2020-09-16 03:00", ALIGNED_0300),                        # Excel re-save
    (b"2020-09-16 03", ALIGNED_0300),
    (b"2020-09-16", (b"2020-09-16 00:00", True)),                # date only
    (b"2020-09-16 03:00:00.000", ALIGNED_0300),
    (b"2020-09-16 03:00:00.000000", ALIGNED_0300),
    (b"2020-09-16 03:00:00.0", ALIGNED_0300),                   # 3.11+: java.sql.Timestamp, Hive
    (b"2020-09-16 03:00:00.00", ALIGNED_0300),                  # 3.11+
    (b"2020-09-16 03:00:00.0000000", ALIGNED_0300),             # 3.11+: SQL Server datetime2
    (b"2020-09-16 03:00:00.000000000", ALIGNED_0300),           # 3.11+: nanoseconds
    (b"2020-09-16T03:00:00Z", ALIGNED_0300),                    # 3.11+: R fwrite, Java Instant
    (b"2020-09-16 03:00:00Z", ALIGNED_0300),                    # 3.11+
    (b"2020-09-16T03:00:00.000Z", ALIGNED_0300),                # 3.11+: JavaScript, Spark
    (b"2020-09-16T03:00:00.0000000Z", ALIGNED_0300),            # 3.11+: .NET
    (b"2020-09-16 03:00Z", ALIGNED_0300),                       # 3.11+
    (b"2020-09-16 03:00:00+00", ALIGNED_0300),                  # 3.11+: PostgreSQL timestamptz
    (b"2020-09-16 03:00:00+0000", ALIGNED_0300),                # 3.11+: strftime %z
    (b"2020-09-16T03:00:00.000+0000", ALIGNED_0300),            # 3.11+: Jackson
    (b"2020-09-16 03:00:00 +0000", ALIGNED_0300),               # 3.11+
    (b"2020-09-16 03:00:00.0000000 +00:00", ALIGNED_0300),      # 3.11+: SQL Server datetimeoffset
    (b"2020-09-16 03:00:00.0+00:00", ALIGNED_0300),             # 3.11+
    (b"2020-09-16 03:00:00+00:00", ALIGNED_0300),
    (b"2020-09-16 03:00:00-00:00", ALIGNED_0300),
    (b"2020-09-16 03:00:00 +00:00", ALIGNED_0300),
    (b"2020-09-16 03:00:00+00:00:00", ALIGNED_0300),
    (b"2020-09-16 03:00:00.0000001", ALIGNED_0300),             # truncated to microseconds, as 3.11+ did
    (b"2020-09-16 03:00:00.5", (b"2020-09-16 03:00", False)),    # 3.11+
    (b"2020-09-16 03:00:00.5+00", (b"2020-09-16 03:00", False)),  # 3.11+
    (b"2020-09-16 02:59:59.9999999", (b"2020-09-16 02:45", False)),  # 3.11+; truncated, not rounded up
    (b"2020-09-16 02:47:13", (b"2020-09-16 02:45", False)),
    (b"2020-12-31 23:59:59", (b"2020-12-31 23:45", False)),
    (b"0999-01-01 00:07:00", (b"0999-01-01 00:00", False)),      # strftime gave 999-01-01 on Linux
    (b"2020-09-16 24:00:00", (None, False)),                     # 3.14 read this as the next day
    (b"2020-12-31 24:00", (None, False)),                        # 3.14 moved this into the next year
    (b"2020-09-16 23:59:60", (None, False)),
    (b"2020-02-30 03:00:00", (None, False)),
    (b"2020-09-16 03:00:00-05:00", (None, False)),               # local time, not UTC
    (b"2020-09-16 03:00:00+0100", (None, False)),
    (b"2020-09-16 03:00:00 UTC", (None, False)),
    (b"2020-09-16T03:00:00z", (None, False)),
    (b"20200916T030000", (None, False)),                         # 3.11+ read ISO basic format
    (b"2020-W38-3 03:00:00", (None, False)),                     # 3.11+ read ISO week dates
    (b"1420070400000", (None, False)),                           # 3.11+ read epoch ms as 1420-07-04
    (b"2020-09-16T030000", (None, False)),
    (b"2020-09-16 03.5", (None, False)),                         # 3.11-3.13 read this as 03:00:00.5
    (b"2020-09-16 03:00.000", (None, False)),
    (b"2020-09-16_03:00:00", (None, False)),                     # any separator was accepted before
    (b"2020-09-16 03:00:00\x00", (None, False)),
    (b"2020-09-16 03:00:00,000", (None, False)),                 # a comma splits the CSV field anyway
    (b"9/16/2020 3:00", (None, False)),
    (b"2020/09/16 03:00:00", (None, False)),
    (b"2020-09-16 3:00:00", (None, False)),
    (b'"2020-09-16 03:00:00"', (None, False)),
]


@pytest.mark.parametrize("stamp,expected", TIMESTAMP_SHAPES, ids=[repr(s)[2:-1] for s, _ in TIMESTAMP_SHAPES])
def test_timestamp_shapes_parse_the_same_on_every_python(stamp, expected):
    assert extract_inputs.quarter_hour(stamp) == expected
    assert extract_inputs.quarter_hour(stamp, {}) == expected


def test_iso_timestamps_give_the_same_extract_as_canonical_ones(archive):
    outage_dir, _, _, out = archive
    instants = ["2020-09-16 02:45:00", "2020-09-16 03:00:00", "2020-09-16 03:15:00", "2020-09-16 03:30:00",
                "2020-09-16 03:45:00", "2020-09-16 04:00:00"]
    variants = ["2020-09-16T02:45:00Z", "2020-09-16 03:00:00+00", "2020-09-16T03:15:00.000Z",
                "2020-09-16 03:30:00.0", "2020-09-16 03:45:00.0000000 +00:00", "2020-09-16 04:00:00+0000"]
    results = []
    for stamps in (instants, variants):
        write_annual(outage_dir, 2020, [f"01003,Baldwin,Alabama,{index},{stamp}" for index, stamp in enumerate(stamps)])
        assert run(archive) == 0
        stats = json.loads((out / "eaglei" / "MANIFEST.json").read_text())["eaglei_years"]["2020"]
        assert stats["malformed_lines"] == 0 and stats["misaligned_timestamps"] == 0 and stats["window_rows"] == 6
        results.append([read_gzip_lines(out / "eaglei" / f"{kind}_2020.csv.gz") for kind in ("county_day", "coverage")])
    assert results[0] == results[1]


def test_quoted_tilde_and_finder_drag_paths_are_understood(archive, tmp_path, monkeypatch):
    outage_dir, atcf_dir, roster, _ = archive
    monkeypatch.setenv("HOME", str(tmp_path))
    dragged = atcf_dir.rename(tmp_path / "A decks")
    cwd = tmp_path / "project"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    status = extract_inputs.main([
        "--outage-dir", "~/outage_data",                      # zsh leaves ~ alone inside quotes
        "--atcf-dir", str(tmp_path / "A\\ decks") + " ",      # a Finder drag typed inside quotes
        "--roster", str(roster), "--out", "~/extract", "--jobs", "1",
    ])
    assert status == 0 and dragged.is_dir()
    assert (tmp_path / "extract" / "eaglei" / "MANIFEST.json").exists()
    assert not any(cwd.iterdir())                             # no folder literally named ~
    assert extract_inputs.user_path("~/outage_data") == outage_dir


def test_missing_years_list_near_misses(archive):
    outage_dir, _, _, _ = archive
    for year in (2015, 2016, 2017, 2018):
        (outage_dir / f"eaglei_outages_{year}.csv").unlink()
    (outage_dir / ".eaglei_outages_2015.csv.icloud").write_bytes(b"bplist00")
    (outage_dir / "eaglei_outages_2016.csv.zip").write_bytes(b"PK\x03\x04")
    (outage_dir / "eaglei_outages_2017 (1).csv").write_text("fips_code,county,state,sum,run_start_time\n")
    (outage_dir / "eaglei_outages_2018.csv.download").mkdir()
    (outage_dir / "._eaglei_outages_2019.csv").write_bytes(b"\x00\x05\x16\x07")   # AppleDouble, not a near miss
    (outage_dir / "release").mkdir()
    write_annual(outage_dir / "release", 2018, [])
    with pytest.raises(ValueError) as caught:
        run(archive)
    message = str(caught.value)
    assert "Missing EAGLE-I annual files for [2015, 2016, 2017, 2018]" in message
    assert "found annual files for [2019, 2020, 2021, 2022, 2023, 2024, 2025]" in message
    assert ".eaglei_outages_2015.csv.icloud: kept in iCloud Drive" in message
    assert "eaglei_outages_2016.csv.zip: a zip archive" in message
    assert "eaglei_outages_2017 (1).csv: not named" in message
    assert "eaglei_outages_2018.csv.download: a download that did not finish" in message
    assert "release/ holds 1 annual files; pass --outage-dir" in message
    assert "._eaglei" not in message


def test_annual_names_match_whatever_their_case(archive):
    outage_dir, _, _, out = archive
    (outage_dir / "eaglei_outages_2016.csv").rename(outage_dir / "EAGLEI_OUTAGES_2016.CSV")
    source = outage_dir / "eaglei_outages_2017.csv"
    with gzip.open(outage_dir / "Eaglei_Outages_2017.CSV.GZ", "wb") as stream:
        stream.write(source.read_bytes())
    source.unlink()
    assert run(archive) == 0
    years = json.loads((out / "eaglei" / "MANIFEST.json").read_text())["eaglei_years"]
    assert years["2016"]["source"] == "EAGLEI_OUTAGES_2016.CSV" and years["2017"]["source"] == "Eaglei_Outages_2017.CSV.GZ"
    assert (out / "eaglei" / "eaglei_outages_2017.csv.gz").exists()
    write_annual(outage_dir, 2016, [])                          # eaglei_outages_2016.csv next to the upper-case one
    (outage_dir / "eaglei_outages_2016.csv").rename(outage_dir / "eaglei_outages_2016.csv.gz.tmp")
    with gzip.open(outage_dir / "eaglei_outages_2016.csv.gz", "wb") as stream:
        stream.write((outage_dir / "eaglei_outages_2016.csv.gz.tmp").read_bytes())
    with pytest.raises(ValueError, match="Two annual files for 2016"):
        run(archive)


def test_unreadable_or_wrong_folders_are_explained(archive, monkeypatch):
    outage_dir, _, _, out = archive
    listdir = os.listdir

    def denied(path="."):
        if Path(path) == outage_dir:
            raise PermissionError(1, "Operation not permitted", str(path))
        return listdir(path)

    monkeypatch.setattr(extract_inputs.os, "listdir", denied)
    with pytest.raises(ValueError, match="Privacy & Security"):
        run(archive)
    monkeypatch.setattr(extract_inputs.os, "listdir", listdir)
    shutil.move(str(outage_dir), str(outage_dir.parent / "moved"))
    with pytest.raises(ValueError, match="does not exist"):
        run(archive)
    outage_dir.mkdir()
    (outage_dir / "eaglei_outages_2015.csv").write_text("x")
    with pytest.raises(ValueError, match="not a file"):
        extract_inputs.find_annual(outage_dir / "eaglei_outages_2015.csv")
    assert not out.exists()


def test_empty_and_damaged_annual_files_are_named(archive):
    outage_dir, _, _, out = archive
    (outage_dir / "eaglei_outages_2019.csv").write_bytes(b"")
    with pytest.raises(ValueError, match="eaglei_outages_2019.csv is empty"):
        run(archive)
    write_annual(outage_dir, 2019, [])
    rows = [f"{1001 + index % 900:05d},County {index},State,{index * 7919 % 100003},2018-0{1 + index % 9}-"
            f"{10 + index % 18} {index % 24:02d}:{15 * (index % 4):02d}:00" for index in range(30000)]
    payload = ("fips_code,county,state,sum,run_start_time\n" + "\n".join(rows) + "\n").encode()
    damaged = outage_dir / "eaglei_outages_2018.csv.gz"
    damaged.write_bytes(gzip.compress(payload)[: len(gzip.compress(payload)) // 2])   # header intact, end missing
    (outage_dir / "eaglei_outages_2018.csv").unlink()
    with pytest.raises(ValueError, match=r"eaglei_outages_2018\.csv\.gz failed with EOFError"):
        run(archive)
    assert not (out / "eaglei").exists() and not (out / "eaglei.partial").exists()


def test_cut_off_or_unreadable_files_do_not_invite_max_malformed(archive, capsys):
    outage_dir, _, _, out = archive
    (outage_dir / "eaglei_outages_2019.csv").write_bytes(
        b"fips_code,county,state,sum,run_start_time\n01003,Baldwin,Alabama,5,2019-09-16 03:00:00\n12086,Miami-Da")
    assert run(archive) == 2
    err = capsys.readouterr().err
    assert "eaglei_outages_2019.csv is cut off" in err and "rerun with --max-malformed" not in err
    write_annual(outage_dir, 2019, [f"01003,Baldwin,Alabama,5,9/16/2019 {hour % 24}:00" for hour in range(1001)])
    assert run(archive) == 2
    err = capsys.readouterr().err
    assert "layout or timestamp format" in err and "rerun with --max-malformed" not in err
    assert not (out / "eaglei").exists()


def test_partial_seasons_are_flagged(archive, capsys):
    outage_dir, _, _, _ = archive
    write_annual(outage_dir, 2017, ["01003,Baldwin,Alabama,5,2017-01-01 00:00:00", "01003,Baldwin,Alabama,5,2017-12-31 00:00:00"])
    assert run(archive) == 0
    err = capsys.readouterr().err
    assert "WARNING: eaglei_outages_2020.csv covers only 2020-08-07 23:45 to 2021-01-02 06:00" in err
    assert "eaglei_outages_2017.csv covers" not in err           # the release's complete years end Dec 31 00:00
    assert "eaglei_outages_2025.csv covers" not in err           # the current season may end early


def test_aux_copies_data_files_only_and_general_folders_are_refused(archive, monkeypatch, capsys):
    outage_dir, _, _, out = archive
    (outage_dir / "DQI_processing.R").write_text("# release script\n")
    (outage_dir / "2024 Tax Return.pdf").write_bytes(b"%PDF-1.7")
    (outage_dir / "IMG_0423.HEIC").write_bytes(b"\x00\x00\x00\x18ftypheic")
    (outage_dir / "eaglei_outages_2017 (1).csv").write_text("fips_code,county,state,sum,run_start_time\n")
    (outage_dir / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    assert run(archive) == 0
    assert sorted(path.name for path in (out / "eaglei" / "aux").iterdir()) == ["DQI_processing.R", "MCC.csv"]
    assert "Left out (not data files): 2024 Tax Return.pdf, IMG_0423.HEIC" in capsys.readouterr().out
    manifest = json.loads((out / "eaglei" / "MANIFEST.json").read_text())
    assert [item["file"] for item in manifest["aux_files"]] == ["DQI_processing.R", "MCC.csv"]
    downloads = outage_dir.rename(outage_dir.parent / "Downloads")
    monkeypatch.setenv("HOME", str(downloads.parent))
    with pytest.raises(ValueError, match="general folder"):
        extract_inputs.main(["--outage-dir", str(downloads), "--atcf-dir", str(archive[1]), "--roster", str(archive[2]),
                             "--out", str(out)])


def test_next_step_commits_with_a_message_from_the_current_folder(archive, monkeypatch, capsys):
    outage_dir, atcf_dir, roster, out = archive
    assert run(archive) == 0
    assert "git add" not in capsys.readouterr().out             # the output is not in a git work tree
    repo = out.parent / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.chdir(repo)
    assert extract_inputs.main(["--outage-dir", str(outage_dir), "--atcf-dir", str(atcf_dir), "--roster", str(roster),
                                "--out", "storm_join/inputs", "--jobs", "1"]) == 0
    assert ('Next: git add storm_join/inputs/eaglei storm_join/inputs/atcf && git commit -m '
            '"Update the EAGLE-I extract" && git push') in capsys.readouterr().out


def _scan_slowly(path, year, header, keys, out_dir):
    """Stand-in for scan_year: the first year is quick, the rest would take a minute."""
    if year != 2015:
        time.sleep(60)
    return year, {"lines": 0, "first_quarter_hour": None, "last_quarter_hour": None, "window_rows": 0,
                  "county_days": 0, "malformed_lines": 0, "invalid_counts": 0, "misaligned_timestamps": 0,
                  "other_year_lines": 0, "padded_fips_lines": 0}, False


def _scan_and_die(path, year, header, keys, out_dir):
    """Stand-in for scan_year whose worker process dies, as if killed for lack of memory."""
    os._exit(1)


def test_ctrl_c_stops_every_worker_at_once(archive, monkeypatch):
    outage_dir, _, _, _ = archive
    annual = extract_inputs.find_annual(outage_dir)
    headers = {year: extract_inputs.read_header(path) for year, path in annual.items()}
    monkeypatch.setattr(extract_inputs, "scan_year", _scan_slowly)

    def interrupt(*args, **kwargs):                             # Ctrl-C as the first year is reported
        raise KeyboardInterrupt

    monkeypatch.setattr(extract_inputs, "print", interrupt, raising=False)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        extract_inputs.scan_all(annual, headers, set(), outage_dir.parent, 4)
    assert time.monotonic() - started < 30 and not multiprocessing.active_children()


def test_a_worker_that_dies_is_reported_not_waited_on(archive, monkeypatch):
    _, _, _, out = archive
    monkeypatch.setattr(extract_inputs, "scan_year", _scan_and_die)
    started = time.monotonic()
    with pytest.raises(ValueError, match="worker process stopped unexpectedly"):
        run(archive)
    assert time.monotonic() - started < 30 and not multiprocessing.active_children()
    assert not (out / "eaglei.partial").exists()
