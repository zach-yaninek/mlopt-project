"""Synthetic end-to-end checks for the compact input extractor."""

import csv
import gzip
import json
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
