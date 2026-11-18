"""The sidecar of a candidate features file (candidate_features.json next to candidate_features.csv).

candidate_features.py records the SHA-256 of the county_storm.csv it read and of the features file it wrote. Every
command that reads the features refuses them before any work when the sidecar names another table or another file,
and proceeds silently when there is no sidecar, as with the synthetic tables of the other tests.
"""

import csv
import json
import shutil

import pytest

from conftest import FIELDS, synthetic_candidate_features, synthetic_rows
from storm_join import allocation_backtest, neighbor_prediction, regression, rolling_evaluation
from storm_join import candidate_features as cf
from storm_join import rolling_robustness as rr


STALE = "Stale candidate features"
SMALL_GRIDS = {
    "knn": [{"k": 5}],
    "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
    "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 10}],
}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def folder(tmp_path):
    """A synthetic table and its features, written with their sidecar as candidate_features.py writes them."""
    table = write(tmp_path / "county_storm.csv", synthetic_rows(), FIELDS)
    cf.write_features(tmp_path / "candidate_features.csv", synthetic_candidate_features(read(table)), table)
    return tmp_path


def edit_table(folder):
    """Change one customers_served value, as a rebuild might, keeping every key."""
    rows = read(folder / "county_storm.csv")
    rows[0]["customers_served"] = str(int(rows[0]["customers_served"]) + 1)
    write(folder / "county_storm.csv", rows, FIELDS)


def edit_features(folder):
    """Change one parametric wind, keeping every key."""
    rows = read(folder / "candidate_features.csv")
    rows[0]["pw_peak_kt"] = str(float(rows[0]["pw_peak_kt"]) + 1)
    write(folder / "candidate_features.csv", rows, cf.COLUMNS)


def test_the_writer_records_both_hashes_and_the_row_count(folder, tmp_path):
    table, features = folder / "county_storm.csv", folder / "candidate_features.csv"
    sidecar = regression.features_sidecar(features)
    assert sidecar == folder / "candidate_features.json"
    record = json.loads(sidecar.read_text())
    assert record["input_sha256"] == regression.sha256(table)
    assert record["features_sha256"] == regression.sha256(features)
    assert record["rows"] == len(read(features)) == len(read(table))
    assert record["input"] == str(table.resolve()) and record["features"] == str(features.resolve())
    assert regression.check_candidate_features(table, features) == record
    # Writing again gives the same bytes: the sidecar holds no time stamp.
    before = sidecar.read_bytes()
    cf.write_features(features, synthetic_candidate_features(read(table)), table)
    assert sidecar.read_bytes() == before
    # Inside the project, paths are relative to its root, so a committed sidecar names no machine.
    assert cf.shown_path(regression.CANDIDATE_FEATURES) == "storm_join/results/candidate_features.csv"
    # A features file whose sidecar would be the file itself, or the input table, is refused.
    with pytest.raises(ValueError, match="would overwrite"):
        cf.write_features(tmp_path / "features.json", [], table)
    with pytest.raises(ValueError, match="would overwrite"):
        cf.write_features(tmp_path / "county_storm.tsv", [], tmp_path / "county_storm.json")


def test_the_check_passes_matching_files_and_files_without_a_sidecar(folder):
    table, features = folder / "county_storm.csv", folder / "candidate_features.csv"
    assert regression.check_candidate_features(table, features)["rows"] == len(read(table))
    regression.features_sidecar(features).unlink()
    assert regression.check_candidate_features(table, features) is None
    edit_table(folder)  # without a sidecar nothing is checked
    assert regression.check_candidate_features(table, features) is None


def test_the_check_refuses_features_built_from_another_table(folder):
    edit_table(folder)
    with pytest.raises(ValueError, match="built from a table with SHA-256") as error:
        regression.check_candidate_features(folder / "county_storm.csv", folder / "candidate_features.csv")
    assert "python -m storm_join.candidate_features" in str(error.value) and STALE in str(error.value)


def test_the_check_refuses_features_changed_after_they_were_built(folder):
    edit_features(folder)
    with pytest.raises(ValueError, match="changed after it was built") as error:
        regression.check_candidate_features(folder / "county_storm.csv", folder / "candidate_features.csv")
    assert "built from a table" not in str(error.value)
    assert f"--output {folder / 'candidate_features.csv'}" in str(error.value)


def test_the_check_refuses_an_unreadable_sidecar(folder):
    regression.features_sidecar(folder / "candidate_features.csv").write_text("not json")
    with pytest.raises(ValueError, match=STALE):
        regression.check_candidate_features(folder / "county_storm.csv", folder / "candidate_features.csv")


@pytest.mark.parametrize("stale", [edit_table, edit_features])
def test_every_command_refuses_stale_features_before_any_work(folder, monkeypatch, stale):
    for module in (rolling_evaluation, neighbor_prediction, allocation_backtest):
        monkeypatch.setattr(module, "GRIDS", SMALL_GRIDS)
    stale(folder)
    table, features, output = folder / "county_storm.csv", folder / "candidate_features.csv", folder / "out"
    runs = {
        "regression": lambda: regression.run(table, output, features_path=features),
        "regression C1": lambda: regression.run(table, output, candidate="C1", features_path=features),
        "neighbor_prediction": lambda: neighbor_prediction.run(table, output, features_path=features),
        "allocation_backtest": lambda: allocation_backtest.run(table, output, features_path=features),
        "rolling_evaluation": lambda: rolling_evaluation.run(table, output, seasons=(2024,), features_path=features),
        "load_splits": lambda: regression.load_splits(table, features),
    }
    for name, run in runs.items():
        with pytest.raises(ValueError, match=STALE):
            run()
        assert not output.exists(), name
    # The original design reads no candidate features, so a stale file does not concern it.
    assert regression.run(table, output, design="original")["feature_names"] == list(regression.FEATURE_NAMES)


def test_a_matching_sidecar_changes_nothing(folder, tmp_path):
    table, features = folder / "county_storm.csv", folder / "candidate_features.csv"
    checked = regression.run(table, tmp_path / "checked", features_path=features)
    regression.features_sidecar(features).unlink()
    unchecked = regression.run(table, tmp_path / "unchecked", features_path=features)
    assert checked == unchecked
    assert read(tmp_path / "checked" / "regression_predictions.csv") == read(
        tmp_path / "unchecked" / "regression_predictions.csv")


def test_robustness_refits_check_the_full_files_before_filtering(folder, tmp_path, monkeypatch):
    """The refits run on copies of the table and features without one storm, which have no sidecar, so the full
    files are checked first."""
    def reached(*args, **kwargs):
        raise RuntimeError("the refit ran")

    monkeypatch.setattr(rolling_evaluation, "run", reached)
    table, features = folder / "county_storm.csv", folder / "candidate_features.csv"
    storm = read(table)[0]["storm_id"]
    with pytest.raises(RuntimeError, match="the refit ran"):  # matching files pass the check
        rr.refit_without(table, storm, tmp_path / "refit", features_path=features)
    edit_features(folder)
    with pytest.raises(ValueError, match=STALE):
        rr.refit_without(table, storm, tmp_path / "refit", features_path=features)
    with pytest.raises(RuntimeError, match="the refit ran"):  # the original design reads no features
        rr.refit_without(table, storm, tmp_path / "refit", design="original", features_path=features)
    assert not (tmp_path / "refit").exists()


def test_candidate_features_main_writes_a_matching_sidecar(tmp_path, monkeypatch):
    """main() records the table it read; the parametric wind and the outage history are stubbed."""
    table = write(tmp_path / "county_storm.csv", synthetic_rows(), FIELDS)
    monkeypatch.setattr(cf.build, "read_counties", lambda: [])
    monkeypatch.setattr(cf.tracks, "read_best_tracks", lambda path, storm_ids=None: {})
    monkeypatch.setattr(cf, "peak_winds", lambda rows, counties: {(row["storm_id"], row["fips_code"]): 50.0
                                                                  for row in rows})
    monkeypatch.setattr(cf, "daily_outage_q90", lambda rows, eaglei, best_tracks, counties: {
        (row["storm_id"], row["fips_code"]): {"ha_q90_frac": 0.01, "ha_valid_days": 300, "ha_filled": 0,
                                              "own_exposure_start": None} for row in rows})
    output = tmp_path / "features" / "candidate_features.csv"
    monkeypatch.setattr("sys.argv", ["prog", "--input", str(table), "--output", str(output)])
    cf.main()
    record = regression.check_candidate_features(table, output)
    assert record["input_sha256"] == regression.sha256(table) and record["rows"] == len(read(table))
    assert sorted(path.name for path in output.parent.iterdir()) == ["candidate_features.csv",
                                                                     "candidate_features.json"]
    monkeypatch.setattr("sys.argv", ["prog", "--input", str(table), "--output", str(tmp_path / "features.json")])
    with pytest.raises(SystemExit, match="would overwrite"):
        cf.main()
    assert not (tmp_path / "features.json").exists()


def test_the_committed_features_match_the_committed_table():
    """storm_join/results/candidate_features.csv was built from the committed county_storm.csv and has not changed
    since; a rebuild of the table without rerunning candidate_features fails here, as every model command would."""
    features = regression.CANDIDATE_FEATURES
    if not regression.features_sidecar(features).exists():
        pytest.skip("results/candidate_features.json is not present")
    record = regression.check_candidate_features(regression.RESULTS / "county_storm.csv", features)
    assert record["rows"] == len(read(features))
    assert record["input"] == "storm_join/results/county_storm.csv"
    assert record["features"] == "storm_join/results/candidate_features.csv"


def test_a_copied_pair_still_checks(folder, tmp_path):
    """The check compares contents, not paths: a table and features copied together, sidecar included, still pass."""
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in ("county_storm.csv", "candidate_features.csv", "candidate_features.json"):
        shutil.copy(folder / name, copy / name)
    assert regression.check_candidate_features(copy / "county_storm.csv", copy / "candidate_features.csv")
