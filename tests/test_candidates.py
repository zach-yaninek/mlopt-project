"""Plumbing for the pre-registered forecast candidates (storm_join/forecast_candidates_plan.json).

Synthetic tables only: the registry, candidate columns and their fit-time fill, the log1p Ridge, candidate runs
of the rolling evaluation against the no-candidate run, the fixed-split models, and the output guards.
"""

import csv
import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from conftest import FIELDS, synthetic_rows, write_candidate_features
from storm_join import allocation_backtest, neighbor_prediction, regression, rolling_evaluation
from storm_join.baselines import storm_slices
from storm_join.regression import CANDIDATES, Design, Log1pRidge


SMALL_GRIDS = {
    "knn": [{"k": 5}, {"k": 10}],
    "tree": [{"max_depth": 2, "min_samples_leaf": 5}, {"max_depth": 3, "min_samples_leaf": 3}],
    "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
}
SEASONS = (2023, 2024)
CHANGED_BY_FEATURES = ("ridge", "quantile", "knn", "tree", "rf", "storm_scenarios", "cvar_80", "cvar_90", "cvar_95",
                       "robust")
UNCHANGED = ("unconditional", "size_only", "practitioner")

# The pre-change rolling evaluation (commit 658783d) on the synthetic table with SMALL_GRIDS, bandwidths (None, 1.0),
# gammas (1, 2) and test seasons 2023-2024: per setting, summed fleets, the mean oracle loss and every policy's mean
# storm loss; summed squared primary-setting crews per policy; the frontier and whole-crew mean losses.
PRE_CHANGE_SELECTIONS = {
    "2023": {"ridge": {"alpha": 0.3}, "knn": {"k": 5}, "tree": {"max_depth": 3, "min_samples_leaf": 3},
             "rf": {"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20},
             "bandwidth": None, "gamma": 1, "quantile_alpha": 0.1},
    "2024": {"ridge": {"alpha": 0.01}, "knn": {"k": 5}, "tree": {"max_depth": 2, "min_samples_leaf": 5},
             "rf": {"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20},
             "bandwidth": None, "gamma": 1, "quantile_alpha": 0.001},
}
PRE_CHANGE_SETTINGS = {
    "primary": {
        "fleet": 116.3565476355989, "oracle": 262.99096824293406, "unconditional": 274.5890824568252,
        "size_only": 265.9863496855867, "practitioner": 267.7312119765036, "ridge": 266.6893373547572,
        "quantile": 266.90214614777454, "knn": 267.5129345796908, "tree": 268.8087728846986,
        "rf": 266.71620686114824, "storm_scenarios": 267.8702547855717, "cvar_80": 268.0877547256112,
        "cvar_90": 267.8702547855717, "cvar_95": 267.8702547855717, "robust": 267.8702547855717,
    },
    "fleet_10pct": {
        "fleet": 46.542619054239566, "oracle": 309.53358729717365, "unconditional": 311.89804557454596,
        "size_only": 310.5009586826115, "practitioner": 310.7717983440544, "ridge": 311.005717056913,
        "quantile": 311.09805845910984, "knn": 311.29373029069035, "tree": 311.8715226864936, "rf": 311.17924234992,
        "storm_scenarios": 309.986340755294, "cvar_80": 310.8064145493002, "cvar_90": 309.986340755294,
        "cvar_95": 309.986340755294, "robust": 309.986340755294,
    },
    "fleet_50pct": {
        "fleet": 232.7130952711978, "oracle": 185.41993648586813, "unconditional": 238.0915241902882,
        "size_only": 201.86552175014222, "practitioner": 208.5484308914282, "ridge": 193.4397460965977,
        "quantile": 193.77768885984008, "knn": 205.67079665729054, "tree": 197.72247071422416,
        "rf": 193.95631939420446, "storm_scenarios": 198.91773457737284, "cvar_80": 203.11886228350565,
        "cvar_90": 198.91698264028102, "cvar_95": 198.91773457737284, "robust": 198.91773457737284,
    },
    "fleet_100pct": {
        "fleet": 465.4261905423956, "oracle": 42.297921216662886, "unconditional": 216.23337425934173,
        "size_only": 124.07801177498682, "practitioner": 139.3745344823461, "ridge": 84.83124609631501,
        "quantile": 71.52337889557501, "knn": 131.8751464424072, "tree": 68.88777973055318, "rf": 60.93272665741436,
        "storm_scenarios": 104.05570773407878, "cvar_80": 121.15779929948614, "cvar_90": 119.52767435467177,
        "cvar_95": 108.01701013205553, "robust": 107.54663651759881,
    },
    "ratio_2": {
        "fleet": 116.3565476355989, "oracle": 131.49548412146703, "unconditional": 138.1361486053234,
        "size_only": 133.05087014069917, "practitioner": 134.03071249230044, "ridge": 133.34647314862607,
        "quantile": 133.50645209171896, "knn": 133.7686281751419, "tree": 134.4043864423493,
        "rf": 133.35810343057412, "storm_scenarios": 134.0170347394636, "cvar_80": 134.16538225993614,
        "cvar_90": 134.0170347394636, "cvar_95": 134.0170347394636, "robust": 134.0170347394636,
    },
    "ratio_9": {
        "fleet": 116.3565476355989, "oracle": 591.7296785466017, "unconditional": 615.7214170855799,
        "size_only": 598.3250485478056, "practitioner": 601.9824606870114, "ridge": 600.0464978700849,
        "quantile": 599.6964890223678, "knn": 601.8737005910631, "tree": 604.8197389905719, "rf": 600.1114654375834,
        "storm_scenarios": 602.5033049008422, "cvar_80": 602.9378608738937, "cvar_90": 602.5033049008422,
        "cvar_95": 602.5033049008422, "robust": 602.5033049008422,
    },
    "fixed_25_cpc_500": {
        "fleet": 150.0, "oracle": 581.124, "unconditional": 596.9198333333334, "size_only": 584.3622954988977,
        "practitioner": 586.442742979829, "ridge": 585.9459619153976, "quantile": 586.2484543455072,
        "knn": 590.5567254179508, "tree": 590.280350571032, "rf": 588.9692575857226,
        "storm_scenarios": 585.6069696911741, "cvar_80": 587.2360573743077, "cvar_90": 585.6069696911741,
        "cvar_95": 585.6069696911741, "robust": 585.6069696911741,
    },
    "fixed_25_cpc_1000": {
        "fleet": 150.0, "oracle": 240.562, "unconditional": 266.39283333333333, "size_only": 252.35893244387864,
        "practitioner": 252.2598266329529, "ridge": 250.20472710808312, "quantile": 248.6952736282343,
        "knn": 256.7005329835806, "tree": 252.82857080339215, "rf": 247.59925133098474,
        "storm_scenarios": 253.70932848626748, "cvar_80": 253.76339372479455, "cvar_90": 253.72918775234496,
        "cvar_95": 253.70932848626748, "robust": 253.70932848626748,
    },
    "fixed_25_cpc_2000": {
        "fleet": 150.0, "oracle": 82.156, "unconditional": 114.69266666666665, "size_only": 98.73239397501902,
        "practitioner": 102.82117834365464, "ridge": 97.50371242963416, "quantile": 92.64476472937854,
        "knn": 99.8489246315109, "tree": 94.84407266857244, "rf": 91.0014073812704,
        "storm_scenarios": 96.89439035323458, "cvar_80": 98.83191521785496, "cvar_90": 97.31709257797638,
        "cvar_95": 96.95249097779993, "robust": 97.27388312454785,
    },
}
PRE_CHANGE_SQUARED_CREWS = {
    "unconditional": 449.4686031600792, "size_only": 799.7596006256368, "practitioner": 889.4818290067046,
    "ridge": 816.3534087076663, "quantile": 832.97672355915, "knn": 909.3670115921612, "tree": 1041.9713588239717,
    "rf": 1040.907519472989, "storm_scenarios": 830.3713782856041, "cvar_80": 831.2674337033858,
    "cvar_90": 830.3713782856041, "cvar_95": 830.3713782856041, "robust": 830.3713782856041,
}
PRE_CHANGE_FRONTIER = [[267.8702547855717, 553.9758595964782]] * 6
PRE_CHANGE_INTEGER = {
    "mean_storm_scenarios_full_fleet_loss": 267.8702547855717, "mean_storm_scenarios_loss": 269.40158035913186,
    "mean_integer_storm_scenarios_loss": 269.95616666666666, "mean_cvar_90_full_fleet_loss": 267.8702547855717,
    "mean_cvar_90_loss": 269.40158035913186, "mean_integer_cvar_90_loss": 269.95616666666666,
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


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """The synthetic county-storm table and candidate features, shared by the module's rolling runs."""
    folder = tmp_path_factory.mktemp("candidate_table")
    write(folder / "county_storm.csv", synthetic_rows(), FIELDS)
    write_candidate_features(folder / "candidate_features.csv", read(folder / "county_storm.csv"))
    return folder


def rolling(folder, name, candidate=None, baseline_dir=None, seasons=SEASONS, setting_names=None, output=None,
            design=None):
    """A rolling run on the synthetic table in ``folder``, written to ``folder / name`` (or ``output``).

    ``design`` None is the adopted design without a candidate; the no-candidate baseline passes "original"."""
    output = folder / name if output is None else output
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rolling_evaluation, "GRIDS", SMALL_GRIDS)
        patch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None, 1.0))
        patch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1, 2))
        patch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 40)
        summary = rolling_evaluation.run(folder / "county_storm.csv", output, seasons=seasons,
                                         setting_names=setting_names, candidate=candidate,
                                         features_path=folder / "candidate_features.csv", baseline_dir=baseline_dir,
                                         design=design)
    return summary, output


@pytest.fixture(scope="module")
def baseline(table):
    """The pre-registered no-candidate run: the original 11-feature design."""
    return rolling(table, "baseline", design="original")


@pytest.fixture(scope="module")
def candidate_runs(table, baseline):
    """Each candidate's rolling run, made once per module. Every run checks its fleets and reference plans
    against the no-candidate run as it goes."""
    runs = {}

    def get(name):
        if name not in runs:
            runs[name] = rolling(table, name, candidate=name, baseline_dir=baseline[1])
        return runs[name]

    return get


# ------------------------------------------------------------------------------------- registry and columns

def test_registry_matches_the_plan():
    entries = {name: (entry.linear, entry.neighbor, entry.point, entry.point_design)
               for name, entry in CANDIDATES.items()}
    assert entries == {
        "C1": (("pw_sq",), ("pw",), "ridge", ("pw_sq",)),
        "C2": (("ha_q90",), ("ha_q90",), "ridge", ("ha_q90",)),
        "C3": (("pw_sq", "ha_q90"), ("pw", "ha_q90"), "ridge", ("pw_sq", "ha_q90")),
        "C4": ((), (), "log1p", ()),
        "C5": ((), (), "log1p", ("ha_q90",)),
    }
    assert len(regression.FEATURE_NAMES) == 11 and regression.FEATURE_NAMES[0] == "log_customers_served"
    assert regression.FILLED_EXTRAS == ("ha_q90",) and regression.LOG1P_ALPHA == 0.001
    with pytest.raises(ValueError, match="Unknown candidate"):
        regression.candidate_entry("C9")


def test_extra_transforms_and_features_for():
    row = {**synthetic_rows()[0], "pw_peak_kt": "54.0", "ha_q90_frac": "0.01"}
    assert regression.EXTRA_TRANSFORMS["pw"](row) == 54.0
    assert regression.EXTRA_TRANSFORMS["pw_sq"](row) == pytest.approx(4.0)  # (54 - 34)^2 / 100
    assert regression.EXTRA_TRANSFORMS["pw_sq"]({**row, "pw_peak_kt": "30"}) == 0.0
    assert regression.EXTRA_TRANSFORMS["ha_q90"](row) == pytest.approx(np.log10(0.0101))
    assert regression.EXTRA_TRANSFORMS["ha_q90"]({**row, "ha_q90_frac": "1.7"}) == pytest.approx(np.log10(1.0001))
    assert np.isnan(regression.EXTRA_TRANSFORMS["ha_q90"]({**row, "ha_q90_frac": ""}))
    base = regression.features_for(row)
    extended = regression.features_for(row, ("pw_sq", "ha_q90", "pw"))
    assert len(base) == 11 and extended[:11] == base
    assert extended[11:] == pytest.approx((4.0, np.log10(0.0101), 54.0))
    for bad in ("", "nan", "inf", None):
        with pytest.raises(ValueError, match="pw_peak_kt"):
            regression.EXTRA_TRANSFORMS["pw"]({**row, "pw_peak_kt": bad})
    with pytest.raises(ValueError, match="attach"):
        regression.features_for(synthetic_rows()[0], ("ha_q90",))


def test_attach_candidate_features_matches_keys_one_to_one(tmp_path):
    rows = [{key: str(value) for key, value in row.items()} for row in synthetic_rows()[:30]]
    path = write_candidate_features(tmp_path / "features.csv", rows)
    attached = regression.attach_candidate_features(rows, path)
    features = {(row["storm_id"], row["fips_code"]): row for row in read(path)}
    for row in attached:
        assert row["pw_peak_kt"] == features[row["storm_id"], row["fips_code"]]["pw_peak_kt"]
    assert "pw_peak_kt" not in rows[0]  # the input rows are left unchanged
    with pytest.raises(ValueError, match="one to one"):
        regression.attach_candidate_features(rows[:-1], path)  # a feature row matches no table row
    write(tmp_path / "short.csv", read(path)[:-1])
    with pytest.raises(ValueError, match="one to one"):
        regression.attach_candidate_features(rows, tmp_path / "short.csv")  # a table row has no features
    write(tmp_path / "duplicate.csv", read(path) + read(path)[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        regression.attach_candidate_features(rows, tmp_path / "duplicate.csv")


# ------------------------------------------------------------------------------------- the ha_q90 fill

def fill_rows():
    """Storm A has one row and storm B four, one of them missing. The fitting rows' storm weights (1/2 for A's
    row, 1/8 for each of B's) put the weighted median of the known values at A's, while their unweighted median
    lies among B's."""
    template = synthetic_rows()[0]
    values = [("A", "1", "0.5"), ("B", "1", "0.001"), ("B", "2", "0.002"), ("B", "3", "0.003"), ("B", "4", "")]
    return [{**template, "storm_id": storm, "fips_code": fips, "pw_peak_kt": "50", "ha_q90_frac": q90}
            for storm, fips, q90 in values]


def test_ha_q90_fill_is_the_fitting_rows_storm_weighted_median():
    rows = fill_rows()
    design = Design.fit(rows, ("ha_q90",))
    assert dict(design.fills) == {"ha_q90": pytest.approx(np.log10(0.5 + 1e-4))}
    assert design.missing(rows) == {"ha_q90": 1}
    matrix = design.matrix(rows)
    assert matrix[-1, 11] == pytest.approx(np.log10(0.5 + 1e-4))  # the missing fitting row takes the fill
    assert matrix[1, 11] == pytest.approx(np.log10(0.001 + 1e-4))
    # Query rows take the fitting rows' fill, never one of their own.
    query = [{**rows[1], "storm_id": "Q", "ha_q90_frac": ""}, {**rows[1], "storm_id": "Q", "fips_code": "9",
                                                               "ha_q90_frac": "0.9"}]
    assert design.matrix(query)[0, 11] == pytest.approx(np.log10(0.5 + 1e-4))
    assert design.missing(query) == {"ha_q90": 1}
    assert regression.weighted_median([3.0, 1.0, 2.0], [0.2, 0.5, 0.3]) == 1.0
    with pytest.raises(ValueError, match="no fill"):
        Design.fit([{**row, "ha_q90_frac": ""} for row in rows], ("ha_q90",))


def test_pw_is_never_filled():
    rows = fill_rows()
    rows[2]["pw_peak_kt"] = ""
    design = Design.fit(rows, ("pw", "ha_q90"))
    assert dict(design.fills).keys() == {"ha_q90"}
    with pytest.raises(ValueError, match="pw_peak_kt"):
        design.matrix(rows)


def test_negative_x_ha_q90_passes_modeling_arrays_but_negative_base_columns_do_not():
    rows = [row for row in synthetic_rows()[:20] if row["county_tracked"]]
    rows = [{**row, "pw_peak_kt": "40", "ha_q90_frac": "0.003"} for row in rows]
    design = Design.fit(rows, ("ha_q90",))
    features, target, weights = regression.modeling_arrays(rows, design)
    assert features.shape == (len(rows), 12) and np.all(features[:, 11] < 0)
    assert np.isclose(weights.sum(), 1) and np.all(target >= 0)
    rows[0]["max_34kt_overlap_share"] = -0.1
    with pytest.raises(ValueError, match="negative"):
        regression.modeling_arrays(rows, design)


def test_forecast_design_defaults_to_the_base_design(county_storm_csv, candidate_features_csv):
    with county_storm_csv.open(newline="") as stream:
        rows = regression.attach_candidate_features(list(csv.DictReader(stream)), candidate_features_csv)
    fit_rows = [row for row in rows if int(row["season"]) < 2023 and regression.exclusion_reason(row) is None]
    rosters = allocation_backtest.group_rosters(rows, [2023])
    (base_x, *_), (base_query, _) = allocation_backtest.forecast_design(fit_rows, rosters)
    (fit_x, *_), (query_x, _) = allocation_backtest.forecast_design(fit_rows, rosters, ("pw", "ha_q90"))
    assert base_x.shape[1] == 11 and fit_x.shape[1] == 13 and query_x.shape[1] == 13
    np.testing.assert_array_equal(fit_x[:, :11], base_x)
    np.testing.assert_array_equal(query_x[:, :11], base_query)
    fill = dict(Design.fit(fit_rows, ("ha_q90",)).fills)["ha_q90"]
    query_rows = [row for counties in rosters.values() for row in counties]
    missing = [index for index, row in enumerate(query_rows) if row["ha_q90_frac"] == ""]
    assert missing and np.all(query_x[missing, 12] == fill)
    with open(county_storm_csv, newline="") as stream:
        assert list(allocation_backtest.forecast_rosters(county_storm_csv, [2023])) == list(
            allocation_backtest.group_rosters(csv.DictReader(stream), [2023]))


def test_validation_rows_use_the_candidate_design(county_storm_csv, candidate_features_csv):
    with county_storm_csv.open(newline="") as stream:
        rows = regression.attach_candidate_features(list(csv.DictReader(stream)), candidate_features_csv)
    eligible = [row for row in rows if regression.exclusion_reason(row) is None]
    fit_rows = [row for row in eligible if int(row["season"]) < 2022]
    validation = [{**row, "ha_q90_frac": ""} for row in eligible if row["season"] == "2022"]  # all need a fill
    design = Design.fit(fit_rows, ("ha_q90",))
    fit_x, fit_y, prior = regression.modeling_arrays(fit_rows, design)
    fraction = regression.fraction_out(fit_y, regression.exposure_array(fit_rows))
    _, chosen = allocation_backtest.ridge_fraction_forecast(fit_x, fraction, prior, validation, fit_x, design=design)
    val_x, val_y, val_weights = regression.modeling_arrays(validation, design)
    assert np.all(val_x[:, 11] == dict(design.fills)["ha_q90"])
    fit = regression.prepare_fit(fit_x, fraction, prior)
    val_n = regression.exposure_array(validation)
    expected = min(regression.ALPHAS, key=lambda alpha: regression.errors(
        val_y, np.minimum(fit("ridge", {"alpha": alpha}).predict(val_x), 1) * val_n, val_weights)["rmse"])
    assert chosen == {"alpha": expected}
    with pytest.raises(ValueError):  # the base design cannot score a 12-column fit
        allocation_backtest.ridge_fraction_forecast(fit_x, fraction, prior, validation, fit_x)


# ------------------------------------------------------------------------------------- Log1pRidge

def log1p_data(seed=3, storms=6, counties=9):
    rng = np.random.default_rng(seed)
    storm_ids = np.repeat([f"S{index}" for index in range(storms)], counties)
    features = np.column_stack([rng.normal(size=storms * counties), rng.uniform(0, 5, storms * counties),
                                np.full(storms * counties, 2.0)])  # the last column is constant
    customers = rng.integers(500, 50_000, storms * counties).astype(float)
    index = 1 + features[:, 0] + 0.5 * features[:, 1] + rng.normal(0, 0.7, len(customers))
    excess = np.minimum(np.maximum(np.round(np.expm1(index)), 0), customers)
    keep = np.ones(len(customers), dtype=bool)
    keep[::7] = False  # unequal storm sizes, so storm weights differ from equal row weights
    return features[keep], excess[keep], customers[keep], regression.storm_weights(list(storm_ids[keep]))


def test_log1p_ridge_equals_sklearn_ridge_on_the_standardized_target():
    features, excess, customers, weights = log1p_data()
    model = Log1pRidge.fit(features, excess, weights)
    mean = weights @ features
    mean[2] = features[0, 2]
    scale = np.sqrt(weights @ (features - mean) ** 2)
    scale[2] = 1.0
    z = (features - mean) / scale
    t = np.log1p(excess)
    t_bar = weights @ t
    s_t = np.sqrt(weights @ (t - t_bar) ** 2)
    ridge = Ridge(alpha=0.001, fit_intercept=False).fit(z, (t - t_bar) / s_t, sample_weight=weights)
    np.testing.assert_allclose(model.coefficients, ridge.coef_ * s_t, rtol=1e-10, atol=1e-12)
    eta = t_bar + z @ (ridge.coef_ * s_t)
    np.testing.assert_allclose(model.residuals, t - eta, atol=1e-10)
    query, served = features[:5] + 0.3, np.array([100.0, 1e3, 1e4, 1e5, 1e6])
    query_eta = t_bar + ((query - mean) / scale) @ (ridge.coef_ * s_t)
    expected = np.array([sum(w * min(max(np.exp(e + r) - 1, 0), n) for w, r in zip(weights, t - eta))
                         for e, n in zip(query_eta, served)])
    np.testing.assert_allclose(model.predict_excess(query, served), expected, rtol=1e-10)
    np.testing.assert_allclose(model.predict_fraction(query, served), expected / served, rtol=1e-10)
    assert model.alpha == 0.001


def test_log1p_ridge_zero_residuals_give_expm1_and_forecasts_are_capped():
    features, excess, customers, weights = log1p_data()
    model = replace(Log1pRidge.fit(features, excess, weights), residuals=np.zeros(3), weights=np.full(3, 1 / 3))
    eta = model.index(features)
    big = np.full(len(features), 1e12)
    np.testing.assert_allclose(model.predict_excess(features, big), np.maximum(np.expm1(eta), 0), rtol=1e-12)
    fitted = Log1pRidge.fit(features, excess, weights)
    tiny = np.full(len(features), 3.0)
    capped = fitted.predict_excess(features, tiny)
    assert np.all(capped <= 3.0 + 1e-12) and np.all(capped >= 0)
    fractions = fitted.predict_fraction(features, customers)
    assert np.all((fractions >= 0) & (fractions <= 1))
    assert np.all(fitted.predict_excess(features, customers) <= customers)


# ------------------------------------------------------------------------------------- rolling evaluation

def test_no_candidate_run_reproduces_the_pre_change_output(baseline):
    """The original design reproduces the pre-change no-candidate run, in its format too."""
    summary, output = baseline
    assert summary["selections"] == PRE_CHANGE_SELECTIONS  # no new keys without a candidate
    assert not {"candidate", "provenance", "design"} & set(summary)  # outside results/candidates: the old format
    storms = read(output / "rolling_storms.csv")
    for name, expected in PRE_CHANGE_SETTINGS.items():
        result = summary["settings_results"][name]
        actual = {"fleet": sum(float(row["fleet"]) for row in storms if row["setting"] == name),
                  "oracle": result["mean_oracle_loss"],
                  **{policy: entry["mean_storm_loss"] for policy, entry in result["policies"].items()}}
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-9), name
    counties = read(output / "rolling_counties.csv")
    squared = {policy: sum(float(row[f"{policy}_crews"]) ** 2 for row in counties)
               for policy in rolling_evaluation.POLICIES}
    assert squared == pytest.approx(PRE_CHANGE_SQUARED_CREWS, rel=1e-9)
    frontier = [[point["mean_realized_loss"], point["mean_predicted_cvar90"]] for point in summary["frontier"]]
    assert np.allclose(frontier, PRE_CHANGE_FRONTIER, rtol=1e-9)
    integer = {key: value for key, value in summary["integer"].items() if key.startswith("mean_")
               and key.endswith("_loss")}
    assert integer == pytest.approx(PRE_CHANGE_INTEGER, rel=1e-9)


def test_rolling_forecasts_hold_every_roster_county(baseline):
    _, output = baseline
    forecasts, counties = read(output / "rolling_forecasts.csv"), read(output / "rolling_counties.csv")
    assert list(forecasts[0]) == ["season", "storm_id", "fips_code", "scored", "customers_served",
                                  "observed_excess_customers_out", "current_fraction", "candidate_fraction",
                                  "rf_fraction"]
    assert [(row["season"], row["storm_id"], row["fips_code"]) for row in forecasts] == [
        (row["season"], row["storm_id"], row["fips_code"]) for row in counties]
    for forecast, county in zip(forecasts, counties):
        assert forecast["scored"] == ("1" if county["scored"] == "True" else "0")
        assert forecast["observed_excess_customers_out"] == county["observed_excess_customers_out"]
        assert forecast["candidate_fraction"] == forecast["current_fraction"]  # no candidate: the base Ridge
        assert 0 <= float(forecast["rf_fraction"]) <= 1
    assert any(row["scored"] == "0" and row["observed_excess_customers_out"] == "" for row in forecasts)


def test_reference_crews_hold_every_settings_reference_plans(baseline):
    """rolling_reference_crews.csv holds the reference plans of every setting and roster county: the primary
    setting's equal rolling_counties.csv, and every setting's reproduce its storms' losses and unscored shares."""
    _, output = baseline
    references, counties = read(output / "rolling_reference_crews.csv"), read(output / "rolling_counties.csv")
    settings = {setting.name: setting for setting in rolling_evaluation.all_settings()}
    assert list(references[0]) == ["setting", "season", "storm_id", "fips_code", "unconditional_crews",
                                   "size_only_crews", "practitioner_crews"]
    keys = [(row["season"], row["storm_id"], row["fips_code"]) for row in counties]
    assert [(row["setting"], row["season"], row["storm_id"], row["fips_code"]) for row in references] == [
        (name, *key) for season in map(str, SEASONS) for name in settings for key in keys if key[0] == season]
    labels = {(row["season"], row["storm_id"], row["fips_code"]): row for row in counties}
    for row in references:
        if row["setting"] == "primary":
            county = labels[row["season"], row["storm_id"], row["fips_code"]]
            assert all(row[column] == county[column] for column in rolling_evaluation.REFERENCE_CREW_COLUMNS)
    storms = {(row["setting"], row["season"], row["storm_id"]): row for row in read(output / "rolling_storms.csv")}
    assert all(int(storm["scored_counties"]) for storm in storms.values())
    for (name, season, storm_id), storm in storms.items():
        setting = settings[name]
        members = [row for row in references if (row["setting"], row["season"], row["storm_id"]) == (name, season,
                                                                                                   storm_id)]
        scored = np.array([labels[season, storm_id, row["fips_code"]]["scored"] == "True" for row in members])
        demand = np.array([float(labels[season, storm_id, row["fips_code"]]["observed_excess_customers_out"] or 0)
                           for row in members]) / setting.customers_per_crew
        for policy in rolling_evaluation.REFERENCE_POLICIES:
            crews = np.array([float(row[f"{policy}_crews"]) for row in members])
            residual = demand[scored] - crews[scored]
            loss = np.sum(setting.shortage * np.maximum(residual, 0) + setting.idle * np.maximum(-residual, 0))
            assert loss == pytest.approx(float(storm[f"{policy}_loss"]), rel=1e-9, abs=1e-9), (name, storm_id)
            assert crews[~scored].sum() / crews.sum() == pytest.approx(float(storm[f"{policy}_unscored_share"]),
                                                                       abs=1e-12)


def moved_reference_plan(season, setting, plan):
    """``plan`` with crews moved between two scored counties of one storm on the same side of their demand: every
    storm's loss and unscored share stay the same, the plan does not."""
    demand = season.block.observed / setting.customers_per_crew
    plan = plan.copy()
    for rows in storm_slices(season.block.sizes):
        index = np.arange(len(plan))[rows]
        scored = index[np.isfinite(demand[index])]
        for sign, side in ((1, plan[scored] > demand[scored]), (-1, plan[scored] < demand[scored])):
            if side.sum() >= 2:
                first, second = scored[side][:2]
                room = min(abs(plan[first] - demand[first]), abs(plan[second] - demand[second])) / 2
                plan[first] -= sign * room
                plan[second] += sign * room
                return plan
    raise AssertionError("no storm has two scored counties on the same side of their demand")


def test_a_candidate_run_checks_reference_plans_county_by_county_in_every_setting(table, baseline, monkeypatch):
    """A practitioner plan changed in a non-primary setting, with every storm's loss and unscored share unchanged,
    passes the per-storm columns but not the reference crews."""
    original, moved = rolling_evaluation.Season.plans, []

    def plans(self, setting):
        budgets, result = original(self, setting)
        if setting.name == "fleet_50pct":
            changed = moved_reference_plan(self, setting, result["practitioner"])
            before, after = (rolling_evaluation.storm_losses(self.block, setting, budgets, {"plan": plan})
                             for plan in (result["practitioner"], changed))
            for old, new in zip(before, after, strict=True):
                assert new["plan_loss"] == pytest.approx(old["plan_loss"], rel=1e-12, abs=1e-12)
                assert new["plan_unscored_share"] == pytest.approx(old["plan_unscored_share"], abs=1e-15)
            moved.append(float(np.abs(changed - result["practitioner"]).max()))
            result["practitioner"] = changed
        return budgets, result

    monkeypatch.setattr(rolling_evaluation.Season, "plans", plans)
    with pytest.raises(ValueError, match=r"rolling_reference_crews\.csv \('fleet_50pct', '2023'.*practitioner_crews"):
        rolling(table, "moved", candidate="C4", baseline_dir=baseline[1], seasons=(2023,),
                setting_names=["primary", "fleet_50pct"])
    assert moved and moved[0] > 1e-6 and not (table / "moved").exists()


def test_a_candidate_run_needs_the_baselines_reference_crews(table, baseline, tmp_path):
    old = tmp_path / "old_baseline"
    shutil.copytree(baseline[1], old)
    (old / "rolling_reference_crews.csv").unlink()
    with pytest.raises(ValueError, match="lacks rolling_reference_crews.csv"):
        rolling(table, "refused_old", candidate="C4", baseline_dir=old, seasons=(2023,), setting_names=["primary"])
    assert rolling_evaluation.missing_baseline_files(old) == ["rolling_reference_crews.csv"]
    assert rolling_evaluation.missing_baseline_files(baseline[1]) == []


@pytest.mark.parametrize("name", list(CANDIDATES))
def test_candidate_fleets_and_reference_plans_equal_the_no_candidate_run(name, candidate_runs, baseline):
    summary, output = candidate_runs(name)
    base_summary, base_output = baseline
    assert summary["candidate"]["id"] == name and summary["candidate"]["baseline_check"]["storm_rows"] == 54
    columns = rolling_evaluation.BASELINE_STORM_COLUMNS
    storms, base_storms = read(output / "rolling_storms.csv"), read(base_output / "rolling_storms.csv")
    assert {row["setting"] for row in storms} == {setting.name for setting in rolling_evaluation.all_settings()}
    assert len(storms) == len(base_storms) == 9 * 6
    for row, base in zip(storms, base_storms, strict=True):
        assert (row["setting"], row["storm_id"]) == (base["setting"], base["storm_id"])
        assert {column: row[column] for column in columns} == {column: base[column] for column in columns}
    counties, base_counties = read(output / "rolling_counties.csv"), read(base_output / "rolling_counties.csv")
    for row, base in zip(counties, base_counties, strict=True):
        assert all(row[column] == base[column] for column in rolling_evaluation.BASELINE_COUNTY_COLUMNS)
    # The reference plans, county by county, in all nine settings.
    assert read(output / "rolling_reference_crews.csv") == read(base_output / "rolling_reference_crews.csv")
    check = summary["candidate"]["baseline_check"]
    assert check["reference_crew_settings"] == sorted(setting.name for setting in rolling_evaluation.all_settings())
    assert check["reference_crew_rows"] == 9 * len(counties)
    for setting, result in summary["settings_results"].items():
        base = base_summary["settings_results"][setting]
        assert result["mean_oracle_loss"] == base["mean_oracle_loss"]
        for policy in UNCHANGED:
            assert result["policies"][policy] == base["policies"][policy], (setting, policy)
    forecasts, base_forecasts = read(output / "rolling_forecasts.csv"), read(base_output / "rolling_forecasts.csv")
    assert [row["current_fraction"] for row in forecasts] == [row["current_fraction"] for row in base_forecasts]
    assert any(row["candidate_fraction"] != row["current_fraction"] for row in forecasts)
    for year, choices in summary["selections"].items():
        assert choices["ridge"] == base_summary["selections"][year]["ridge"]  # fleets' Ridge alpha unchanged


@pytest.mark.parametrize("name", ["C4", "C5"])
def test_log1p_candidates_change_only_the_ridge_slot(name, candidate_runs, baseline):
    summary, output = candidate_runs(name)
    base_summary, base_output = baseline
    assert summary["selections"] == base_summary["selections"]  # alpha fixed at 0.001: no new selection
    storms, base_storms = read(output / "rolling_storms.csv"), read(base_output / "rolling_storms.csv")
    ridge = ("ridge_loss", "ridge_unscored_share")
    for row, base in zip(storms, base_storms, strict=True):
        assert {key: value for key, value in row.items() if key not in ridge} == {
            key: value for key, value in base.items() if key not in ridge}
    assert any(row["ridge_loss"] != base["ridge_loss"] for row, base in zip(storms, base_storms))
    counties, base_counties = read(output / "rolling_counties.csv"), read(base_output / "rolling_counties.csv")
    for row, base in zip(counties, base_counties, strict=True):
        assert {key: value for key, value in row.items() if key != "ridge_crews"} == {
            key: value for key, value in base.items() if key != "ridge_crews"}
    for setting, result in summary["settings_results"].items():
        for policy, values in result["policies"].items():
            if policy != "ridge":
                assert values == base_summary["settings_results"][setting]["policies"][policy], (setting, policy)
    forecasts, base_forecasts = read(output / "rolling_forecasts.csv"), read(base_output / "rolling_forecasts.csv")
    assert [row["rf_fraction"] for row in forecasts] == [row["rf_fraction"] for row in base_forecasts]
    assert all(0 <= float(row["candidate_fraction"]) <= 1 for row in forecasts)
    if name == "C5":
        fills = summary["candidate"]["fills"]["2024"]
        assert set(fills["test"]) == {"point"} and fills["test"]["point"]["query_rows_filled"]["ha_q90"] > 0
        assert fills["selection"]["point"]["validation_rows_filled"]["ha_q90"] > 0


@pytest.mark.parametrize("name", ["C1", "C2", "C3"])
def test_feature_candidates_use_their_designs_with_fitting_fills(name, candidate_runs, baseline, table):
    summary, output = candidate_runs(name)
    entry = CANDIDATES[name]
    base_output = baseline[1]
    for choices in summary["selections"].values():
        assert set(choices) == {"ridge", "ridge_candidate", "knn", "tree", "rf", "bandwidth", "gamma",
                                "quantile_alpha"}
    forecasts, base_forecasts = read(output / "rolling_forecasts.csv"), read(base_output / "rolling_forecasts.csv")
    assert any(row["rf_fraction"] != base["rf_fraction"] for row, base in zip(forecasts, base_forecasts))
    storms, base_storms = read(output / "rolling_storms.csv"), read(base_output / "rolling_storms.csv")
    for policy in ("ridge", "quantile", "storm_scenarios"):
        assert any(row[f"{policy}_loss"] != base[f"{policy}_loss"] for row, base in zip(storms, base_storms))
    fills = summary["candidate"]["fills"]
    if "ha_q90" not in entry.extras:
        assert fills == {"2023": {"selection": {}, "test": {}}, "2024": {"selection": {}, "test": {}}}
        return
    with (table / "county_storm.csv").open(newline="") as stream:
        rows = regression.attach_candidate_features(list(csv.DictReader(stream)), table / "candidate_features.csv")
    eligible = [row for row in rows if regression.exclusion_reason(row) is None]
    for year in SEASONS:
        selection_fit = [row for row in eligible if int(row["season"]) < year - 1]
        final_fit = [row for row in eligible if int(row["season"]) < year]
        for role in ("linear", "neighbor", "point"):
            selection, test = fills[str(year)]["selection"][role], fills[str(year)]["test"][role]
            # Validation and query rows take the fill fixed on the fitting rows of the model being fitted.
            assert selection["fill_values"] == dict(Design.fit(selection_fit, ("ha_q90",)).fills)
            assert test["fill_values"] == dict(Design.fit(final_fit, ("ha_q90",)).fills)
            assert selection["validation_rows_filled"]["ha_q90"] == sum(
                row["ha_q90_frac"] == "" for row in eligible if int(row["season"]) == year - 1)
            assert test["fit_rows_filled"]["ha_q90"] == sum(row["ha_q90_frac"] == "" for row in final_fit) > 0


def test_a_candidate_run_refuses_a_baseline_it_does_not_reproduce(table, baseline, tmp_path):
    tampered = tmp_path / "tampered"
    shutil.copytree(baseline[1], tampered)
    storms = read(tampered / "rolling_storms.csv")
    storms[1]["fleet"] = str(float(storms[1]["fleet"]) + 1e-6)
    write(tampered / "rolling_storms.csv", storms)
    with pytest.raises(ValueError, match="does not reproduce"):
        rolling(table, "refused", candidate="C4", baseline_dir=tampered, seasons=(2023,), setting_names=["primary"])
    assert not (table / "refused").exists()  # nothing is written


def test_candidate_runs_need_their_features(table, tmp_path):
    with pytest.raises(FileNotFoundError):
        rolling_evaluation.run(table / "county_storm.csv", tmp_path / "out", seasons=(2023,), candidate="C1",
                               features_path=tmp_path / "missing.csv")
    write(tmp_path / "short.csv", read(table / "candidate_features.csv")[1:])
    with pytest.raises(ValueError, match="one to one"):
        rolling_evaluation.run(table / "county_storm.csv", tmp_path / "out", seasons=(2023,), candidate="C2",
                               features_path=tmp_path / "short.csv")


def test_a_query_storms_labels_never_change_its_forecasts(table):
    with (table / "county_storm.csv").open(newline="") as stream:
        rows = regression.attach_candidate_features(list(csv.DictReader(stream)), table / "candidate_features.csv")
    altered = [{**row, "peak_excess_customers_out": str(3 * int(row["peak_excess_customers_out"] or 0) + 7)}
               if row["season"] == "2024" else row for row in rows]
    choices = {"ridge": {"alpha": 0.1}, "ridge_candidate": {"alpha": 0.1}, "rf": SMALL_GRIDS["rf"][0]}
    for name in ("C3", "C5"):
        seasons = []
        for table_rows in (rows, altered):
            eligible = [row for row in table_rows if regression.exclusion_reason(row) is None]
            block = rolling_evaluation.Block.build([row for row in eligible if int(row["season"]) < 2024],
                                                   allocation_backtest.group_rosters(table_rows, [2024]),
                                                   [row for row in eligible if row["season"] == "2024"], name)
            seasons.append(rolling_evaluation.Season(block, choices=choices))
        assert not np.array_equal(seasons[0].block.observed, seasons[1].block.observed, equal_nan=True)
        for forecast in ("budget_fraction", "point_fraction"):
            np.testing.assert_array_equal(getattr(seasons[0], forecast), getattr(seasons[1], forecast))
        np.testing.assert_array_equal(seasons[0].rf_fraction(), seasons[1].rf_fraction())


def test_check_base_budgets_catches_fleets_from_another_forecast(table):
    with (table / "county_storm.csv").open(newline="") as stream:
        rows = regression.attach_candidate_features(list(csv.DictReader(stream)), table / "candidate_features.csv")
    eligible = [row for row in rows if regression.exclusion_reason(row) is None]
    block = rolling_evaluation.Block.build([row for row in eligible if int(row["season"]) < 2024],
                                           allocation_backtest.group_rosters(rows, [2024]),
                                           [row for row in eligible if row["season"] == "2024"], "C1")
    season = rolling_evaluation.Season(block, choices={"ridge": {"alpha": 0.1}, "ridge_candidate": {"alpha": 0.1}})
    season.check_base_budgets()
    assert block.linear.fit_x.shape[1] == 12 and block.neighbor.fit_x.shape[1] == 12 and block.fit_x.shape[1] == 11
    season.budget_fraction = season.point_fraction  # fleets sized by the candidate forecast are refused
    with pytest.raises(AssertionError):
        season.check_base_budgets()


# ------------------------------------------------------------------------------------- fixed split

def test_regression_candidates(county_storm_csv, candidate_features_csv, tmp_path):
    base = regression.run(county_storm_csv, tmp_path / "base", design="original")
    assert "candidate" not in base and "design" not in base
    first = regression.run(county_storm_csv, tmp_path / "C1", candidate="C1", features_path=candidate_features_csv)
    assert first["feature_names"] == [*regression.FEATURE_NAMES, "pw_sq"]
    assert set(first["test"]["storm_balanced"]) == {"ridge", "lasso", "elastic_net", "intercept_only"}
    assert first["validation_penalty_grid"]["ridge"] != base["validation_penalty_grid"]["ridge"]
    grid = first["validation_penalty_grid"]["ridge"]
    assert first["selected_parameters"]["ridge"] == min(grid, key=lambda item: item["storm_balanced_rmse"])[
        "parameters"]
    assert first["candidate"]["provenance"]["features_sha256"] == regression.sha256(candidate_features_csv)
    assert first["candidate"]["provenance"]["features_read"] and "provenance" not in base
    header = list(read(tmp_path / "C1" / "regression_predictions.csv")[0])
    assert header == list(read(tmp_path / "base" / "regression_predictions.csv")[0])

    second = regression.run(county_storm_csv, tmp_path / "C2", candidate="C2", features_path=candidate_features_csv)
    fills = second["candidate"]["linear_fills"]
    assert fills["train_only"]["validation_rows_filled"]["ha_q90"] > 0 and fills["train_and_validation"][
        "test_rows_filled"]["ha_q90"] > 0

    for name in ("C4", "C5"):
        log1p = regression.run(county_storm_csv, tmp_path / name, candidate=name,
                               features_path=candidate_features_csv)
        for split in ("validation", "test"):
            for model in ("ridge", "lasso", "elastic_net", "intercept_only"):  # the current models, unchanged
                assert log1p[split]["storm_balanced"][model] == base[split]["storm_balanced"][model]
            assert "log1p" in log1p[split]["storm_balanced"] and "log1p" in log1p[split]["fraction"]["storm_balanced"]
        predictions = read(tmp_path / name / "regression_predictions.csv")
        for row in predictions:
            assert 0 <= float(row["log1p_predicted_fraction_out"]) <= 1
            assert float(row["log1p_predicted_excess_customers_out"]) == pytest.approx(
                float(row["log1p_predicted_fraction_out"]) * float(row["customers_served"]))
        equations = log1p["candidate"]["log1p_equations"]
        assert len(equations["train_and_validation"]["features"]) == (12 if name == "C5" else 11)
        # C4 reads no candidate column but still records the features file's hash, as every run does.
        assert log1p["candidate"]["provenance"]["features_read"] == (name == "C5")
        assert log1p["candidate"]["provenance"]["features_sha256"] == regression.sha256(candidate_features_csv)
    assert "log1p_fills" in log1p["candidate"]


def test_neighbor_candidate_uses_the_neighbor_design(county_storm_csv, candidate_features_csv, tmp_path,
                                                     monkeypatch):
    monkeypatch.setattr(neighbor_prediction, "GRIDS", SMALL_GRIDS)
    base = neighbor_prediction.run(county_storm_csv, tmp_path / "base", write_weights=False, design="original")
    assert "candidate" not in base and not (tmp_path / "base" / "neighbor_weights.csv").exists()
    metrics = neighbor_prediction.run(county_storm_csv, tmp_path / "C3", candidate="C3",
                                      features_path=candidate_features_csv, write_weights=False)
    assert metrics["feature_names"] == [*regression.FEATURE_NAMES, "pw", "ha_q90"]
    assert metrics["test"]["storm_balanced"]["knn"] != base["test"]["storm_balanced"]["knn"]
    assert metrics["candidate"]["neighbor_fills"]["train_only"]["validation_rows_filled"]["ha_q90"] > 0
    assert not (tmp_path / "C3" / "neighbor_weights.csv").exists()
    assert (tmp_path / "C3" / "neighbor_predictions.csv").exists()
    assert neighbor_prediction.skips_weights(regression.CANDIDATE_RESULTS / "C3")
    assert neighbor_prediction.skips_weights(regression.BASELINE_RESULTS)
    assert not neighbor_prediction.skips_weights(tmp_path)


def test_the_no_candidate_baseline_records_its_provenance(table, county_storm_csv, candidate_features_csv, tmp_path,
                                                          monkeypatch):
    """Protocol item 1: the no-candidate runs under results/candidates (here a stand-in) record the commit and the
    SHA-256 of the input table and the features file, which they do not read; elsewhere their format is unchanged.
    After adoption the no-candidate baseline is the original design, and the adopted default is refused there."""
    candidates = tmp_path / "results" / "candidates"
    monkeypatch.setattr(regression, "CANDIDATE_RESULTS", candidates)
    monkeypatch.setattr(regression, "BASELINE_RESULTS", candidates / "baseline")
    monkeypatch.setattr(neighbor_prediction, "GRIDS", SMALL_GRIDS)
    output = candidates / "baseline"
    with pytest.raises(SystemExit):
        regression.run(county_storm_csv, candidates / "elsewhere", features_path=candidate_features_csv,
                       design="original")
    for module in (regression, neighbor_prediction):  # the adopted default never writes the baseline
        with pytest.raises(SystemExit, match="original"):
            module.run(county_storm_csv, output, features_path=candidate_features_csv)
    with pytest.raises(SystemExit, match="original"):
        rolling(table, None, seasons=(2023,), setting_names=["primary"], output=output / "rolling")
    assert not output.exists()
    records = {
        "regression": regression.run(county_storm_csv, output, features_path=candidate_features_csv,
                                     design="original")["provenance"],
        "neighbor": neighbor_prediction.run(county_storm_csv, output, features_path=candidate_features_csv,
                                            write_weights=False, design="original")["provenance"],
    }
    summary, _ = rolling(table, None, seasons=(2023,), setting_names=["primary"], output=output / "rolling",
                         design="original")
    records["rolling"] = summary["provenance"]
    tables = {"regression": county_storm_csv, "neighbor": county_storm_csv, "rolling": table / "county_storm.csv"}
    features = {"regression": candidate_features_csv, "neighbor": candidate_features_csv,
                "rolling": table / "candidate_features.csv"}
    for name, record in records.items():
        assert record["input_sha256"] == regression.sha256(tables[name]), name
        assert record["features_sha256"] == regression.sha256(features[name]) and record["features_read"] is False
        assert record["commit"] and isinstance(record["storm_join_files_changed_since_commit"], list)
    assert "candidate" not in summary and json.loads((output / "regression_metrics.json").read_text())["provenance"]
    assert "design" not in summary
    assert regression.records_baseline_provenance(output) and not regression.records_baseline_provenance(tmp_path)
    outside = regression.run(county_storm_csv, tmp_path / "outside", features_path=candidate_features_csv,
                             design="original")
    assert not {"provenance", "candidate", "design"} & set(outside)


# ------------------------------------------------------------------------------------- output guards

def test_output_guards_keep_candidate_runs_out_of_the_main_results(tmp_path):
    results, candidates = regression.RESULTS, regression.CANDIDATE_RESULTS
    for name in CANDIDATES:
        with pytest.raises(SystemExit):
            regression.guard_output_dir(results, name)
        with pytest.raises(SystemExit):
            regression.guard_output_dir(candidates / "baseline", name)
        regression.guard_output_dir(candidates / name, name)
        regression.guard_output_dir(tmp_path / name, name)
    with pytest.raises(SystemExit):
        regression.guard_output_dir(candidates / "C2", "C1")
    with pytest.raises(SystemExit):
        regression.guard_output_dir(results / "C1", "C1")
    with pytest.raises(SystemExit):
        regression.guard_output_dir(candidates / "C1")  # a no-candidate run never writes into a candidate folder
    with pytest.raises(SystemExit):
        regression.guard_output_dir(candidates / "C1", design="original")
    # The pre-registered baseline is the original design; the adopted default never writes there.
    regression.guard_output_dir(candidates / "baseline", design="original")
    with pytest.raises(SystemExit, match="original"):
        regression.guard_output_dir(candidates / "baseline")
    with pytest.raises(SystemExit, match="original"):
        regression.guard_output_dir(candidates / "baseline", design="adopted")
    # storm_join/results and every folder in it hold the adopted design's outputs; the original design writes outside
    # storm_join/results or into results/candidates/baseline, nowhere else.
    regression.guard_output_dir(results)
    regression.guard_output_dir(results, design="adopted")
    with pytest.raises(SystemExit, match="adopted design"):
        regression.guard_output_dir(results, design="original")
    for folder in ("sensitivity_censored", "leave_out", "leave_out/AL062018", "plots", "a_new_folder/below"):
        with pytest.raises(SystemExit, match="adopted design"):
            regression.guard_output_dir(results / folder, design="original")
        if folder == "sensitivity_censored":
            continue  # adopted runs write there only with the censored switch (the test below)
        regression.guard_output_dir(results / folder)
        regression.guard_output_dir(results / folder, design="adopted")
    with pytest.raises(SystemExit, match="adopted design"):
        regression.guard_output_dir(results / "candidates" / ".." / "sensitivity_censored", design="original")
    regression.guard_output_dir(tmp_path / "original", design="original")
    regression.guard_output_dir(candidates / "C2", "C2", design="original")  # a candidate is the original design
    with pytest.raises(ValueError, match="relative to the original design"):
        regression.guard_output_dir(candidates / "C2", "C2", design="adopted")


def test_candidate_runs_refuse_storm_join_results_before_any_work(monkeypatch):
    results = regression.RESULTS
    outputs = ("rolling_storms.csv", "rolling_counties.csv", "rolling_summary.json", "rolling_forecasts.csv",
               "regression_metrics.json", "regression_predictions.csv", "neighbor_metrics.json",
               "neighbor_predictions.csv", "neighbor_weights.csv")

    def stamps():
        return {name: (results / name).stat().st_mtime_ns if (results / name).exists() else None for name in outputs}

    before = stamps()
    with pytest.raises(SystemExit):
        rolling_evaluation.run(results / "county_storm.csv", results, candidate="C4")
    with pytest.raises(SystemExit):
        regression.run(results / "county_storm.csv", results, candidate="C4")
    with pytest.raises(SystemExit):
        neighbor_prediction.run(results / "county_storm.csv", results, candidate="C1")
    for module in (rolling_evaluation, regression, neighbor_prediction):
        monkeypatch.setattr("sys.argv", ["prog", "--candidate", "C1", "--output-dir", str(results)])
        with pytest.raises(SystemExit):
            module.main()
    # The original design never overwrites the adopted design's main results either.
    for module in (rolling_evaluation, regression, neighbor_prediction, allocation_backtest):
        with pytest.raises(SystemExit, match="adopted design"):
            module.run(results / "county_storm.csv", results, design="original")
        monkeypatch.setattr("sys.argv", ["prog", "--original"])
        with pytest.raises(SystemExit, match="adopted design"):
            module.main()
    assert stamps() == before
    assert json.loads(json.dumps(regression.CANDIDATES["C5"].describe()))["point_extras"] == ["ha_q90"]


def test_the_original_design_never_writes_into_folders_of_the_adopted_outputs(tmp_path, monkeypatch):
    """The censored-label sensitivity run, the leave-out refits and any other folder of storm_join/results hold
    adopted-design outputs: an original-design run is refused there before any work, through run() and the command
    line, with the censored switch on or off. The input does not exist, so a run the guard let through would stop at
    once without writing anything."""
    results, missing = regression.RESULTS, tmp_path / "missing.csv"
    folders = (results / "sensitivity_censored", results / "leave_out" / "AL062018", results / "new_folder")

    def stamps():
        return {path: path.stat().st_mtime_ns for folder in folders if folder.exists() for path in folder.iterdir()}

    before = stamps()
    for exclude in (False, True):
        monkeypatch.setattr(regression, "EXCLUDE_CENSORED", exclude)
        for folder in folders:
            for module in (rolling_evaluation, regression, neighbor_prediction, allocation_backtest):
                with pytest.raises(SystemExit, match="adopted design"):
                    module.run(missing, folder, design="original")
                monkeypatch.setattr("sys.argv", ["prog", "--original", "--input", str(missing), "--output-dir",
                                                 str(folder)])
                with pytest.raises(SystemExit, match="adopted design"):
                    module.main()
    assert stamps() == before and not (results / "new_folder").exists()


def test_only_the_censored_sensitivity_run_writes_into_sensitivity_censored(tmp_path, monkeypatch):
    """results/sensitivity_censored holds the run fitted without the lower-bound labels, which notebook 04 reads.
    A run without STORM_JOIN_EXCLUDE_CENSORED=1 (the prefix forgotten) would silently replace it with an ordinary
    fit, so it is refused there before any work; with the switch the run is allowed, and still never writes into
    storm_join/results itself. The input does not exist, so a run the guard let through could not write."""
    folder, missing = regression.SENSITIVITY_RESULTS, tmp_path / "missing.csv"

    def stamps():
        return {path: path.stat().st_mtime_ns for path in folder.iterdir()} if folder.exists() else {}

    before = stamps()
    monkeypatch.setattr(regression, "EXCLUDE_CENSORED", False)
    for path in (folder, folder / "below"):
        for design in (None, "adopted"):
            with pytest.raises(SystemExit, match="STORM_JOIN_EXCLUDE_CENSORED=1"):
                regression.guard_output_dir(path, design=design)
    for module in (rolling_evaluation, regression, neighbor_prediction, allocation_backtest):
        with pytest.raises(SystemExit, match="STORM_JOIN_EXCLUDE_CENSORED=1"):
            module.run(missing, folder)
        monkeypatch.setattr("sys.argv", ["prog", "--input", str(missing), "--output-dir", str(folder)])
        with pytest.raises(SystemExit, match="STORM_JOIN_EXCLUDE_CENSORED=1"):
            module.main()
    monkeypatch.setattr(regression, "EXCLUDE_CENSORED", True)
    regression.guard_output_dir(folder)
    regression.guard_output_dir(folder, design="adopted")
    with pytest.raises(SystemExit, match="sensitivity check"):
        regression.guard_output_dir(regression.RESULTS)
    assert stamps() == before


def test_allocation_backtest_never_writes_inside_results_candidates(county_storm_csv, tmp_path, monkeypatch):
    """The backtest takes no part in the pre-registered evaluation, so every folder inside results/candidates is
    refused before any work, in either design, through run() and the command line."""
    real, missing = regression.CANDIDATE_RESULTS, tmp_path / "missing.csv"
    for folder in (real, real / "baseline", real / "C3", real / "baseline" / "below"):
        with pytest.raises(SystemExit, match="allocation_backtest never writes inside"):
            regression.guard_outside_candidates(folder, "allocation_backtest")
    regression.guard_outside_candidates(regression.RESULTS, "allocation_backtest")
    regression.guard_outside_candidates(tmp_path, "allocation_backtest")
    # The reviewers' command on the real folder; the input does not exist, so nothing could be written.
    before = {path: path.stat().st_mtime_ns for path in real.rglob("*")}
    monkeypatch.setattr("sys.argv", ["prog", "--original", "--input", str(missing), "--output-dir",
                                     str(real / "baseline")])
    with pytest.raises(SystemExit, match="allocation_backtest never writes inside"):
        allocation_backtest.main()
    assert {path: path.stat().st_mtime_ns for path in real.rglob("*")} == before
    # The entry points on a stand-in for results/candidates, with a real input.
    candidates = tmp_path / "results" / "candidates"
    monkeypatch.setattr(regression, "CANDIDATE_RESULTS", candidates)
    monkeypatch.setattr(regression, "BASELINE_RESULTS", candidates / "baseline")
    for folder in (candidates / "baseline", candidates / "C3", candidates):
        for design in ("original", None):
            with pytest.raises(SystemExit, match="allocation_backtest never writes inside"):
                allocation_backtest.run(county_storm_csv, folder, design=design)
            monkeypatch.setattr("sys.argv", ["prog", "--input", str(county_storm_csv), "--output-dir", str(folder),
                                             *(["--original"] if design else [])])
            with pytest.raises(SystemExit, match="allocation_backtest never writes inside"):
                allocation_backtest.main()
    assert not candidates.exists()
    # The evaluation's own commands still write the baseline there.
    regression.guard_output_dir(candidates / "baseline", design="original")
