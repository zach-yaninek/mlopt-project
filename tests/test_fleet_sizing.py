"""Fleet-sizing variants of the rolling evaluation and their pre-registered comparison (fleet_sizing_plan.md).

Synthetic tables only. A default run must reproduce a run made before the variants existed. A variant's fleets
must be its forecast times its scale, storm by storm, and k must equalize total crews. The guards and refusals must
stop runs in the wrong folder, or variants of the wrong design, before any work. The comparison's metrics and
decision rule are recomputed independently on a tiny case.
"""

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from conftest import FIELDS, synthetic_rows, write_candidate_features
from storm_join import allocation_backtest, fleet_sizing, neighbor_prediction, regression, rolling_evaluation
from storm_join.baselines import fleet_budgets, storm_slices
from storm_join.rolling_evaluation import POLICIES, Fleets, Season, all_settings


SMALL_GRIDS = {
    "knn": [{"k": 5}, {"k": 10}],
    "tree": [{"max_depth": 2, "min_samples_leaf": 5}],
    "rf": [{"max_depth": 3, "min_samples_leaf": 5, "max_features": 0.8, "n_estimators": 20}],
}
SEASONS = (2022, 2023)  # one season in each of the plan's sub-periods
CHOICES = {"ridge": {"alpha": 0.1}, "ridge_candidate": {"alpha": 0.3}}
ROLLING_FILES = ("rolling_storms.csv", "rolling_counties.csv", "rolling_forecasts.csv", "rolling_reference_crews.csv",
                 "rolling_frontier.csv", "rolling_integer.csv")
TIMING_COLUMNS = ("cvar_90_seconds", "integer_cvar_90_seconds")
# The default run below (SEASONS, every setting, SMALL_GRIDS, 40 draws) made with the code before fleet-sizing variants
# existed (commit 407cd89), fingerprinted by run_fingerprint: per CSV, its header and every text column as digests and
# every numeric column's sum and sum of squares; for the summary, digests of its key paths and text leaves and the
# sum and sum of squares of its numbers under each top-level key, without run and solver times or provenance values.
PRE_CHANGE = {
    'rolling_storms.csv': {
        'columns': 'fa4f746b7f86ea4a', 'rows': 54, 'setting': 'd3c01871d865df9c', 'storm_id': '64b4cf127a658fb6',
        'storm_name': '01813f60ebf4d9c7', 'season': (109215, 220887351), 'roster_counties': (432, 3456),
        'scored_counties': (414, 3186), 'fleet': (1712.24968349, 112869.992361),
        'realized_demand': (5408.768, 1016497.37333), 'oracle_loss': (16293.2745571, 13446711.3795),
        'unconditional_loss': (18569.4639897, 14686057.5374), 'unconditional_unscored_share': (2.25, 0.28125),
        'size_only_loss': (17477.1290355, 13823197.6938), 'size_only_unscored_share': (4.16294320131, 1.00888161198),
        'practitioner_loss': (17783.3834108, 13988787.3803),
        'practitioner_unscored_share': (6.28765302497, 2.45717391301), 'ridge_loss': (16945.2322576, 13611659.7427),
        'ridge_unscored_share': (5.06386497432, 1.46254087569), 'quantile_loss': (16879.3677201, 13601426.2345),
        'quantile_unscored_share': (5.04628864721, 1.45387427721), 'knn_loss': (17037.1330626, 13649257.1391),
        'knn_unscored_share': (5.32416832409, 1.61128383014), 'tree_loss': (16852.6791562, 13604544.9792),
        'tree_unscored_share': (3.93774494638, 1.34209803629), 'rf_loss': (16787.4571092, 13583323.3299),
        'rf_unscored_share': (4.331554925, 1.24620315067), 'storm_scenarios_loss': (17225.8049417, 13716508.7313),
        'storm_scenarios_unscored_share': (6.00649383031, 2.20386095951),
        'cvar_80_loss': (17061.5025772, 13669956.5018), 'cvar_80_unscored_share': (4.33469161095, 1.75057925569),
        'cvar_90_loss': (17297.8271576, 13739730.4678), 'cvar_90_unscored_share': (6.03347800314, 2.2211732436),
        'cvar_95_loss': (17248.5831655, 13724994.7919), 'cvar_95_unscored_share': (6.10292436652, 2.25907893116),
        'robust_loss': (17215.8045163, 13696174.8096), 'robust_unscored_share': (6.03897617686, 2.22118357579),
        'effective_scenarios': (1215, 27459), 'largest_scenario_probability': (2.41071428571, 0.108099489796),
    },
    'rolling_counties.csv': {
        'columns': 'ef80d5a651b71057', 'rows': 48, 'season': (97080, 196344312), 'storm_id': 'd61e1f0427934c81',
        'fips_code': (623448, 8127176648), 'county': '62a822473aec54fa', 'customers_served': (3064890, 549928346146),
        'scored': '382f4209ea988aca', 'observed_excess_customers_out': (569344, 22892859992),
        'unconditional_crews': (134.281881223, 548.46714357), 'size_only_crews': (134.281881223, 1170.73457897),
        'practitioner_crews': (134.281881223, 954.726145198), 'ridge_crews': (134.281881223, 1007.73568109),
        'quantile_crews': (134.281881223, 1008.35684128), 'knn_crews': (134.281881223, 1221.781715),
        'tree_crews': (134.281881223, 1477.65234771), 'rf_crews': (134.281881223, 1531.14638355),
        'storm_scenarios_crews': (134.281881223, 1491.1088033), 'cvar_80_crews': (134.281881223, 1500.50294719),
        'cvar_90_crews': (134.281881223, 1491.1088033), 'cvar_95_crews': (134.281881223, 1491.1088033),
        'robust_crews': (134.281881223, 1491.1088033),
    },
    'rolling_forecasts.csv': {
        'columns': 'b2a2ea3299901553', 'rows': 48, 'season': (97080, 196344312), 'storm_id': 'd61e1f0427934c81',
        'fips_code': (623448, 8127176648), 'scored': (46, 46), 'customers_served': (3064890, 549928346146),
        'observed_excess_customers_out': (569344, 22892859992), 'current_fraction': (9.18851334677, 2.40405047788),
        'candidate_fraction': (9.74664351875, 3.27981386003), 'rf_fraction': (9.92527259042, 3.26918347567),
    },
    'rolling_reference_crews.csv': {
        'columns': '44ee888ef7c9a577', 'rows': 432, 'setting': 'b5c3bf5e90a972b3', 'season': (873720, 1767098808),
        'storm_id': '943fc815096afb79', 'fips_code': (5611032, 73144589832),
        'unconditional_crews': (1583.85006778, 9431.00809493), 'size_only_crews': (1712.24968349, 29904.0075924),
        'practitioner_crews': (1712.24968349, 24743.2759322),
    },
    'rolling_frontier.csv': {
        'columns': 'd853a652b96987e8', 'rows': 36, 'storm_id': '1072cfeb00991cfa', 'season': (72810, 147258234),
        'risk_weight': (20.4, 16.11), 'scored_counties': (276, 2124), 'realized_loss': (10735.0845931, 5391143.24915),
        'planned_mean_loss': (10339.5624338, 3570253.67356), 'planned_cvar90_loss': (20217.0256896, 13703981.6327),
        'predicted_scored_mean_loss': (9894.09835955, 3436632.57039),
        'predicted_scored_cvar90_loss': (19368.9741632, 13241061.1972),
    },
    'rolling_integer.csv': {
        'columns': '2d415f4b19ffda78', 'rows': 6, 'storm_id': 'aa4ee8f8069922f2', 'season': (12135, 24543039),
        'roster_counties': (48, 384), 'scored_counties': (46, 354), 'fleet': (134.281881223, 4387.73714856),
        'whole_fleet': (133, 4339), 'storm_scenarios_full_fleet_loss': (1789.18076551, 898523.874859),
        'cvar_90_full_fleet_loss': (1789.18076551, 898523.874859),
        'storm_scenarios_loss': (1792.96690691, 900874.068689),
        'integer_storm_scenarios_loss': (1803.101, 903244.208029), 'cvar_90_loss': (1792.96690691, 900874.068689),
        'integer_cvar_90_loss': (1798.611, 902381.185129), 'integer_cvar_90_time_limited': '488de201e335d1c7',
        'integer_cvar_90_status': '3f0834d6352c1f76',
    },
    'rolling_summary.json': {
        'paths': '62d1325f56f7e244', 'texts': 'd84206c53cd59e2b', 'test_seasons': (4045, 8181013),
        'settings': (9625.35, 11252082.4475), 'eligibility': (781, 197835), 'selections': (84.62, 979.5602),
        'risk_plans_tied_with_expected_loss': (27.5, 24.5833333333),
        'settings_results/primary': (25826.5497864, 16332006.5291),
        'settings_results/fleet_10pct': (30112.9536349, 21762752.2583),
        'settings_results/fleet_50pct': (16193.8906635, 9726969.26934),
        'settings_results/fleet_100pct': (-2070.56974379, 8662818.68981),
        'settings_results/ratio_2': (12825.4481296, 4088376.1494),
        'settings_results/ratio_9': (58210.2468784, 82533111.1918),
        'settings_results/fixed_25_cpc_500': (68531.8466162, 101968415.158),
        'settings_results/fixed_25_cpc_1000': (27927.2036486, 20276226.5513),
        'settings_results/fixed_25_cpc_2000': (11284.3445265, 3906300.16588),
        'frontier': (12867.2135505, 6502871.40154), 'integer': (1800.33465747, 536646.306318),
        'design': (155.368422591, 1874.55980434),
    },
}


def read(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, fields=None):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def small(patch):
    patch.setattr(rolling_evaluation, "GRIDS", SMALL_GRIDS)
    patch.setattr(rolling_evaluation, "SCENARIO_BANDWIDTHS", (None, 1.0))
    patch.setattr(rolling_evaluation, "ROBUST_GAMMAS", (1, 2))
    patch.setattr(rolling_evaluation, "BOOTSTRAP_DRAWS", 40)


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """The synthetic county-storm table and its candidate features."""
    folder = tmp_path_factory.mktemp("fleet_sizing_table")
    write(folder / "county_storm.csv", synthetic_rows(), FIELDS)
    write_candidate_features(folder / "candidate_features.csv", read(folder / "county_storm.csv"))
    return folder


@pytest.fixture(scope="module")
def main_run(table):
    """A default rolling run of the adopted design, every setting: the main run the variants are compared with."""
    with pytest.MonkeyPatch.context() as patch:
        small(patch)
        summary = rolling_evaluation.run(table / "county_storm.csv", table / "main", seasons=SEASONS,
                                         features_path=table / "candidate_features.csv")
    return summary, table / "main"


@pytest.fixture(scope="module")
def evaluation(table, main_run):
    """The whole evaluation: k, both variants and fleet_sizing.json, written outside storm_join/results."""
    with pytest.MonkeyPatch.context() as patch:
        small(patch)
        report = fleet_sizing.run(main_run[1], table / "fleet_sizing", input_path=table / "county_storm.csv",
                                  features_path=table / "candidate_features.csv")
    return report, table / "fleet_sizing"


def table_rows(table):
    """The synthetic rows with their candidate features, and the rows eligible for fitting and scoring."""
    with (table / "county_storm.csv").open(newline="") as stream:
        rows = regression.attach_candidate_features(list(csv.DictReader(stream)), table / "candidate_features.csv")
    return rows, [row for row in rows if regression.exclusion_reason(row) is None]


def block(table, year):
    """The adopted design's block for one season, fitted on every earlier season."""
    rows, eligible = table_rows(table)
    return rolling_evaluation.Block.build([row for row in eligible if int(row["season"]) < year],
                                          allocation_backtest.group_rosters(rows, [year]),
                                          [row for row in eligible if int(row["season"]) == year],
                                          regression.forecast_entry())


def season(table, fleets=None, year=2023):
    """A test season's fitted models on the adopted design, with given choices and fleets (default: the base rule)."""
    return Season(block(table, year), choices=CHOICES, fleets=Fleets() if fleets is None else fleets)


# ------------------------------------------------------------------------------------- fingerprints

def digest(texts):
    return hashlib.sha256("\n".join(texts).encode()).hexdigest()[:16]


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def csv_fingerprint(path):
    """A CSV's header and text columns as digests, and each numeric column's sum and sum of squares."""
    rows = read(path)
    columns = [column for column in rows[0] if column not in TIMING_COLUMNS]
    result = {"columns": digest(columns), "rows": len(rows)}
    for column in columns:
        values = [row[column] for row in rows]
        numbers = [number(value) for value in values if value != ""]
        if numbers and None not in numbers:
            result[column] = (sum(numbers), sum(value * value for value in numbers))
        else:
            result[column] = digest(values)
    return result


def summary_fingerprint(summary):
    """Digests of a summary's key paths and text leaves, and its numbers' sum and sum of squares by top-level key."""
    paths, texts, sums = [], [], {}

    def walk(value, path, group):
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{path}/{key}", group)
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]", group)
            return
        paths.append(path)
        if path.endswith("seconds"):
            return
        if value is None or isinstance(value, (bool, str)):
            texts.append(f"{path}={value}")
        else:
            total = sums.setdefault(group, [0.0, 0.0])
            total[0] += float(value)
            total[1] += float(value) ** 2

    for key, value in summary.items():
        if key == "provenance":
            paths += [f"/provenance/{name}" for name in value]
        elif key == "settings_results":
            for setting, result in value.items():
                walk(result, f"/{key}/{setting}", f"{key}/{setting}")
        else:
            walk(value, f"/{key}", key)
    return {"paths": digest(paths), "texts": digest(texts), **{group: tuple(total) for group, total in sums.items()}}


def run_fingerprint(folder):
    folder = Path(folder)
    return {**{name: csv_fingerprint(folder / name) for name in ROLLING_FILES},
            "rolling_summary.json": summary_fingerprint(json.loads((folder / "rolling_summary.json").read_text()))}


# ------------------------------------------------------------------------------------- defaults unchanged

def test_a_default_run_reproduces_the_run_made_before_the_variants(main_run):
    summary, output = main_run
    found = run_fingerprint(output)
    assert found.keys() == PRE_CHANGE.keys()
    for name, expected in PRE_CHANGE.items():
        assert found[name].keys() == expected.keys(), name
        for key, value in expected.items():
            if isinstance(value, tuple):
                assert found[name][key] == pytest.approx(value, rel=1e-9, abs=1e-9), (name, key)
            else:
                assert found[name][key] == value, (name, key)
    saved = json.loads((output / "rolling_summary.json").read_text())
    assert "fleet_sizing" not in summary and "fleet_sizing" not in saved


def test_default_fleets_are_the_base_rule_bit_for_bit(table):
    """The default fleets are exactly the pre-change rule, fleet_fraction x the summed base Ridge forecast."""
    default = season(table)
    assert not default.fleets.variant and default.sizing_fraction is default.budget_fraction
    for setting in all_settings():
        expected = (np.full(len(default.block.sizes), setting.fixed_fleet) if setting.fixed_fleet is not None else
                    fleet_budgets(default.budget_fraction * default.block.customers / setting.customers_per_crew,
                                  default.block.sizes, setting.fleet_fraction))
        assert np.array_equal(default.budgets(setting), expected), setting.name
    default.check_base_budgets()
    assert season(table, Fleets("base", 1)).fleets == Fleets()  # an integer scale of 1 is the default too


# ------------------------------------------------------------------------------------- variant fleets

@pytest.mark.parametrize("forecast, scale", [("adopted", 1.0), ("adopted", 1.7), ("base", 0.6)])
def test_variant_fleets_are_the_forecast_times_the_scale_storm_by_storm(table, forecast, scale):
    variant = season(table, Fleets(forecast, scale))
    assert variant.fleets.variant
    variant.check_base_budgets()
    fraction = variant.point_fraction if forecast == "adopted" else variant.budget_fraction
    customers = variant.block.customers
    for setting in all_settings():
        budgets = variant.budgets(setting)
        if setting.fixed_fleet is not None:
            assert np.all(budgets == setting.fixed_fleet), setting.name  # fixed fleets are unchanged
            continue
        for rows, fleet in zip(storm_slices(variant.block.sizes), budgets, strict=True):
            total = sum(fraction[i] * customers[i] for i in range(rows.start, rows.stop))
            assert fleet == pytest.approx(setting.fleet_fraction * scale * total / setting.customers_per_crew,
                                          rel=1e-12), setting.name


def test_check_base_budgets_catches_variant_fleets_from_another_forecast(table):
    adopted = season(table, Fleets("adopted", 1.3))
    assert not np.array_equal(adopted.point_fraction, adopted.budget_fraction)
    adopted.point_fraction = adopted.budget_fraction  # fleets from the base Ridge are refused
    with pytest.raises(AssertionError, match="adopted design's Ridge"):
        adopted.check_base_budgets()
    scaled = season(table, Fleets("adopted", 1.3))
    scaled.budgets = season(table, Fleets("adopted", 1.0)).budgets  # fleets without the scale are refused
    with pytest.raises(AssertionError, match="x 1.3 x"):
        scaled.check_base_budgets()
    default = season(table)
    default.budget_fraction = default.point_fraction  # and a default run's fleets from the adopted Ridge
    with pytest.raises(AssertionError, match="11-feature base Ridge"):
        default.check_base_budgets()


def test_variants_need_the_adopted_design(table):
    adopted = season(table).block
    original = rolling_evaluation.Block(**{**vars(adopted), "entry": None})
    with pytest.raises(ValueError, match="adopted design only"):
        Season(original, choices=CHOICES, fleets=Fleets("adopted", 1.0))
    Season(original, choices=CHOICES)  # the original design keeps its base fleets


def test_selection_uses_the_variants_own_fleets(table, monkeypatch):
    """Hyperparameters for 2023 are chosen on 2022 under the variant's fleets, as run() builds that block."""
    built, real = [], rolling_evaluation.Season

    def recording(*args, **options):
        built.append(options.get("fleets"))
        return real(*args, **options)

    small(monkeypatch)
    monkeypatch.setattr(rolling_evaluation, "Season", recording)
    rows, eligible = table_rows(table)
    validation = [row for row in eligible if row["season"] == "2022"]
    selection = rolling_evaluation.Block.build([row for row in eligible if int(row["season"]) < 2022],
                                               allocation_backtest.group_rosters(rows, [2022]), validation,
                                               regression.forecast_entry())
    fleets = Fleets("adopted", 1.4)
    choices = rolling_evaluation.select(selection, validation, fleets)
    assert built == [fleets] and {"ridge", "ridge_candidate", "bandwidth", "gamma"} <= set(choices)


# ------------------------------------------------------------------------------------- the variants' outputs

def test_the_evaluation_runs_both_variants_with_their_fleet_sizing_block(evaluation, main_run):
    report, folder = evaluation
    k = report["scale"]["k"]
    assert report["scale"]["variants"] == {"equal_crews": k, "as_is": 1.0}
    for name, scale in (("equal_crews", k), ("as_is", 1.0)):
        summary = json.loads((folder / name / "rolling_summary.json").read_text())
        record = summary["fleet_sizing"]
        assert (record["forecast"], record["scale"]) == ("adopted", scale)
        assert record["plan"] == "storm_join/fleet_sizing_plan.md"
        assert record["plan_sha256"] == regression.sha256(rolling_evaluation.FLEET_SIZING_PLAN_FILE)
        assert "never reads this run" in record["note"]
        assert [setting["name"] for setting in summary["settings"]] == list(fleet_sizing.SETTINGS)
        assert summary["design"]["candidate"] == "C3" and "fleet_sizing" in summary["design"]["rolling_fleets"]
        assert "fleet-sizing variant" in summary["design"]["fleets"]
        assert summary["test_seasons"] == list(SEASONS)
        assert report["checks"]["variants"][name]["fleet_sizing"] == record
    assert set(fleet_sizing.SETTINGS) == {setting.name for setting in all_settings() if setting.fixed_fleet is None}


def test_variant_fleets_follow_the_adopted_forecast_in_the_saved_outputs(evaluation, main_run):
    report, folder = evaluation
    main_forecasts = read(main_run[1] / "rolling_forecasts.csv")
    settings = {setting.name: setting for setting in all_settings()}
    for name, scale in (("equal_crews", report["scale"]["k"]), ("as_is", 1.0)):
        forecasts = read(folder / name / "rolling_forecasts.csv")
        assert [(row["current_fraction"], row["candidate_fraction"]) for row in forecasts] == [
            (row["current_fraction"], row["candidate_fraction"]) for row in main_forecasts]
        totals = {}
        for row in forecasts:
            key = (row["season"], row["storm_id"])
            totals[key] = totals.get(key, 0.0) + float(row["candidate_fraction"]) * float(row["customers_served"])
        storms = read(folder / name / "rolling_storms.csv")
        assert {row["setting"] for row in storms} == set(fleet_sizing.SETTINGS)
        for row in storms:
            setting = settings[row["setting"]]
            total = totals[row["season"], row["storm_id"]]
            expected = setting.fleet_fraction * scale * total / setting.customers_per_crew
            assert float(row["fleet"]) == pytest.approx(expected, rel=1e-12)


def test_k_equalizes_total_crews_in_every_forecast_scaled_setting(evaluation, main_run):
    report, folder = evaluation
    forecasts = read(main_run[1] / "rolling_forecasts.csv")
    base = sum(float(row["current_fraction"]) * float(row["customers_served"]) for row in forecasts)
    adopted = sum(float(row["candidate_fraction"]) * float(row["customers_served"]) for row in forecasts)
    k = report["scale"]["k"]
    assert k == pytest.approx(base / adopted, rel=1e-12) and k != pytest.approx(1)
    main_storms = read(main_run[1] / "rolling_storms.csv")
    for setting in fleet_sizing.SETTINGS:
        main_total = sum(float(row["fleet"]) for row in main_storms if row["setting"] == setting)
        totals = {name: sum(float(row["fleet"]) for row in read(folder / name / "rolling_storms.csv")
                            if row["setting"] == setting) for name in fleet_sizing.VARIANTS}
        assert totals["equal_crews"] == pytest.approx(main_total, rel=1e-12)
        assert totals["as_is"] == pytest.approx(main_total / k, rel=1e-12)
        recorded = report["crew_totals"]["equal_crews"][setting]["2018-2025"]
        assert recorded["variant"] == pytest.approx(main_total, rel=1e-12) and recorded["storms"] == 6
    # The fleets are split differently, so per-storm fleets differ while the totals agree.
    primary = [float(row["fleet"]) for row in read(folder / "equal_crews" / "rolling_storms.csv")
               if row["setting"] == "primary"]
    assert not np.allclose(primary, [float(row["fleet"]) for row in main_storms if row["setting"] == "primary"])


def test_the_report_holds_every_metric_and_the_decision(evaluation, main_run):
    report, folder = evaluation
    saved = json.loads((folder / "fleet_sizing.json").read_text())
    assert saved["decision"]["outcome"] in (fleet_sizing.BETTER, fleet_sizing.WORSE, fleet_sizing.NO_DIFFERENCE)
    assert saved["decision"]["call"] == fleet_sizing.CALLS[saved["decision"]["outcome"]]
    assert set(saved["metrics"]) == set(fleet_sizing.VARIANTS)
    for variant in fleet_sizing.VARIANTS:
        assert set(saved["metrics"][variant]) == set(fleet_sizing.SETTINGS)
        for setting in fleet_sizing.SETTINGS:
            periods = saved["metrics"][variant][setting]
            assert [periods[period]["storms"] for period in fleet_sizing.PERIODS] == [6, 3, 3]
            assert set(periods["2018-2025"]["policies"]) == set(POLICIES)
    assert [saved["forecast_accuracy"][period]["storms"] for period in fleet_sizing.PERIODS] == [6, 3, 3]
    # Perfect foresight's difference recomputed from the saved storms.
    main = {(row["season"], row["storm_id"]): float(row["oracle_loss"])
            for row in read(main_run[1] / "rolling_storms.csv") if row["setting"] == "primary"}
    variant = {(row["season"], row["storm_id"]): float(row["oracle_loss"])
               for row in read(folder / "equal_crews" / "rolling_storms.csv") if row["setting"] == "primary"}
    assert saved["decision"]["perfect_foresight_mean_loss"]["difference"] == pytest.approx(
        np.mean([variant[key] - main[key] for key in main]), rel=1e-12, abs=1e-12)
    provenance = saved["provenance"]
    assert provenance["plan"] == "storm_join/fleet_sizing_plan.md" and provenance["variants_run_here"] is True
    assert provenance["input_sha256"] == regression.sha256(folder.parent / "county_storm.csv")
    assert provenance["files"][str(folder / "equal_crews" / "rolling_storms.csv")] == regression.sha256(
        folder / "equal_crews" / "rolling_storms.csv")
    assert saved["checks"]["main_run_fleets"]["max_relative_difference"] <= 1e-9
    # --compare-only reads the saved variants back and reproduces the report.
    again = fleet_sizing.run(main_run[1], folder, compare_only=True, input_path=folder.parent / "county_storm.csv",
                             features_path=folder.parent / "candidate_features.csv")
    assert again["metrics"] == report["metrics"] and again["decision"] == report["decision"]
    assert again["provenance"]["variants_run_here"] is False


def test_the_comparison_refuses_main_runs_and_variants_that_are_not_the_plans(evaluation, main_run, tmp_path):
    _, folder = evaluation
    inputs = {"input_path": folder.parent / "county_storm.csv",
              "features_path": folder.parent / "candidate_features.csv"}

    def copy(source, name):
        target = tmp_path / name
        shutil.copytree(source, target)
        return target

    with pytest.raises(SystemExit, match="fleet-sizing variant"):
        fleet_sizing.run(folder / "equal_crews", tmp_path / "out", compare_only=True, **inputs)
    for name, change in (("candidate", {"candidate": {"id": "C3"}}), ("original", {"design": None})):
        bad = copy(main_run[1], name)
        summary = json.loads((bad / "rolling_summary.json").read_text())
        (bad / "rolling_summary.json").write_text(json.dumps({**summary, **change}))
        with pytest.raises(SystemExit):
            fleet_sizing.run(bad, tmp_path / "out", compare_only=True, **inputs)
    with pytest.raises(SystemExit, match="lacks rolling_summary.json"):
        fleet_sizing.run(tmp_path / "empty", tmp_path / "out", compare_only=True, **inputs)
    # A main run whose fleets do not come from current_fraction.
    tampered = copy(main_run[1], "tampered")
    rows = read(tampered / "rolling_storms.csv")
    rows[1]["fleet"] = str(float(rows[1]["fleet"]) * 1.01)
    write(tampered / "rolling_storms.csv", rows)
    with pytest.raises(ValueError, match="not the"):
        fleet_sizing.run(tampered, tmp_path / "out", compare_only=True, **inputs)
    # Variants run with another scale than k.
    variants = copy(folder, "variants")
    summary = json.loads((variants / "equal_crews" / "rolling_summary.json").read_text())
    summary["fleet_sizing"]["scale"] *= 1.001
    (variants / "equal_crews" / "rolling_summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="does not record the equal_crews"):
        fleet_sizing.run(main_run[1], variants, compare_only=True, **inputs)
    # Variants must read the main run's input table.
    other = write(tmp_path / "other.csv", read(folder.parent / "county_storm.csv")[:-1])
    with pytest.raises(SystemExit, match="not the one the main run"):
        fleet_sizing.run(main_run[1], tmp_path / "rerun", input_path=other, features_path=inputs["features_path"])
    assert not (tmp_path / "rerun").exists()
    # A report made from saved variants names the main run's inputs too.
    with pytest.raises(SystemExit, match="not the one the main run"):
        fleet_sizing.run(main_run[1], variants, compare_only=True, input_path=other,
                         features_path=inputs["features_path"])


def edit_rows(path, change):
    """Apply ``change`` to the first row it accepts (it returns True there) and save the file."""
    rows = read(path)
    next(row for row in rows if change(row))
    write(path, rows)


def edit_summary(path, change):
    summary = json.loads(path.read_text())
    change(summary)
    path.write_text(json.dumps(summary))


def raise_oracle(row):
    if row["setting"] == "primary" and row["oracle_loss"]:
        row["oracle_loss"] = str(float(row["oracle_loss"]) + 1.0)
        return True
    return False


def unscore(row):
    if row["scored"] == "1":
        row["scored"], row["observed_excess_customers_out"] = "0", ""
        return True
    return False


def nudge_candidate(row):
    row["candidate_fraction"] = str(float(row["candidate_fraction"]) + 1e-6)
    return True


@pytest.mark.parametrize("edit, match", [
    # A variant's perfect-foresight loss off shortage x (demand - fleet)+.
    (lambda main, out: edit_rows(out / "equal_crews" / "rolling_storms.csv", raise_oracle), "Perfect foresight's"),
    # The main run's forecasts, behind the accuracy metrics, scored on other counties than its storm rows.
    (lambda main, out: edit_rows(main / "rolling_forecasts.csv", unscore), "does not match its"),
    # A variant run under another text of the plan.
    (lambda main, out: edit_summary(out / "as_is" / "rolling_summary.json",
                                    lambda summary: summary["fleet_sizing"].update(plan_sha256="0" * 64)),
     "does not record the as_is"),
    # A variant whose forecasts differ from the main run's.
    (lambda main, out: edit_rows(out / "equal_crews" / "rolling_forecasts.csv", nudge_candidate),
     "differs from the main run"),
    # A variant that chose another quantile penalty, which does not depend on the fleets.
    (lambda main, out: edit_summary(out / "as_is" / "rolling_summary.json",
                                    lambda summary: summary["selections"]["2023"].update(quantile_alpha=123.0)),
     "chose other"),
])
def test_the_comparison_refuses_runs_whose_storms_or_forecasts_disagree(evaluation, main_run, tmp_path, edit, match):
    main, out = tmp_path / "main", tmp_path / "out"
    shutil.copytree(main_run[1], main)
    shutil.copytree(evaluation[1], out)
    edit(main, out)
    with pytest.raises(ValueError, match=match):
        fleet_sizing.run(main, out, compare_only=True, input_path=evaluation[1].parent / "county_storm.csv",
                         features_path=evaluation[1].parent / "candidate_features.csv")


# ------------------------------------------------------------------------------------- guards and refusals

def test_variants_write_only_inside_results_fleet_sizing_or_outside_results(tmp_path, monkeypatch):
    """Through the guard, run() and the command lines, before any work: the input does not exist, so a run the guard
    let through would stop at once without writing anything."""
    results, folder, missing = regression.RESULTS, regression.FLEET_SIZING_RESULTS, tmp_path / "missing.csv"
    for path in (folder, folder / "equal_crews", tmp_path / "variant"):
        regression.guard_output_dir(path, fleet_variant=True)
    for path in (results, results / "new_folder", results / "leave_out" / "AL062018", regression.SENSITIVITY_RESULTS,
                 regression.CANDIDATE_RESULTS / "baseline", regression.CANDIDATE_RESULTS / "C3"):
        with pytest.raises(SystemExit):
            regression.guard_output_dir(path, fleet_variant=True)
    for path in (folder, folder / "equal_crews", folder / "as_is" / "below"):
        with pytest.raises(SystemExit, match="holds the fleet-sizing variants"):
            regression.guard_output_dir(path)
    regression.guard_output_dir(tmp_path / "default")

    def stamps():
        files = [path for path in results.iterdir() if path.is_file()]
        files += list(folder.rglob("*")) if folder.exists() else []
        return {path: path.stat().st_mtime_ns for path in files}

    before = stamps()
    with pytest.raises(SystemExit, match="holds the fleet-sizing variants"):
        rolling_evaluation.run(missing, folder / "equal_crews")
    for options in ({"fleet_forecast": "adopted"}, {"fleet_scale": 1.2}):
        for path in (results, results / "new_folder"):
            with pytest.raises(SystemExit, match="writes inside"):
                rolling_evaluation.run(missing, path, **options)
    for arguments in (["--fleet-forecast", "adopted"], ["--fleet-scale", "0.8", "--output-dir", str(results / "x")],
                      ["--output-dir", str(folder / "as_is")]):
        monkeypatch.setattr("sys.argv", ["prog", "--input", str(missing), *arguments])
        with pytest.raises(SystemExit, match="fleet-sizing variant"):
            rolling_evaluation.main()
    for module in (regression, neighbor_prediction, allocation_backtest):
        with pytest.raises(SystemExit, match="holds the fleet-sizing variants"):
            module.run(missing, folder / "equal_crews")
    for path in (results, results / "new_folder", regression.CANDIDATE_RESULTS):
        with pytest.raises(SystemExit):
            fleet_sizing.run(tmp_path / "absent", path)
        monkeypatch.setattr("sys.argv", ["prog", "--results-dir", str(tmp_path / "absent"), "--output-dir", str(path)])
        with pytest.raises(SystemExit, match="writes inside|candidates|no-candidate"):
            fleet_sizing.main()
    assert stamps() == before and not (results / "new_folder").exists()


def test_variants_are_refused_with_the_original_design_or_a_candidate(tmp_path, monkeypatch):
    missing, output = tmp_path / "missing.csv", tmp_path / "out"
    for design_options in ({"design": "original"}, {"candidate": "C3"}, {"candidate": "C1", "design": "original"}):
        for fleet_options in ({"fleet_forecast": "adopted"}, {"fleet_scale": 2.0},
                              {"fleet_forecast": "adopted", "fleet_scale": 0.5}):
            with pytest.raises(SystemExit, match="adopted design only"):
                rolling_evaluation.run(missing, output, **design_options, **fleet_options)
    for arguments in (["--original", "--fleet-forecast", "adopted"], ["--candidate", "C3", "--fleet-scale", "1.5"]):
        monkeypatch.setattr("sys.argv", ["prog", "--input", str(missing), "--output-dir", str(output), *arguments])
        with pytest.raises(SystemExit, match="adopted design only"):
            rolling_evaluation.main()
    for fleet_options in ({"fleet_forecast": "c3"}, {"fleet_scale": 0}, {"fleet_scale": -1.0},
                          {"fleet_scale": float("nan")}, {"fleet_scale": float("inf")}):
        with pytest.raises(ValueError):
            rolling_evaluation.run(missing, output, **fleet_options)
    for arguments in (["--fleet-scale", "0"], ["--fleet-scale", "-2"], ["--fleet-scale", "x"],
                      ["--fleet-forecast", "c3"]):
        monkeypatch.setattr("sys.argv", ["prog", "--input", str(missing), "--output-dir", str(output), *arguments])
        with pytest.raises(SystemExit) as stopped:
            rolling_evaluation.main()
        assert stopped.value.code == 2  # argparse rejects the value
    # The base Ridge at scale 1 is no variant, so the original design and candidates keep it.
    assert not rolling_evaluation.requested_fleets("base", 1, "C1").variant
    assert not rolling_evaluation.requested_fleets(design="original").variant
    assert not output.exists()


# ------------------------------------------------------------------------------------- the comparison, by hand

TINY_STORMS = ((2019, "AL012019", True), (2020, "AL022020", False), (2021, "AL032021", True),
               (2023, "AL042023", True), (2024, "AL052024", True))


def tiny_run(fleets, demands, oracle, losses, forecasts=()):
    """A run with one primary row per tiny storm; the 2020 storm has no scored county."""
    rows = []
    for index, (season_year, storm_id, scored) in enumerate(TINY_STORMS):
        rows.append({"setting": "primary", "season": str(season_year), "storm_id": storm_id,
                     "scored_counties": "3" if scored else "0", "fleet": str(float(fleets[index])),
                     "realized_demand": str(float(demands[index])),
                     "oracle_loss": str(float(oracle[index])) if scored else "",
                     **{f"{name}_loss": str(float(losses[name][index])) if scored else "" for name in POLICIES}})
    return fleet_sizing.Run(Path("tiny"), {}, rows, list(forecasts))


def tiny_forecasts(rng):
    """Three scored counties and one unscored county per tiny storm."""
    rows = []
    for season_year, storm_id, scored in TINY_STORMS:
        for county in range(4):
            observed = int(rng.integers(0, 40_000)) if scored and county < 3 else None
            rows.append({"season": str(season_year), "storm_id": storm_id, "fips_code": f"{county:05d}",
                         "scored": "1" if observed is not None else "0", "customers_served": "100000",
                         "observed_excess_customers_out": "" if observed is None else str(observed),
                         "current_fraction": str(float(rng.uniform(0, 0.5))),
                         "candidate_fraction": str(float(rng.uniform(0, 0.4)))})
    return rows


def storm_sums(forecasts, storm_id):
    """A tiny storm's realized and forecast customers out over its scored counties."""
    rows = [row for row in forecasts if row["storm_id"] == storm_id and row["scored"] == "1"]
    return (sum(float(row["observed_excess_customers_out"]) for row in rows),
            sum(float(row["current_fraction"]) * float(row["customers_served"]) for row in rows),
            sum(float(row["candidate_fraction"]) * float(row["customers_served"]) for row in rows))


def by_hand(main, variant, years):
    """Every storm metric of one period, recomputed with plain loops over the draws."""
    keys = [index for index, (season_year, _, scored) in enumerate(TINY_STORMS)
            if scored and years[0] <= season_year <= years[1]]
    draws = np.random.default_rng(0).integers(0, len(keys), size=(2000, len(keys)))

    def summarize(main_values, variant_values, total=False):
        reduce = sum if total else (lambda values: sum(values) / len(values))
        differences = [reduce([variant_values[keys[i]] - main_values[keys[i]] for i in draw]) for draw in draws]
        return (reduce([main_values[i] for i in keys]), reduce([variant_values[i] for i in keys]),
                reduce([variant_values[i] - main_values[i] for i in keys]),
                list(np.percentile(differences, [2.5, 97.5])))

    def binding(run):
        return [float(run["demand"][i] > run["fleet"][i]) for i in range(len(TINY_STORMS))]

    return {"total_crews": summarize(main["fleet"], variant["fleet"], total=True),
            "perfect_foresight_mean_loss": summarize(main["oracle"], variant["oracle"]),
            **{name: summarize(main["losses"][name], variant["losses"][name]) for name in POLICIES},
            "binding_storms": summarize(binding(main), binding(variant), total=True)}


def tiny_values(rng, oracle_change=None, policy_change=None):
    """Main and variant inputs; the variant's perfect foresight and policy losses move by the given per-storm
    changes (random by default)."""
    count = len(TINY_STORMS)
    main = {"fleet": rng.uniform(5, 50, count), "demand": rng.uniform(1, 80, count),
            "oracle": rng.uniform(0, 100, count),
            "losses": {name: rng.uniform(50, 300, count) for name in POLICIES}}
    oracle_change = rng.normal(0, 10, count) if oracle_change is None else np.asarray(oracle_change, dtype=float)
    policy_change = {name: rng.normal(0, 10, count) for name in POLICIES} if policy_change is None else policy_change
    variant = {"fleet": main["fleet"] * rng.uniform(0.6, 1.4, count), "demand": main["demand"],
               "oracle": main["oracle"] + oracle_change,
               "losses": {name: main["losses"][name] + np.asarray(policy_change[name], dtype=float)
                          for name in POLICIES}}
    return main, variant


def compare_tiny(main, variant, forecasts=()):
    runs = [tiny_run(values["fleet"], values["demand"], values["oracle"], values["losses"], forecasts)
            for values in (main, variant)]
    return fleet_sizing.comparison(runs[0], {"equal_crews": runs[1]}, settings=("primary",))


def test_storm_metrics_match_a_recomputation_by_hand():
    rng = np.random.default_rng(7)
    main, variant = tiny_values(rng)
    _, metrics = compare_tiny(main, variant, tiny_forecasts(rng))
    for period, years in fleet_sizing.PERIODS.items():
        found, expected = metrics["equal_crews"]["primary"][period], by_hand(main, variant, years)
        assert found["storms"] == {"2018-2025": 4, "2018-2022": 2, "2023-2025": 2}[period]
        blocks = {name: found[name] for name in ("total_crews", "perfect_foresight_mean_loss", "binding_storms")}
        blocks.update(found["policies"])
        for name, (main_value, variant_value, difference, bounds) in expected.items():
            block = blocks[name]
            assert [block["main"], block["variant"], block["difference"]] == pytest.approx(
                [main_value, variant_value, difference], rel=1e-12, abs=1e-12), (period, name)
            assert block["difference_95ci"] == pytest.approx(bounds, rel=1e-12, abs=1e-12), (period, name)
        assert found["total_crews"]["ratio"] == pytest.approx(expected["total_crews"][1] / expected["total_crews"][0])


def test_crew_totals_refuse_equal_crews_with_other_total_crews():
    rng = np.random.default_rng(2)
    main, variant = tiny_values(rng)
    runs = [tiny_run(values["fleet"], values["demand"], values["oracle"], values["losses"])
            for values in (main, variant)]
    with pytest.raises(ValueError, match="k must make them equal"):
        fleet_sizing.crew_totals(runs[0], {"equal_crews": runs[1]})
    fleet_sizing.crew_totals(runs[0], {"as_is": runs[1]})  # as_is holds other total crews by design
    # The same crews split differently across storms pass.
    moved = tiny_run(main["fleet"][::-1], main["demand"], main["oracle"], main["losses"])
    report = fleet_sizing.crew_totals(runs[0], {"equal_crews": moved})
    assert report["equal_crews"]["primary"]["2018-2025"]["difference"] == pytest.approx(0, abs=1e-9)


def accuracy_by_hand(totals, name, storms):
    """One forecast's storm-total accuracy over the storms at positions ``storms`` (repeats allowed)."""
    realized, forecast = totals["realized"][storms], totals[name][storms]
    error = np.log(forecast + 1) - np.log(realized + 1)
    constant = np.ptp(realized) == 0 or np.ptp(forecast) == 0
    return {"mean_absolute_log_error": np.abs(error).mean(), "mean_log_ratio": error.mean(),
            "spearman": np.nan if constant else spearmanr(forecast, realized).statistic}


def test_forecast_accuracy_matches_a_recomputation_by_hand():
    rng = np.random.default_rng(11)
    forecasts = tiny_forecasts(rng)
    main, variant = tiny_values(rng)
    accuracy, _ = compare_tiny(main, variant, forecasts)
    for period, (first, last) in fleet_sizing.PERIODS.items():
        storms = [storm_id for season_year, storm_id, scored in TINY_STORMS if scored and first <= season_year <= last]
        sums = np.array([storm_sums(forecasts, storm_id) for storm_id in storms]).T / 1000
        totals = dict(zip(("realized", "base", "adopted"), sums))
        draws = np.random.default_rng(0).integers(0, len(storms), size=(2000, len(storms)))

        point = {name: accuracy_by_hand(totals, name, np.arange(len(storms))) for name in ("base", "adopted")}
        sampled = {name: [accuracy_by_hand(totals, name, draw) for draw in draws] for name in ("base", "adopted")}
        found = accuracy[period]
        assert found["storms"] == len(storms)
        for key in fleet_sizing.ACCURACY:
            for name in ("base", "adopted"):
                values = np.array([sample[key] for sample in sampled[name]])
                assert found[key][name]["value"] == pytest.approx(point[name][key], rel=1e-12, nan_ok=True)
                assert found[key][name]["95ci"] == pytest.approx(
                    list(np.percentile(values[np.isfinite(values)], [2.5, 97.5])), rel=1e-12, abs=1e-12)
            change = np.array([adopted[key] - base[key] for adopted, base in zip(sampled["adopted"], sampled["base"])])
            assert found[key]["adopted_minus_base"]["value"] == pytest.approx(
                point["adopted"][key] - point["base"][key], rel=1e-12, abs=1e-12)
            assert found[key]["adopted_minus_base"]["95ci"] == pytest.approx(
                list(np.percentile(change[np.isfinite(change)], [2.5, 97.5])), rel=1e-12, abs=1e-12)


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(3)
    x, y = rng.integers(0, 5, size=(50, 9)).astype(float), rng.integers(0, 5, size=(50, 9)).astype(float)
    expected = [spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else np.nan for a, b in zip(x, y)]
    assert fleet_sizing.spearman(x, y) == pytest.approx(expected, nan_ok=True, rel=1e-12)
    assert np.isnan(fleet_sizing.spearman(np.ones(4), np.arange(4.0)))


@pytest.mark.parametrize("oracle_change, policy_change, outcome", [
    ([-5.0, 0.0, -3.0, -8.0, -1.0], -2.0, fleet_sizing.BETTER),
    ([4.0, 0.0, 6.0, 2.0, 9.0], -2.0, fleet_sizing.WORSE),
    ([-30.0, 0.0, 25.0, -20.0, 30.0], -2.0, fleet_sizing.NO_DIFFERENCE),
    ([-5.0, 0.0, -3.0, -8.0, -1.0], {"rf": 1.0}, fleet_sizing.NO_DIFFERENCE),
])
def test_the_decision_rule_has_three_outcomes(oracle_change, policy_change, outcome):
    rng = np.random.default_rng(5)
    if isinstance(policy_change, dict):  # every policy lower but one
        policy_change = {name: np.full(len(TINY_STORMS), policy_change.get(name, -2.0)) for name in POLICIES}
    else:
        policy_change = {name: np.full(len(TINY_STORMS), policy_change) for name in POLICIES}
    main, variant = tiny_values(rng, oracle_change, policy_change)
    _, metrics = compare_tiny(main, variant)
    decision = fleet_sizing.decide(metrics)
    low, high = decision["perfect_foresight_mean_loss"]["difference_95ci"]
    assert decision["outcome"] == outcome and decision["call"] == fleet_sizing.CALLS[outcome]
    assert decision["perfect_foresight_lower"] == (np.mean(np.asarray(oracle_change)[[0, 2, 3, 4]]) < 0)
    assert decision["interval_entirely_below_zero"] == (high < 0)
    assert decision["interval_entirely_above_zero"] == (low > 0)
    assert decision["all_four_policies_lower"] == all(
        np.mean(np.asarray(policy_change[name])[[0, 2, 3, 4]]) < 0 for name in fleet_sizing.DECISION_POLICIES)
    assert set(decision["policies"]) == set(fleet_sizing.DECISION_POLICIES)
    assert (decision["variant"], decision["setting"], decision["period"], decision["storms"]) == (
        "equal_crews", "primary", "2018-2025", 4)


def test_the_plans_constants():
    assert (fleet_sizing.DRAWS, fleet_sizing.SEED) == (2000, 0)
    assert fleet_sizing.PERIODS == {"2018-2025": (2018, 2025), "2018-2022": (2018, 2022), "2023-2025": (2023, 2025)}
    assert fleet_sizing.SETTINGS == tuple(setting.name for setting in all_settings() if setting.fixed_fleet is None)
    assert rolling_evaluation.FLEET_SIZING_PLAN_FILE.is_file()
    assert regression.FLEET_SIZING_RESULTS == regression.RESULTS / "fleet_sizing"
