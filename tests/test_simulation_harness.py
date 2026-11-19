"""Tests of the simulation study's run harness, references and scoring (storm_join/simulation_plan.md, "Tests", items
3, 5, 6 and 12)."""

import csv
import gzip
import json
import os
import shutil

import numpy as np
import pytest

from storm_join import (
    allocation_backtest, neighbor_prediction, regression, rolling_evaluation, rolling_paired,
    simulation_mechanism as sm, simulation_references as sr, simulation_run as run,
)
from storm_join.risk_allocation import cvar
from storm_join.simulation_dispatch import fast_expected_loss_dispatch

from conftest import FIELDS, synthetic_rows, write_candidate_features

FLEETS = ("primary", "fleet_100pct")
SEASONS = (2024, 2025)
SMALL = run.Draws(planning=600, validation=600, scoring=300, s_ref_small=200, s_ref_large=100, s_ref_limit=6,
                  pseudo=50, inference=200)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    """The conftest synthetic table and candidate features, read as the real table is."""
    folder = tmp_path_factory.mktemp("synthetic")
    table = folder / "county_storm.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(synthetic_rows())
    with table.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return run.load_source(table, write_candidate_features(folder / "candidate_features.csv", rows))


@pytest.fixture(scope="module")
def cell():
    mechanism = sm.Mechanism(beta0=2.0, lam=1.0, tau=1.5, rho=0.6, gamma0=-1.5, slopes=(0.13, 1.9, 0.005, 1.1, -0.43))
    return run.Cell("B0", "rolling", mechanism, FLEETS, 2)


def bytes_of(path):
    return path.read_bytes()


# --- 3. Pipeline compatibility --------------------------------------------------------------------------------

def test_patched_run_captures_every_policy_and_restores_the_modules(source, cell, tmp_path):
    originals = {
        "dispatch": rolling_evaluation.expected_loss_dispatch, "storm_losses": rolling_evaluation.storm_losses,
        "frontier": rolling_evaluation.frontier, "integer_versions": rolling_evaluation.integer_versions,
        "grids": {name: list(grid) for name, grid in rolling_evaluation.GRIDS.items()},
    }
    simulated = run.simulate(cell, source, 3, 0)
    table, features = run.write_inputs(tmp_path, source, simulated, cell, run.seeds_record(cell, 3, 0))
    read = regression.read_table(table, features)
    assert all(regression.exclusion_reason(row) is None for row in read)
    assert len({row["storm_id"] for row in read}) == len(simulated.layout) == 33
    with run.apply_patches(), run.capture() as captured:
        assert rolling_evaluation.expected_loss_dispatch is fast_expected_loss_dispatch
        assert rolling_evaluation.GRIDS["rf"] == run.REDUCED_GRIDS["rf"] and rolling_evaluation.BOOTSTRAP_DRAWS == 200
        summary = rolling_evaluation.run(table, tmp_path / "rolling", seasons=SEASONS, setting_names=list(FLEETS),
                                         features_path=features)
    assert summary["test_seasons"] == list(SEASONS)
    assert [(int(item.block.rows[0]["season"]), item.setting.name) for item in captured] == \
        [(season, name) for season in SEASONS for name in FLEETS]
    for item in captured:
        assert set(rolling_evaluation.POLICIES) <= set(item.plans)
        assert all(len(plan) == len(item.block.rows) for plan in item.plans.values())
        assert len(item.budgets) == len(item.block.sizes) == len(item.results)
    # The patches and the capture are undone, so other tests see the unpatched modules.
    assert rolling_evaluation.expected_loss_dispatch is allocation_backtest.expected_loss_dispatch
    assert rolling_evaluation.expected_loss_dispatch is originals["dispatch"]
    assert rolling_evaluation.storm_losses is originals["storm_losses"]
    assert rolling_evaluation.frontier is originals["frontier"]
    assert rolling_evaluation.integer_versions is originals["integer_versions"]
    assert rolling_evaluation.SCENARIO_BANDWIDTHS == (None, 2.0, 1.0, 0.5)
    assert rolling_evaluation.ROBUST_GAMMAS == (1, 2, 4, 8)
    assert rolling_evaluation.BOOTSTRAP_DRAWS == rolling_paired.BOOTSTRAP_DRAWS == 2000
    assert rolling_evaluation.GRIDS == originals["grids"] == neighbor_prediction.GRIDS


# --- 5. References --------------------------------------------------------------------------------------------

def surge_draws(size, surge=True):
    """County A always needs 10 crews; county B needs 30 in 15% of draws (evenly spaced) and 0 otherwise."""
    demand = np.zeros((size, 2))
    demand[:, 0] = 10.0
    if surge:
        demand[np.arange(size) % 20 < 3, 1] = 30.0
    return demand


def test_references_el_star_cv_star_and_the_validation_fallback():
    setting = rolling_evaluation.PRIMARY
    rng = np.random.default_rng(4)
    storm = rng.lognormal(0, 0.8, (2000, 1))
    planning = rng.gamma(2.0, [1.0, 3.0, 0.5, 6.0], (2000, 4)) * storm * (rng.uniform(size=(2000, 4)) > 0.2)
    validation = rng.gamma(2.0, [1.0, 3.0, 0.5, 6.0], (3000, 4)) * rng.lognormal(0, 0.8, (3000, 1))
    fleet = 0.6 * planning.sum(axis=1).mean()
    references = sr.reference_plans(planning, validation, fleet, setting, 300)
    mass = np.full(len(planning), 1 / len(planning))
    expected = allocation_backtest.expected_loss_dispatch([(planning[:, c], mass) for c in range(4)], budget=fleet,
                                                          shortage=setting.shortage, idle=setting.idle)
    assert np.max(np.abs(references["EL*"] - expected)) < 1e-12
    sample = planning[:300]
    weights = np.full(300, 1 / 300)
    cv_tail = cvar(sr.losses(references["CV*"], sample, setting), weights, 0.9)
    el_tail = cvar(sr.losses(references["EL*"], sample, setting), weights, 0.9)
    assert cv_tail <= el_tail + 1e-6 * max(1.0, el_tail)
    assert references["s_ref"] == 300

    # A surge county makes CV* stock 10 crews there, against EL*'s none. On validation draws with the same law CV*
    # keeps its plan; on validation draws without surges EL* has the lower CVaR90 and replaces it.
    kept = sr.reference_plans(surge_draws(1000), surge_draws(2000), 20.0, setting, 200)
    assert np.allclose(kept["EL*"], [10, 0]) and np.allclose(kept["CV*"], [10, 10], atol=1e-6)
    assert not kept["cv_replaced_by_el"] and not kept["cv_tied"]
    replaced = sr.reference_plans(surge_draws(1000), surge_draws(2000, surge=False), 20.0, setting, 200)
    assert replaced["cv_replaced_by_el"] and np.array_equal(replaced["CV*"], replaced["EL*"])


def test_star_indices_from_aggregated_storm_scores():
    """P*_mean(EL*) = 1, P*_tail(CV*) = 1 and P_PF(oracle) = 1 on constructed storms, through the aggregation path."""
    setting = rolling_evaluation.PRIMARY
    rng = np.random.default_rng(5)
    storms, policies = [], ["unconditional", "EL*", "CV*", run.ORACLE]
    for index, counties in enumerate((3, 5, 2)):
        scale = rng.uniform(1, 8, counties)

        def draw(size, scale=scale, counties=counties):
            return rng.gamma(1.5, scale, (size, counties)) * rng.lognormal(0, 1, (size, 1))

        fleet = 0.5 * float(draw(4000).sum(axis=1).mean())
        references = sr.reference_plans(draw(2000), draw(2000), fleet, setting, 400)
        plans = {"unconditional": np.full(counties, fleet / counties), "EL*": references["EL*"],
                 "CV*": references["CV*"]}
        realized = draw(1)[0]
        scores = sr.score(plans, draw(5000), fleet, setting, realized)
        level = scores["__storm__"]
        scores[run.ORACLE] = {"mean": level["oracle_mean"], "cvar_80": level["oracle_cvar_80"],
                              "cvar_90": level["oracle_cvar_90"], "cvar_95": level["oracle_cvar_95"],
                              "realized_loss": level["realized_oracle_loss"]}
        for name in policies:
            row = {"setting": "primary", "storm_id": f"S{index}", "main": 1, "fleet": fleet,
                   **{key: level[key] for key in ("realized_demand", "expected_demand", "p_demand_above_fleet",
                                                  "expected_demand_over_fleet")},
                   "policy": name, **{key: scores[name].get(key) for key in run.METRICS}}
            storms.append({key: run.cell_text(value) for key, value in row.items()})
    record = {"layout": "rolling", "cell": "X", "replication": 0, "config_hash": "h", "pilot": False,
              "fleets": ["primary"], "analysis_set_names": ["main"], "policies": policies, "storm_tails": {},
              "realized_storm_tails": {}}
    rows = run.replication_rows(record, storms)
    assert [row["storms"] for row in rows] == [3, 3, 3, 3]
    sums = {row["policy"]: {"mean": row["sum_mean"], "cvar_90": row["sum_cvar_90"]} for row in rows}
    indices = sr.star_indices(sums)
    assert indices["policies"]["EL*"]["p_star_mean"] == 1.0
    assert indices["policies"]["CV*"]["p_star_tail"] == 1.0
    assert indices["policies"][run.ORACLE]["p_pf"] == 1.0
    assert indices["policies"]["unconditional"]["p_star_mean"] == 0.0
    assert indices["ceiling"] == pytest.approx(1 - indices["policies"]["EL*"]["p_star_tail"])
    total_mean = sum(float(row["mean"]) for row in storms if row["policy"] == "CV*")
    assert sums["CV*"]["mean"] == pytest.approx(total_mean, rel=1e-15)


# --- 6. Scoring -----------------------------------------------------------------------------------------------

def brute_cvar(values, alpha):
    """min over t of t + E[(L - t)^+] / (1 - alpha), the minimum taken over every loss value (Rockafellar-Uryasev)."""
    values = np.asarray(values, dtype=float)
    return min(t + np.mean(np.maximum(values - t, 0)) / (1 - alpha) for t in values)


def test_scores_match_brute_force_on_three_counties():
    setting = rolling_evaluation.PRIMARY
    demand = np.array([[0, 1, 4], [2, 0, 0], [5, 3, 1], [1, 1, 1], [0, 0, 0], [7, 2, 3], [3, 4, 0.5], [2, 2, 2],
                       [6, 0, 1], [1, 5, 2]], dtype=float)
    plan, el, cv, fleet = np.array([2.0, 1.5, 0.5]), np.array([1.0, 1.0, 1.0]), np.array([2.5, 1.5, 1.0]), 5.0
    scores = sr.score({"plan": plan, "EL*": el, "CV*": cv}, demand, fleet, setting, realized=demand[2],
                      keep_losses=True)

    def loss(crews, d):
        return sum(4 * max(d[c] - crews[c], 0) + max(crews[c] - d[c], 0) for c in range(3))

    for name, crews in (("plan", plan), ("EL*", el), ("CV*", cv)):
        losses = [loss(crews, d) for d in demand]
        got = scores[name]
        assert got["mean"] == pytest.approx(np.mean(losses), abs=1e-12)
        for level in (0.8, 0.9, 0.95):
            assert got[f"cvar_{round(100 * level)}"] == pytest.approx(brute_cvar(losses, level), abs=1e-12)
        assert got["shortage"] == pytest.approx(np.mean([sum(max(d[c] - crews[c], 0) for c in range(3))
                                                         for d in demand]), abs=1e-12)
        assert got["idle"] == pytest.approx(np.mean([sum(max(crews[c] - d[c], 0) for c in range(3)) for d in demand]),
                                            abs=1e-12)
        assert got["share_short"] == pytest.approx(np.mean([[d[c] > crews[c] for c in range(3)] for d in demand]))
        assert got["any_short"] == pytest.approx(np.mean([any(d[c] > crews[c] for c in range(3)) for d in demand]))
        assert got["held_back"] == pytest.approx(fleet - sum(crews), abs=1e-12)
        assert got["realized_loss"] == pytest.approx(loss(crews, demand[2]), abs=1e-12)
        assert np.allclose(scores["__losses__"][name], losses, rtol=0, atol=1e-12)
        regret = [loss(crews, d) - loss(cv, d) for d in demand]
        assert got["regret_cvar_90"] == pytest.approx(brute_cvar(regret, 0.9), abs=1e-12)
        e_cv, e_el = np.mean([loss(cv, d) for d in demand]), np.mean([loss(el, d) for d in demand])
        assert got["relative_regret_10"] == pytest.approx(brute_cvar(regret, 0.9) / e_cv, abs=1e-12)
        assert got["relative_regret_100"] == pytest.approx((np.mean(losses) - e_el) / e_el, abs=1e-12)
    oracle = [4 * max(d.sum() - fleet, 0) for d in demand]
    level = scores["__storm__"]
    assert level["oracle_mean"] == pytest.approx(np.mean(oracle), abs=1e-12)
    assert level["oracle_cvar_90"] == pytest.approx(brute_cvar(oracle, 0.9), abs=1e-12)
    assert level["p_demand_above_fleet"] == pytest.approx(np.mean(demand.sum(axis=1) > fleet))
    assert level["realized_oracle_loss"] == pytest.approx(4 * max(demand[2].sum() - fleet, 0))


def test_storm_tail_equals_cvar_on_pooled_losses_and_the_streamed_tail_matches():
    rng = np.random.default_rng(6)
    storms, draws = 40, 25
    losses_by_storm = []
    for storm in range(storms):
        values = rng.gamma(1.0, rng.uniform(1, 50), draws)
        if storm % 5 == 0:
            values = np.round(values / 10) * 10  # ties, including at zero
        if storm == 7:
            values = values + 400  # one storm dominates the tail
        losses_by_storm.append(values)
    pooled = np.concatenate(losses_by_storm)
    weights = np.full(len(pooled), 1 / (storms * draws))
    streamed = run.PooledTail(storms, draws)
    for storm, values in enumerate(losses_by_storm):
        streamed.add(storm, values)
    assert streamed.floor is not None  # the stream pruned losses that cannot reach the tail
    tails = streamed.tails()
    for level in (0.8, 0.9):
        value, effective = sr.storm_tail(losses_by_storm, level)
        assert value == pytest.approx(cvar(pooled, weights, level), rel=1e-12)
        assert tails[level][0] == pytest.approx(value, rel=1e-12)
        assert tails[level][1] == pytest.approx(effective, rel=1e-12)
        assert 1 <= effective <= storms
    tied = [np.zeros(draws) for _ in range(4)]  # every loss tied: the tail's mass splits as storm_tail splits it
    stream = run.PooledTail(4, draws)
    for storm, values in enumerate(tied):
        stream.add(storm, values)
    assert stream.tails()[0.9] == pytest.approx(sr.storm_tail(tied, 0.9))


# --- 12. Determinism ------------------------------------------------------------------------------------------

def test_one_replication_twice_gives_identical_outputs(source, cell, tmp_path):
    records = [run.run_replication(cell, 1, 7, tmp_path / name, "hash", source, seasons=SEASONS, draws=SMALL)
               for name in ("a", "b")]
    folders = [run.replication_folder(tmp_path / name, cell, 1) for name in ("a", "b")]
    for name in ("storms.csv.gz", "replication.json", "training.csv.gz"):
        assert bytes_of(folders[0] / name) == bytes_of(folders[1] / name), name
    assert (folders[0] / "runtime.json").exists() and (folders[0] / "truth.json").exists()
    assert not (folders[0] / "rolling").exists() and not (folders[0] / "inputs").exists()  # kept for replication 0
    record = records[0]
    assert record["analysis_set_names"] == list(run.ANALYSIS_SETS) and len(record["inference"]) == 14
    with gzip.open(folders[0] / "storms.csv.gz", "rt") as stream:
        storms = list(csv.DictReader(stream))
    assert len(storms) == len(FLEETS) * len(record["scored_storms"]) * len(record["policies"])
    assert record["checks"]["realized_loss_max_relative_difference_from_pipeline"] < 1e-9
    assert "seconds" not in json.dumps(record) and "seconds" in (folders[0] / "runtime.json").read_text()

    # The aggregates are deterministic, and committed rows survive a rebuild without the replication folders.
    run.aggregate(tmp_path / "a")
    first = {name: bytes_of(tmp_path / "a" / name) for name in run.AGGREGATE_FILES}
    run.aggregate(tmp_path / "a")
    assert first == {name: bytes_of(tmp_path / "a" / name) for name in run.AGGREGATE_FILES}
    committed = tmp_path / "committed"
    committed.mkdir()
    for name in run.AGGREGATE_FILES:
        shutil.copy(tmp_path / "a" / name, committed / name)
    run.aggregate(committed)
    assert first == {name: bytes_of(committed / name) for name in run.AGGREGATE_FILES}
    replications = run.read_gzip_csv(committed / "replications.csv.gz")
    assert len(replications) == len(FLEETS) * sum(len(record["analysis_sets"][name]) > 0
                                                  for name in record["analysis_set_names"]) * len(record["policies"])
    assert run.replication_status(committed, cell, 1, "hash", run.committed_hashes(committed)) == "done"
    assert run.replication_status(committed, cell, 1, "other", run.committed_hashes(committed)) == "mismatch"
    assert run.replication_status(committed, cell, 0, "hash", run.committed_hashes(committed)) == "pending"


def finish_at_once(job):
    """A stand-in for run_job in the spawned workers."""
    return {**job, "status": "done"}


def test_dispatch_runs_every_job_once_and_stops_by_the_time_rule():
    jobs = [{"layout": "rolling", "cell": "X", "replication": replication} for replication in range(3)]
    finished, remaining = run.dispatch(jobs, 2, 0.0, worker=finish_at_once)
    assert sorted(result["replication"] for result in finished) == [0, 1, 2] and remaining == []
    finished, remaining = run.dispatch(jobs, 2, run.CHUNK_MINUTES * 60 + 1.0, worker=finish_at_once)
    assert finished == [] and remaining == jobs  # the slowest replication would overrun the chunk


def die_on_one(job):
    """A stand-in worker whose process dies without reporting for replication 1 (as a segfault or a kill would)."""
    if job["replication"] == 1:
        os._exit(1)
    return {**job, "status": "done"}


def test_dispatch_records_a_dead_worker_as_a_failure_and_finishes():
    jobs = [{"layout": "rolling", "cell": "X", "replication": replication} for replication in range(3)]
    finished, remaining = run.dispatch(jobs, 2, 0.0, worker=die_on_one)
    status = {result["replication"]: result["status"] for result in finished}
    assert status == {0: "done", 1: "failed", 2: "done"} and remaining == []
    assert "exited with code 1" in next(r["error"] for r in finished if r["replication"] == 1)


def test_output_guard_and_the_slowest_estimate(tmp_path):
    _, primary, _ = run.checkout_roots()
    run.guard_output((primary / "storm_join" / "results" / "simulation").resolve(), pilot=False)
    run.guard_output(tmp_path.resolve(), pilot=True)  # outside every checkout
    for output, pilot in ((primary / "storm_join" / "results" / "simulation", True), (primary / "notebooks", False),
                          (primary / "storm_join" / "sim", True)):
        with pytest.raises(SystemExit):
            run.guard_output(output.resolve(), pilot)
    with pytest.raises(SystemExit):  # a real chunk needs the pilot's slowest replication time
        run.main(["--layout", "fixed", "--cells", "B0", "--replications", "1"])


def test_main_plans_a_chunk_and_refuses_existing_outputs(tmp_path, monkeypatch):
    """One chunk of the real cells, up to the pool: the block, its hash, the jobs and the timing passed on."""
    calls = []

    def recorded(jobs, workers, slowest, started=None, **_):
        calls.append({"jobs": jobs, "workers": workers, "slowest": slowest, "started": started})
        return [], list(jobs)

    monkeypatch.setattr(run, "dispatch", recorded)
    monkeypatch.setattr(run, "aggregate", lambda output: calls.append({"aggregated": output}))
    arguments = ["--layout", "fixed", "--cells", "B0", "--replications", "2", "--workers", "2", "--pilot",
                 "--output-dir", str(tmp_path), "--allow-uncommitted", "--slowest", "30"]
    run.main(arguments)
    call = calls[0]
    assert [job["replication"] for job in call["jobs"]] == [0, 1] and call["workers"] == 2 and call["slowest"] == 30
    assert isinstance(call["started"], float)
    block = json.loads((tmp_path / run.CONFIG).read_text())["pilot_fixed"]
    assert block["seed_root"] == sm.PILOT_SEED and block["cells"]["B0"]["replications"] == 2
    assert {job["config_hash"] for job in call["jobs"]} == {run.configuration_hash(block, run.CALIBRATION)}
    folder = tmp_path / "runs" / "fixed" / "B0" / "1"
    folder.mkdir(parents=True)
    (folder / "replication.json").write_text(json.dumps({"config_hash": call["jobs"][0]["config_hash"]}))
    with pytest.raises(SystemExit):
        run.main(arguments)  # outputs exist: only --resume continues
    run.main([*arguments, "--resume"])
    assert [job["replication"] for job in calls[-2]["jobs"]] == [0] and calls[-1] == {"aggregated": tmp_path.resolve()}


def test_configuration_blocks_and_hashes(cell, tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}\n")
    rolling = run.harness_block("rolling", [cell], {cell.name: 2}, sm.PILOT_SEED, True, calibration)
    stored = run.settle_block(tmp_path, rolling, allow_uncommitted=True)
    digest = run.configuration_hash(stored, calibration)
    assert run.settle_block(tmp_path, rolling, allow_uncommitted=True) == stored
    fixed = run.harness_block("fixed", [run.Cell("B0", "fixed", cell.mechanism, run.FIXED_FLEETS, 2)],
                              {"B0": 2}, sm.PILOT_SEED, True, calibration)
    run.settle_block(tmp_path, fixed, allow_uncommitted=True)
    config = json.loads((tmp_path / run.CONFIG).read_text())
    assert set(config) == {"pilot_rolling", "pilot_fixed"}
    assert run.configuration_hash(config["pilot_rolling"], calibration) == digest  # another block leaves it alone
    with pytest.raises(SystemExit):
        run.settle_block(tmp_path, {**rolling, "seed_root": sm.ROOT_SEED}, allow_uncommitted=True)
    calibration.write_text('{"changed": true}\n')
    assert run.configuration_hash(stored, calibration) != digest
