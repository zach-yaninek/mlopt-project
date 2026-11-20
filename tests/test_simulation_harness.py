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
    simulation_mechanism as sm, simulation_pilot as sp, simulation_references as sr, simulation_run as run,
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
    assert set(record["policies"]) == set(FLEETS)  # the policies are stored per setting
    assert len(storms) == len(record["scored_storms"]) * sum(len(record["policies"][name]) for name in FLEETS)
    assert record["checks"]["realized_loss_max_relative_difference_from_pipeline"] < 1e-9
    # Test 12: replication.json and the training log keep no wall-clock values; runtime.json holds them, with G0's
    # per-storm planning and per-fit timing records unsummed beside its total.
    assert "seconds" not in json.dumps(record) and "seconds" in (folders[0] / "runtime.json").read_text()
    with gzip.open(folders[0] / "training.csv.gz", "rt") as stream:
        assert not any("seconds" in name for name in next(csv.reader(stream)))
    runtime = json.loads((folders[0] / "runtime.json").read_text())
    assert record["arms"]["run"] == ["g0"] and record["arms"]["failed"] == {}
    plans = [entry for entry in runtime["arm_timing"] if entry["kind"] == "plan"]
    assert len(plans) == len(FLEETS) * len(record["scored_storms"]) and {entry["scenarios"] for entry in plans} == {500}
    assert len([entry for entry in runtime["arm_timing"] if entry["kind"] == "fit"]) == len(SEASONS)
    assert runtime["arms_seconds"]["g0"] == pytest.approx(
        sum(entry["seconds"] for entry in runtime["arm_timing"] if entry["kind"] == "call"))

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
    assert len(replications) == sum(len(record["analysis_sets"][name]) > 0 for name in record["analysis_set_names"]) \
        * sum(len(record["policies"][name]) for name in FLEETS)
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
                 "--output-dir", str(tmp_path), "--allow-uncommitted", "--slowest", "30",
                 "--betas", "g1=1,g2s=1,g2r=10"]
    run.main(arguments)
    call = calls[0]
    assert [job["replication"] for job in call["jobs"]] == [0, 1] and call["workers"] == 2 and call["slowest"] == 30
    assert isinstance(call["started"], float)
    block = json.loads((tmp_path / run.CONFIG).read_text())["pilot_fixed"]
    assert block["seed_root"] == sm.PILOT_SEED and block["cells"]["B0"]["replications"] == 2
    assert {job["config_hash"] for job in call["jobs"]} == {run.configuration_hash(block, run.CALIBRATION)}
    # The block's arms, betas and fleets reach every job: G2-s at 50% and 100% only without --g2s-25.
    every, upper = list(run.FIXED_FLEETS), ["fleet_50pct", "fleet_100pct"]
    assert block["arms"] == list(run.ARMS["fixed"]) and block["g2s_25pct"] is False and block["s_gen"] == run.S_GEN
    assert block["betas"] == {"g1": 1.0, "g2s": 1.0, "g2r": 10.0, "g2p": 1.0} and block["pilot_record"] is None
    assert call["jobs"][0]["arms"] == {"g0": every, "g0_80": every, "g2s": upper, "g2r": every, "g1": every,
                                       "g0q": upper, "g2p": upper, "quantile_fleet": every}
    assert call["jobs"][0]["betas"] == block["betas"] and call["jobs"][0]["s_gen"] == run.S_GEN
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


# --- Partial-fleet arms, arm failures and the fixed-layout block ----------------------------------------------

def proportional_plan(block, fleets):
    """Each storm's fleet split in proportion to customers served: a valid plan aligned with the block's rows."""
    plan = np.zeros(len(block.rows))
    for rows, budget in zip(run.storm_slices(block.sizes), fleets):
        plan[rows] = budget * block.customers[rows] / block.customers[rows].sum()
    return plan


def stand_in_arms(monkeypatch, calls):
    """Four stand-in arms: one planned at a single fleet, one that lacks a plan in one season block, one that skips
    the 25% fleet and one that errs once."""
    def one_fleet(block, setting, fleets, selections, inputs):
        season = int(block.rows[0]["season"])
        calls.append(("one_fleet", season, setting.name))
        return {"plans": {"fake_one": proportional_plan(block, fleets)},
                "training": [{"fit": "one", "season": season, "step": 0, "nll": 1.0}],
                "fits": [{"fit": "one", "season": season, "updates": 3, "seconds": 0.5}]}

    def partial(block, setting, fleets, selections, inputs):
        season = int(block.rows[0]["season"])
        plans = {"fake_a": proportional_plan(block, fleets), "fake_b": 0.5 * proportional_plan(block, fleets)}
        if season == SEASONS[1] and setting.name == "fleet_100pct":
            del plans["fake_b"]
        return {"plans": plans, "training": [{"fit": "partial", "season": season, "step": 0}]}

    def skips(block, setting, fleets, selections, inputs):
        if setting.name == "primary":
            return {"plans": {}, "training": [], "skipped": "not at the 25% fleet"}
        return {"plans": {"fake_skip": proportional_plan(block, fleets)}, "training": []}

    def broken(block, setting, fleets, selections, inputs):
        if int(block.rows[0]["season"]) == SEASONS[0] and setting.name == "primary":
            raise RuntimeError("deliberate failure")
        return {"plans": {"fake_broken": proportional_plan(block, fleets)}}

    for name, function, plans in (("one_fleet", one_fleet, ("fake_one",)), ("partial", partial, ("fake_a", "fake_b")),
                                  ("skips", skips, ("fake_skip",)), ("broken", broken, ("fake_broken",))):
        monkeypatch.setitem(run.ARM_FUNCTIONS, name, function)
        monkeypatch.setitem(run.PLAN_NAMES, name, plans)


def test_arms_are_scored_only_where_planned_and_a_failed_arm_is_dropped(source, cell, tmp_path, monkeypatch):
    calls = []
    stand_in_arms(monkeypatch, calls)
    arms = {"one_fleet": ["fleet_100pct"], "partial": list(FLEETS), "skips": list(FLEETS), "broken": list(FLEETS)}
    record = run.run_replication(cell, 0, 7, tmp_path, "hash", source, seasons=SEASONS, draws=SMALL, arms=arms)
    assert sorted(calls) == [("one_fleet", season, "fleet_100pct") for season in SEASONS]  # only where planned
    summary = record["arms"]
    assert summary["planned"] == {"primary": ["partial", "skips", "broken"],
                                  "fleet_100pct": ["one_fleet", "partial", "skips", "broken"]}
    assert summary["run"] == ["one_fleet", "skips"]
    assert summary["scored"] == {"primary": [], "fleet_100pct": ["one_fleet", "skips"]}
    # A missing plan in one season block, or an error, drops the arm from the whole replication; a skip does not.
    assert summary["failed"] == {
        "partial": [{"season": SEASONS[1], "setting": "fleet_100pct", "missing_plan": "fake_b"}],
        "broken": [{"season": SEASONS[0], "setting": "primary", "error": "RuntimeError: deliberate failure"}]}
    assert summary["skipped"] == {"skips": [{"season": season, "setting": "primary", "reason": "not at the 25% fleet"}
                                            for season in SEASONS]}
    assert summary["fits"] == [{"arm": "one_fleet", "setting": "fleet_100pct", "fit": "one", "season": season,
                                "updates": 3} for season in SEASONS]
    base = [*rolling_evaluation.POLICIES]
    assert record["policies"] == {"primary": [*base, "EL*", "CV*", "oracle"],
                                  "fleet_100pct": [*base, "fake_one", "fake_skip", "EL*", "CV*", "oracle"]}

    folder = run.replication_folder(tmp_path, cell, 0)
    storms = run.read_gzip_csv(folder / "storms.csv.gz")
    for setting in FLEETS:
        assert sum(row["setting"] == setting for row in storms) == \
            len(record["scored_storms"]) * len(record["policies"][setting])
    assert {row["setting"] for row in storms if row["policy"] in ("fake_one", "fake_skip")} == {"fleet_100pct"}
    assert not {"fake_a", "fake_b", "fake_broken"} & {row["policy"] for row in storms}
    training = run.read_gzip_csv(folder / "training.csv.gz")
    assert {(row["arm"], row["setting"]) for row in training} == {("one_fleet", "fleet_100pct")}
    runtime = json.loads((folder / "runtime.json").read_text())
    calls_made = [entry for entry in runtime["arm_timing"] if entry["kind"] == "call"]
    assert len(calls_made) == len(SEASONS) * 7 and set(runtime["arms_seconds"]) == set(arms)
    outcomes = [entry["outcome"] for entry in calls_made if entry["arm"] == "broken"]
    assert outcomes == ["error", "plans", "plans", "plans"]
    assert len([entry for entry in runtime["arm_timing"] if entry["kind"] == "finetune"]) == len(SEASONS)
    assert [failure["arm"] for failure in runtime["arm_failures"]] == ["broken"]
    assert "seconds" not in (folder / "replication.json").read_text()

    # Every aggregate uses the per-setting policies: no row, and so no zero sums, where a policy was not scored.
    run.aggregate(tmp_path)
    rows = run.read_gzip_csv(tmp_path / "replications.csv.gz")
    sets = sum(len(record["analysis_sets"][name]) > 0 for name in record["analysis_set_names"])
    assert len(rows) == sets * sum(len(record["policies"][name]) for name in FLEETS)
    stand_ins = [row for row in rows if row["policy"] in ("fake_one", "fake_skip")]
    assert {row["setting"] for row in stand_ins} == {"fleet_100pct"} and len(stand_ins) == 2 * sets
    assert all(int(row["storms"]) == len(record["analysis_sets"][row["analysis_set"]]) and float(row["sum_mean"]) > 0
               for row in stand_ins)
    broken = dict(record, policies={**record["policies"], "primary": [*record["policies"]["primary"], "fake_one"]})
    with pytest.raises(ValueError):  # a policy listed where it has no storm rows is an error, never zero sums
        run.replication_rows(broken, storms)


def test_arm_fleets_betas_and_the_fixed_layout_block(cell, tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}\n")
    fixed = {name: run.Cell(name, "fixed", cell.mechanism, run.FIXED_FLEETS, 2) for name in ("B0", "TC", "F+", "I0")}
    chosen, every, upper = list(fixed.values()), list(run.FIXED_FLEETS), ["fleet_50pct", "fleet_100pct"]
    plan = run.arm_fleets(chosen, run.ARMS["fixed"])
    for arm in ("g0", "g0_80", "g2r", "g1", "quantile_fleet"):
        assert plan[arm] == {name: every for name in fixed}
    assert plan["g2s"] == {name: upper for name in fixed}
    assert run.arm_fleets(chosen, ["g2s"], g2s_25=True)["g2s"] == {name: every for name in fixed}
    for arm in run.PERFECT_PROXY:  # only in B0, TC and F+
        assert plan[arm] == {name: upper for name in ("B0", "TC", "F+")}
    assert run.arm_fleets([cell], ["g0"]) == {"g0": {"B0": list(FLEETS)}}  # G0 also in the rolling layout
    with pytest.raises(ValueError):
        run.cell_arm_fleets("g2s", cell)
    with pytest.raises(ValueError):
        run.cell_plan(cell, {"g2s": ["primary"]})  # a fixed-layout arm in a rolling cell

    betas = run.parse_betas("g1=1,g2s=0.1,g2r=10", run.ARMS["fixed"])
    assert betas == {"g1": 1.0, "g2s": 0.1, "g2r": 10.0, "g2p": 0.1}  # G2-p takes G2-s's beta
    assert run.parse_betas("g1=2", ["g0", "g1"], pilot=True)["g1"] == 2.0  # a pilot may leave the grid
    for text, arms in (("g2s=1", ["g0", "g1"]), ("g2p=10,g2s=1", ["g0", "g2s"]), ("g1=2", ["g0", "g1"]),
                       ("g3=1", ["g0"]), ("g1=-1", ["g0", "g1"]), ("g1", ["g0", "g1"]), ("g1=1,g1=1", ["g0", "g1"])):
        with pytest.raises(SystemExit):
            run.parse_betas(text, arms)
    assert run.parse_arms("fixed", "") == list(run.ARMS["fixed"])
    assert run.parse_arms("fixed", "quantile_fleet,g0,g2s") == ["g0", "g2s", "quantile_fleet"]
    for text in ("g2s", "g0,g9", "g0,g0"):
        with pytest.raises(SystemExit):
            run.parse_arms("fixed", text)
    assert run.parse_steps("2,4,6", "fixed") == [2, 4, 6] and run.parse_steps("", "fixed") == []
    for text, layout in (("1", "fixed"), ("6", "rolling"), ("2,2", "fixed"), ("x", "fixed")):
        with pytest.raises(SystemExit):
            run.parse_steps(text, layout)

    block = run.harness_block("fixed", chosen, {name: 2 for name in fixed}, sm.PILOT_SEED, True, calibration,
                              arms=run.ARMS["fixed"], betas=betas, g2s_25=True, s_gen=run.S_GEN_STEP_4)
    assert block["betas"] == betas and block["g2s_25pct"] is True and block["s_gen"] == 250
    assert block["arm_fleets"]["g2s"]["I0"] == every and "I0" not in block["arm_fleets"]["g2p"]
    digest = run.configuration_hash(block, calibration)
    for changed in ({"betas": {**betas, "g2r": 1.0}}, {"g2s_25pct": False}, {"arms": ["g0", "g0_80"]},
                    {"pilot_record": {"path": "x", "sha256": "0"}}):
        assert run.configuration_hash({**block, **changed}, calibration) != digest  # covered by the hash


def test_main_records_the_fixed_layout_options_and_the_pilot_record(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "dispatch", lambda jobs, *args, **kwargs: ([], list(jobs)))
    monkeypatch.setattr(run, "aggregate", lambda output: None)
    record = {"kind": "gendfl_pilot", "complete": True, "replications": 3,
              "frozen_betas": {"g1": 1.0, "g2s": 1.0, "g2r": 10.0, "g2p": 1.0},
              "probe": {"g2s_25pct": {"fitted": False}, "zero_shares": {"g2s": {"primary": 0.8}}},
              "stop_rule": {"g2s": {"proceeds": True}, "g2r": {"proceeds": False}, "g1": {"proceeds": True}}}
    path = tmp_path / "pilot_gendfl.json"
    path.write_text(json.dumps(record))

    def launch(folder, *extra):
        run.main(["--layout", "fixed", "--cells", "B0", "--replications", "1", "--pilot", "--allow-uncommitted",
                  "--output-dir", str(tmp_path / folder), *extra])
        return json.loads((tmp_path / folder / run.CONFIG).read_text())["pilot_fixed"]

    block = launch("a", "--betas", "g1=1,g2s=1,g2r=10", "--g2s-25", "--pilot-record", str(path),
                   "--s-ref-small", "1000", "--s-ref-large", "1000", "--shrinkage-steps", "2,4,6")
    entry = block["pilot_record"]
    assert entry["sha256"] == regression.sha256(path) and entry["path"] == str(path.resolve())
    assert entry["frozen_betas"] == record["frozen_betas"] and entry["stop_rule"]["g2r"] is False
    assert len(entry["differences"]) == 2  # G2-s at 25% against the probe, and G2-r against its stop rule
    assert block["g2s_25pct"] and block["arm_fleets"]["g2s"]["B0"] == list(run.FIXED_FLEETS)
    assert block["shrinkage_steps"] == [2, 4, 6] and block["s_gen"] == run.S_GEN_STEP_4
    # Without G2-s the 25% decision is moot; with a projected final state, the launch is compared with it.
    assert launch("pair", "--betas", "g2s=1", "--arms", "g0,g2p", "--pilot-record", str(path))[
        "pilot_record"]["differences"] == []
    final = {"arms": ["g0", "g0_80", "g2s", "quantile_fleet"], "g2s_25": False, "s_gen": 500,
             "cells": {"B0": 30, "TC": 20, "I0": 20}, "s_ref": {"small": 4000, "large": 1000}}
    projected = tmp_path / "projected.json"
    projected.write_text(json.dumps({**record, "launch": {"final": final}}))
    differences = launch("final", "--betas", "g2s=1", "--arms", "g0,g0_80,g2s,quantile_fleet", "--pilot-record",
                         str(projected))["pilot_record"]["differences"]
    assert len(differences) == 2 and "cells" in differences[0] and "S_ref" in differences[1]
    for folder, extra in (("b", ["--betas", "g1=1,g2s=1,g2r=10", "--shrinkage-steps", "2"]),  # step 2 needs S_ref 1000
                          ("c", ["--betas", "g1=1", "--arms", "g0,g1", "--g2s-25"]),  # no G2-s to run at 25%
                          ("d", ["--arms", "g0,g2s"]),  # G2-s needs its beta
                          ("e", ["--betas", "g1=1,g2s=1,g2r=10", "--shrinkage-steps", "1"])):  # a rolling step
        with pytest.raises(SystemExit):
            launch(folder, *extra)
    with pytest.raises(SystemExit):  # the Gen-DFL options belong to the fixed layout
        run.main(["--layout", "rolling", "--cells", "B0", "--replications", "1", "--pilot", "--allow-uncommitted",
                  "--output-dir", str(tmp_path / "f"), "--betas", "g1=1"])


# --- The Gen-DFL pilot's decisions ----------------------------------------------------------------------------

def fit(arm, setting, beta, start, best, replication=0, seconds=10.0):
    return {"arm": arm, "setting": setting, "beta": beta, "start_holdout": start, "best_holdout": best,
            "replication": replication, "fit_seconds": seconds}


def entry(nonzero, storms=100):
    return {"storms": storms, "nonzero_share": nonzero, "zero_share": 1 - nonzero}


def test_pilot_beta_choice_is_the_lowest_mean_best_holdout_over_the_arms_fleets():
    fits = [fit("g2s", "fleet_50pct", 0.1, 1.0, 0.5), fit("g2s", "fleet_100pct", 0.1, 1.0, 1.0),  # mean 0.75
            fit("g2s", "fleet_50pct", 1.0, 1.0, 0.75), fit("g2s", "fleet_100pct", 1.0, 1.0, 0.75),  # 0.75: a tie
            fit("g2s", "fleet_50pct", 10.0, 1.0, 1.0), fit("g2s", "fleet_100pct", 10.0, 1.0, 1.0),
            fit("g2s", "primary", 10.0, 1.0, 0.0), fit("g1", "fleet_50pct", 0.1, 1.0, 0.0)]
    beta, means = sp.frozen_beta(fits, "g2s", sp.HOLDOUT_FLEETS)
    assert beta == 0.1 and means == {0.1: 0.75, 1.0: 0.75, 10.0: 1.0}  # exact ties go to the smaller beta
    beta, means = sp.frozen_beta(fits, "g2s", sp.PILOT_FLEETS)  # the 25% fleet counts once G2-s runs there
    assert beta == 10.0 and means[10.0] == pytest.approx(2 / 3)
    assert sp.frozen_beta([fit("g1", "primary", 1.0, None, None)], "g1", sp.PILOT_FLEETS) == (None, {1.0: None})


def test_pilot_stop_rule_counts_replications_at_one_and_the_same_fleet():
    # Replication 0 improves at 50% only and replication 1 at 100% only: two of three improve somewhere, but no
    # single fleet has two improving replications, so the holdout criterion fails.
    split = [fit("g2s", fleet, 1.0, 1.0, best, replication)
             for replication, fleet, best in ((0, "fleet_50pct", 0.9), (0, "fleet_100pct", 1.0),
                                              (1, "fleet_50pct", 1.0), (1, "fleet_100pct", 0.9),
                                              (2, "fleet_50pct", 1.0), (2, "fleet_100pct", 1.0))]
    counts = sp.holdout_counts(split, "g2s", 1.0, sp.HOLDOUT_FLEETS, sp.improved)
    assert counts == {"fleet_50pct": {"replications": 3, "met": 1}, "fleet_100pct": {"replications": 3, "met": 1}}
    assert not sp.same_fleet(counts)
    same = [fit("g2s", fleet, 1.0, 1.0, best, replication)
            for replication, fleet, best in ((0, "fleet_100pct", 0.9), (1, "fleet_100pct", 0.95),
                                             (2, "fleet_100pct", 1.0), (0, "fleet_50pct", 1.0),
                                             (1, "fleet_50pct", 1.2), (2, "fleet_50pct", 1.0))]
    assert sp.same_fleet(sp.holdout_counts(same, "g2s", 1.0, sp.HOLDOUT_FLEETS, sp.improved))
    g2r = [fit("g2r", f["setting"], 1.0, 1.0, f["best_holdout"], f["replication"]) for f in same]
    g1 = [fit("g1", fleet, 1.0, 1.0, best, replication)  # 1% below the start passes, 0.5% does not
          for replication, fleet, best in ((0, "fleet_50pct", 0.99), (1, "fleet_50pct", 0.995),
                                           (2, "fleet_50pct", 0.98), (0, "fleet_100pct", 1.0))]
    shares = {"g2s": {"fleet_100pct": entry(0.25)},  # exactly 25% passes
              "g2r": {"fleet_100pct": entry(1.0), "primary": entry(0.24)}}
    rule = sp.stop_rule(same + g2r + g1, shares, {"g2s": 1.0, "g2r": 1.0, "g1": 1.0}, sp.HOLDOUT_FLEETS)
    assert rule["g2s"]["proceeds"] and rule["g2s"]["fit_time"]["max_seconds"] == 10.0
    assert not rule["g2r"]["proceeds"] and not rule["g2r"]["gradient"]["primary"]["passes"]  # checked at 25% too
    assert rule["g1"]["proceeds"] and rule["g1"]["holdout"]["counts"]["fleet_50pct"]["met"] == 2
    slow = [*same[:-1], fit("g2s", "fleet_50pct", 1.0, 1.0, 1.0, 2, seconds=301.0)]
    assert not sp.stop_rule(slow, shares, {"g2s": 1.0, "g2r": 1.0, "g1": 1.0}, sp.HOLDOUT_FLEETS)["g2s"][
        "proceeds"]  # one fit over 5 minutes


def test_pilot_probe_decision_and_prediction_7():
    rows = []  # three replications of four training storms at the 25% fleet; storm 0 is a single-county roster
    for replication in range(3):
        for storm in range(4):
            norm = 2.0 if storm in (0, 1) or (storm == 2 and replication == 0) else 0.0
            rows.append({"setting": "primary", "replication": replication, "g2s": norm,
                         "g2s_counted": 0.0 if storm == 0 else norm})
    shares = sp.gradient_shares(rows, "g2s")
    assert shares["primary"] == {"storms": 12, "zero": 8, "nonzero": 4, "zero_share": 8 / 12, "nonzero_share": 4 / 12}
    assert sp.probe_decision(shares)["fitted"]  # 4 of 12 nonzero, the single-county storms counted as zero
    later = sp.gradient_shares(rows[4:], "g2s")  # replications 1 and 2: 2 of 8 counted (the raw norms give 4)
    assert later["primary"]["nonzero"] == 2 and sp.probe_decision(later)["fitted"]  # exactly 25% passes
    below = sp.gradient_shares([*rows[4:], {"setting": "primary", "g2s": 0.0, "g2s_counted": 0.0}], "g2s")
    assert not sp.probe_decision(below)["fitted"]  # 2 of 9

    def shares_of(g2s_25, g2s_100, g2r):
        return {"g2s": {"primary": entry(g2s_25), "fleet_100pct": entry(g2s_100)},
                "g2r": {fleet: entry(g2r) for fleet in sp.PILOT_FLEETS}}

    assert sp.prediction_7(shares_of(0.6, 0.9, 0.8))["outcome"] == "confirmed"
    assert sp.prediction_7(shares_of(0.2, 0.9, 0.8))["outcome"] == "contradicted"  # not fitted at 25%
    assert sp.prediction_7(shares_of(0.6, 0.9, 0.5))["outcome"] == "contradicted"  # G2-r: not more than half
    assert sp.prediction_7(shares_of(0.6, 0.5, 0.8))["outcome"] == "contradicted"  # fewer zeros at 25%
    assert sp.prediction_7(shares_of(0.6, 0.6, 0.8))["outcome"] == "unresolved"  # equal zero shares


def test_pilot_cost_model_counts_each_shared_piece_once():
    costs = {"own": {"g0@primary": 2.0, "g0_80@primary": 1.0, "g2s@fleet_50pct": 10.0, "g2r@fleet_50pct": 12.0,
                     "g2r@primary": 11.0},
             "plan": {"g0@primary": 1.0, "g0_80@primary": 1.0, "g2s@fleet_50pct": 2.0, "g2r@fleet_50pct": 2.0,
                      "g2r@primary": 2.0},
             "components": {"g0_fit": 0.5, "start": 0.25, "forecasts": 0.125, "proxies": 1.0,
                            "problems:scenario:fleet_50pct": 3.0, "problems:scenario:primary": 2.0}}
    plan = {"g0": ["primary"], "g0_80": ["primary"], "g2s": ["fleet_50pct"], "g2r": ["primary", "fleet_50pct"]}
    total, by_arm, missing = sp.replication_seconds(costs, plan)
    # The harness's call order: at 25% G0 (its fit), G0-80 (the start) and G2-r (forecasts, proxies, problems at
    # 25%); at 50% G2-s (problems at 50%) and G2-r, whose shared pieces are built already.
    assert by_arm == {"g0": 2.5, "g0_80": 1.25, "g2r": 11.0 + 0.125 + 1.0 + 2.0 + 12.0, "g2s": 13.0}
    assert total == pytest.approx(sum(by_arm.values())) and missing == []
    halved, _, _ = sp.replication_seconds(costs, plan, s_gen_ratio=0.5)  # step 4 halves the generator plans
    assert total - halved == pytest.approx(0.5 * (1.0 + 1.0 + 2.0 + 2.0 + 2.0))
    assert sp.replication_seconds(costs, {"g1": ["primary"]})[2] == ["g1@primary"]


def test_pilot_shrinkage_applies_the_fixed_layout_steps_in_order_while_over_six_hours():
    start = {"s_ref": {"small": 4000, "large": 1000}, "s_gen": 500, "g2s_25": True,
             "cells": dict(sp.HARNESS_REPLICATIONS), "arms": list(sp.ARM_ORDER)}

    def hours(state):  # constructed: each change saves a known amount
        return (9.0 - (state["s_ref"]["small"] == 1000) - 0.5 * (state["s_gen"] == 250) - 0.4 * (not state["g2s_25"])
                - 0.6 * ("F+" not in state["cells"]) - 1.0 * ("g2p" not in state["arms"])
                - 0.5 * ("g2r" not in state["arms"]) - 0.25 * (state["cells"].get("TC") == 12)
                - 0.25 * ("g1" not in state["arms"]))

    stages, applied = sp.shrink(hours, start)
    assert applied == ["2", "4", "6a", "6b", "6c"] and stages[-1]["hours"] == pytest.approx(5.5)
    assert all(stage["hours"] > 6 for stage in stages[:-1])
    final = stages[-1]["state"]
    assert final["s_ref"] == {"small": 1000, "large": 1000} and final["s_gen"] == 250 and not final["g2s_25"]
    assert "F+" not in final["cells"] and not {"g0q", "g2p"} & set(final["arms"]) and "g2r" in final["arms"]
    _, applied = sp.shrink(lambda state: hours(state) + 1.0, {**start, "g2s_25": False})
    assert applied == ["2", "4", "6b", "6c", "6d"]  # 6a changes nothing without G2-s at 25%, so it is passed over
    _, applied = sp.shrink(lambda state: 20.0, start)
    assert applied == list(sp.SHRINK_ORDER)
    state, changed = sp.apply_step("6e", start)
    assert changed and state["cells"] == {"B0": 30, "TC": 12, "F+": 12, "I0": 12}
    assert sp.shrink(hours, start, trigger=10.0)[1] == []  # within the budget nothing is dropped


def constructed_pilot(replications=3, betas=(0.1, 1.0, 10.0)):
    """Finished pilot replications with constructed numbers: every call 100 s (90 s its own, 20 s of plans), beta 1
    the best for every fine-tuned arm, half the G2-s gradients and 80% of G2-r's nonzero at every fleet."""
    results = []
    for replication in range(replications):
        calls, fits, probe = [], [], []
        for fleet in sp.PILOT_FLEETS:
            for arm in sp.ARM_ORDER:
                if arm in sp.PERFECT_PROXY_ARMS and fleet == sp.QUARTER:
                    continue
                for beta in (betas if arm in sp.FINETUNED_ARMS else (None,)):
                    calls.append({"replication": replication, "arm": arm, "setting": fleet, "beta": beta, "tag": "",
                                  "outcome": "plans", "seconds": 100.0, "own_seconds": 90.0, "plan_seconds": 20.0})
                    if arm in sp.FINETUNED_ARMS:
                        fits.append(fit(arm, fleet, beta, 1.0, 0.9 if beta == 1.0 else 1.0, replication, 60.0))
            calls.append({"replication": replication, "arm": "g0", "setting": fleet, "beta": None, "tag": "s_gen_250",
                          "outcome": "plans", "seconds": 50.0, "own_seconds": 50.0, "plan_seconds": 10.0})
            probe += [{"setting": fleet, "g2s_counted": float(storm < 5), "g2r_counted": float(storm < 8),
                       "g2s_alpha_1_counted": 1.0} for storm in range(10)]
        components = {"g0_fit": 1.0, "start": 5.0, "forecasts": 1.0, "proxies": 10.0, "mleq": 5.0, "true_draws": 5.0,
                      "quantile": 2.0, **{f"problems:{kind}:{fleet}": 3.0 for kind in ("scenario", "task", "true")
                                          for fleet in sp.PILOT_FLEETS}}
        results.append({"replication": replication, "calls": calls, "fits": fits, "probe": probe, "errors": [],
                        "components": components})
    return results


def test_pilot_record_freezes_betas_applies_the_stop_rule_and_projects_the_harness(cell, tmp_path):
    cells_by_name = {name: run.Cell(name, "fixed", cell.mechanism, run.FIXED_FLEETS, 20)
                     for name in ("B0", "TC", "F+", "I0")}
    measured = [{"seconds": {"total": 400.0, "extra_arms": 200.0},
                 "planning": [{"counties": 10, "s_ref": 4000, "references": 2.0},
                              {"counties": 50, "s_ref": 1000, "references": 4.0}]}]
    saa = {"bands": {"small": {"s_ref": 4000}, "large": {"s_ref": 1000}},
           "storms": [{"counties": 10, "seconds_1000": 1.0, "seconds_4000": 8.0},
                      {"counties": 50, "seconds_1000": 2.0, "seconds_2000": 5.0}]}
    assert sp.measured_overhead(measured, {"small": 1000, "large": 1000}, saa["storms"])[0] == 194.0 + 0.25 + 4.0
    record = sp.gendfl_record(constructed_pilot(), (0.1, 1.0, 10.0), cells_by_name, measured, saa,
                                 record_path="pilot_gendfl.json")
    assert record["frozen_betas"] == {"g1": 1.0, "g2s": 1.0, "g2r": 1.0, "g2p": 1.0}
    assert record["probe"]["g2s_25pct"]["fitted"] and record["probe"]["zero_shares"]["g2s"]["primary"] == 0.5
    assert all(outcome["proceeds"] for outcome in record["stop_rule"].values())
    assert record["arms_after_stop_rule"] == list(sp.ARM_ORDER)
    assert record["prediction_7"]["outcome"] == "unresolved"  # equal G2-s zero shares at 25% and 100%
    assert record["unit_costs"]["s_gen_250_ratio"] == 0.5
    assert record["unit_costs"]["arms"]["g2s"]["own_seconds"] == {fleet: 90.0 for fleet in sp.PILOT_FLEETS}
    projection = record["projection"]
    # B0 at the start: 200 s of measured stages plus 22 calls of 90 s and 53 s of shared pieces.
    assert projection["unit_seconds"]["B0"] == pytest.approx(200.0 + 22 * 90.0 + 53.0)
    assert projection["unit_seconds"]["I0"] == pytest.approx(200.0 + 18 * 90.0 + 37.0)  # no perfect-proxy pair
    assert projection["stages"][0]["hours"] == pytest.approx((70 * 2233.0 + 20 * 1857.0) / 4 / 3600)
    applied = projection["steps_applied"]
    assert applied == list(sp.SHRINK_ORDER)[:len(applied)] and applied[:2] == ["2", "4"]
    assert projection["hours"] <= sp.TRIGGER_HOURS or applied == list(sp.SHRINK_ORDER)
    command = record["launch"]["command"]
    assert "--layout fixed" in command and "--pilot-record pilot_gendfl.json" in command
    assert "--s-ref-small 1000 --s-ref-large 1000" in command and "--shrinkage-steps 2,4,6" in command
    assert ("--nonbase-replications 12" in command) == ("6e" in applied)
    assert ("--g2s-25" in command) == projection["final"]["g2s_25"]
    record = sp.gendfl_record(constructed_pilot(), (0.1, 1.0, 10.0), cells_by_name)
    assert record["projection"] == {"computed": False, "reason": "no measured fixed-layout replication (--measured)"}
