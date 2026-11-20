"""The exploratory run of the data-only generator arms on the real storms (storm_join/simulation_plan.md, "Exploratory
run on the real storms").

After the simulated runs, G0 (both plans), G2-s, the 80% start, G2-r, G1 and quantile_fleet run once on the real
rolling evaluation: the main run's adopted design, test seasons 2018-2025 and its saved selections. For each test
season the arms are fitted on that season's fitting storms, as the pipeline's policies are, and planned at the main
run's fleets. Every setting (beta, training steps, S_gen) is frozen from the Gen-DFL pilot, and nothing is tuned on
real outcomes. The run is exploratory: no decision rule applies, the realized tail rests on about five storms, and the
main pipeline's results and policies do not change. Its only output is results/simulation/real_gendfl.json.

Each test season runs in its own process. The unchanged pipeline (with the exact vectorized expected-loss dispatch, and
with the frontier and whole-crew analyses stubbed out because they change no plan) runs for that season inside the
simulation harness's capture of the scored season blocks. The arms are fitted and planned on the captured block by
simulation_run.extra_arms, and every plan is scored on the realized labels by rolling_evaluation.storm_losses. The
parent checks that the captured selections equal the saved run's and that the pipeline's realized losses equal
rolling_storms.csv's. It then computes P with the pipeline's storm bootstrap (2,000 draws, seed 0, settings in the main
run's order, so the pipeline policies' intervals are the saved run's), paired differences against G0 and quantile on
the same draws, and the realized across-storm CVaR80 and CVaR90.

One departure from the simulated harness is recorded in the output (the Day-4 review's finding G-3). Some real rows are
ineligible, so each training storm's fleet is sized from the out-of-season forecast summed over its eligible counties,
the counties its decision problem covers, rather than over its full roster. Test storms are planned exactly as the
pipeline plans them.

From the project root, once the Gen-DFL pilot's record and the fixed-layout block are committed:
  uv run -q --with-requirements storm_join/requirements.txt --with torch==2.9.1 \
      python -m storm_join.simulation_real --workers 4
--seasons and --smoke (short fits) are for smoke runs, which write outside storm_join/results.
"""

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from . import regression, rolling_evaluation, simulation_mechanism as sm
from . import simulation_run as run
from .regression import CANDIDATE_FEATURES, RESULTS, exclusion_reason
from .risk_allocation import cvar
from .simulation_calibrate import SIMULATION_RESULTS, within
from .simulation_dispatch import fast_expected_loss_dispatch

REAL_SEED = 20261122  # the real run's seed root (main grid 20261119, pilots 20261120, calibration 20261121)
TABLE = RESULTS / "county_storm.csv"
SAVED_SUMMARY = RESULTS / "rolling_summary.json"
SAVED_STORMS = RESULTS / "rolling_storms.csv"
OUTPUT = SIMULATION_RESULTS / "real_gendfl.json"
PILOT_RECORD = SIMULATION_RESULTS / "pilot_gendfl.json"
CONFIG = SIMULATION_RESULTS / "config.json"
SETTINGS = ("primary", "fleet_10pct", "fleet_50pct", "fleet_100pct")  # the main run's order (all_settings)
FINETUNED_SETTINGS = ("primary", "fleet_50pct", "fleet_100pct")
DATA_ONLY_ARMS = ("g0", "g0_80", "g2s", "g2r", "g1", "quantile_fleet")  # the perfect-proxy pair needs the true law
ALWAYS = ("g0", "g0_80", "quantile_fleet")
G0_PLANS = {"el": "gen_mle_el", "cvar_90": "gen_mle_cvar_90"}
COMPARATORS = ("gen_mle_el", "gen_mle_cvar_90", "quantile")
REALIZED_TAILS = (rolling_evaluation.TAIL_LEVEL, 0.9)
TOLERANCE = 1e-9
SMOKE = {"s_gen": 60, "contrastive_steps": 5, "task_steps": 5, "training_samples": 50}


# ---------------------------------------------------------------------------------------------------------------
# Frozen inputs, arms and the output guard
# ---------------------------------------------------------------------------------------------------------------

def arm_settings(arms, g2s_25):
    """{arm: settings}: G0 and quantile_fleet at every fleet the main run scores (10% included), the 80% start, G2-r and
    G1 at 25%, 50% and 100%, and G2-s at 50% and 100%, and at 25% when the pilot's probe passed."""
    plan = {}
    for arm in arms:
        if arm in ("g0", "quantile_fleet"):
            plan[arm] = SETTINGS
        elif arm == "g2s":
            plan[arm] = tuple(name for name in FINETUNED_SETTINGS if name != "primary" or g2s_25)
        else:
            plan[arm] = FINETUNED_SETTINGS
    return plan


def frozen_inputs(pilot_path=PILOT_RECORD, config_path=CONFIG):
    """The frozen settings: the betas, the decision on G2-s at the 25% fleet and the stop rule from the Gen-DFL pilot's
    record (G0, the 80% start and quantile_fleet always run), and S_gen from the fixed-layout block of config.json."""
    pilot_path = Path(pilot_path)
    record = json.loads(pilot_path.read_text())
    if record.get("kind") != "gendfl_pilot" or not record.get("complete"):
        raise SystemExit(f"{pilot_path} is not a complete Gen-DFL pilot record")
    passed = set(record.get("arms_after_stop_rule") or [])
    arms = [arm for arm in DATA_ONLY_ARMS if arm in ALWAYS or arm in passed]
    betas = {arm: float(record["frozen_betas"][arm]) for arm in ("g1", "g2s", "g2r") if arm in arms}
    s_gen, source = run.S_GEN, "simulation_run.S_GEN (config.json has no fixed-layout block)"
    if Path(config_path).exists():
        block = json.loads(Path(config_path).read_text()).get("fixed")
        if block:
            s_gen, source = int(block["s_gen"]), "the fixed-layout block of config.json"
    return {"arms": arms, "betas": betas, "g2s_25": bool(record["probe"]["g2s_25pct"]["fitted"]), "s_gen": s_gen,
            "s_gen_source": source,
            "stop_rule": {arm: outcome.get("proceeds") for arm, outcome in (record.get("stop_rule") or {}).items()},
            "pilot_record": {"path": run.display_path(pilot_path), "sha256": regression.sha256(pilot_path)}}


def guard_output(path, smoke=False):
    """Inside storm_join/results the run writes results/simulation/real_gendfl.json and nothing else, so it never
    touches results/candidates or a main-run output; a smoke run writes outside storm_join/results."""
    path = Path(path).resolve()
    if within(path, RESULTS.resolve()):
        if smoke:
            raise SystemExit("A smoke run writes outside storm_join/results")
        if path != OUTPUT.resolve():
            raise SystemExit(f"Inside storm_join/results the real-storm run writes only {run.display_path(OUTPUT)}, "
                             f"not {path}")
    return path


# ---------------------------------------------------------------------------------------------------------------
# One test season
# ---------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def pipeline_patches():
    """The unchanged pipeline with the exact vectorized expected-loss dispatch (simulation_dispatch; it equals the
    original to 5.5e-14) and the frontier and whole-crew analyses stubbed out, since they change no plan."""
    with run.patched(rolling_evaluation, "expected_loss_dispatch", fast_expected_loss_dispatch), \
            run.patched(rolling_evaluation, "frontier", lambda season, budgets: []), \
            run.patched(rolling_evaluation, "integer_versions", lambda season, budgets, plans: []):
        yield


def storm_code(storm_id):
    """A storm's 32-bit key for its per-storm generators."""
    return int.from_bytes(hashlib.sha256(str(storm_id).encode()).digest()[:4], "big")


def real_storm_rng(season):
    """``storm_rng(stream, storm_id)`` of the real run: keyed by the seed root, the test season, the stream and the
    storm (stream 6 gives the generator planning draws every arm shares)."""
    def storm_rng(stream, storm_id):
        return sm.stream_rng(REAL_SEED, season, stream, storm_code(storm_id))
    return storm_rng


def eligible_fleets(rows, fitting_seasons, ridge_alpha, setting):
    """Training-storm fleets over each storm's eligible counties (the G-3 departure): the setting's fraction of the
    out-of-season 11-feature Ridge forecast summed over the eligible rows of each fitting-season storm, the rows its
    decision problem plans."""
    from . import simulation_generator as sg

    eligible = [row for row in rows if exclusion_reason(row) is None]
    forecasts = sg.out_of_season_forecasts(eligible, fitting_seasons, ridge_alpha, setting.customers_per_crew)
    return sg.fleets_from_forecasts(forecasts, setting.fleet_fraction)


def real_block_state(context, block, selections):
    """The fixed-layout arms' shared state of a real season block: simulation_generator.BlockState with training
    fleets from ``eligible_fleets``."""
    from . import simulation_generator as sg

    class RealBlockState(sg.BlockState):
        def fleets(self, setting):
            if setting.fleet_fraction is None:
                return super().fleets(setting)
            return self.cached(("eligible_fleets", setting.name), lambda: eligible_fleets(
                self.context.rows, self.fitting.seasons, self.selections["ridge"], setting))

    return RealBlockState(context, block, selections)


def real_context(rows, season, plan, s_gen, overrides=None):
    """The ArmContext of one real test season: the table's rows, the 80/20 split's generator and the torch seed from
    the training stream keyed by the season, the real storms' per-storm generators, no true-law sampler, the fleets
    each fixed-layout arm runs at and S_gen."""
    from . import simulation_generator as sg

    training = sm.stream_rng(REAL_SEED, season, sm.TRAINING)
    torch_seed = int(training.integers(2**63 - 1))
    return sg.ArmContext(rows=rows, split_rng=training, torch_seed=torch_seed, storm_rng=real_storm_rng(season),
                         true_sampler=None, arm_fleets={arm: tuple(names) for arm, names in plan.items() if arm != "g0"},
                         s_gen=s_gen, **(overrides or {}))


def run_season(job):
    """The pipeline for one test season with the capture, the arms on its captured block at each setting, and every
    plan scored on the realized labels. Returns JSON-ready storm rows per setting, fits, failures and seconds."""
    import torch

    torch.set_num_threads(1)
    season, plan = int(job["season"]), {arm: tuple(names) for arm, names in job["plan"].items()}
    table, features = Path(job["table"]), Path(job["features"])
    seconds = {}
    began = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="real_gendfl_") as scratch, pipeline_patches(), run.capture() as captured:
        summary = rolling_evaluation.run(table, Path(scratch) / "rolling", seasons=[season],
                                         setting_names=list(job["settings"]), features_path=features)
    seconds["pipeline"] = time.perf_counter() - began
    if not captured:
        raise ValueError(f"The pipeline scored no block in season {season}")
    block = captured[0].block
    if any(item.block is not block for item in captured):
        raise ValueError(f"Season {season}'s settings were scored on different blocks")
    selections = summary["selections"][str(season)]
    context = real_context(regression.read_table(table, features), season, plan, job["s_gen"], job.get("overrides"))
    context.states[id(block)] = real_block_state(context, block, selections)
    inputs = run.ArmInputs(real_storm_rng(season), job["s_gen"], context, job["betas"])
    out = {"season": season, "selections": run.plain(selections), "settings": {}, "fits": [], "failures": [],
           "training_rows": 0, "arm_seconds": {}}
    run._FITTED.clear()
    for item in captured:
        setting = item.setting
        chosen = [arm for arm in plan if setting.name in plan[arm]]
        began = time.perf_counter()
        results = run.extra_arms(block, setting, item.budgets, selections, chosen, inputs)
        plans = {name: item.plans[name] for name in rolling_evaluation.POLICIES}
        for arm, result in results.items():
            out["arm_seconds"][f"{arm}@{setting.name}"] = result.get("seconds")
            if "error" in result:
                out["failures"].append({"arm": arm, "setting": setting.name, "error": result["error"],
                                        "traceback": result.get("traceback", "")[-3000:]})
                continue
            if result.get("skipped"):
                continue
            for name, crews in result["plans"].items():
                plans[name] = np.asarray(crews, dtype=float)
            out["fits"] += [run.plain({**fit, "arm": arm, "setting": setting.name}) for fit in result.get("fits", [])]
            out["training_rows"] += len(result.get("training", []))
        scored = rolling_evaluation.storm_losses(block, setting, item.budgets, plans)
        for mine, theirs in zip(scored, item.results, strict=True):  # the pipeline's own losses are unchanged
            for name in (*rolling_evaluation.POLICIES, "oracle"):
                if loss_difference(mine[f"{name}_loss"], theirs[f"{name}_loss"]) > TOLERANCE:
                    raise AssertionError(f"{name}'s loss of {mine['storm_id']} changed when the arms were scored")
        out["settings"][setting.name] = [run.plain(row) for row in scored]
        seconds[f"arms_{setting.name}"] = time.perf_counter() - began
    run._FITTED.clear()
    out["seconds"] = seconds
    return out


def season_job(job):
    """One test season in a worker process (simulation_run.dispatch); a failure is returned, never raised."""
    began = time.perf_counter()
    try:
        run.initialize_worker()
        return {**job, "status": "done", "seconds": time.perf_counter() - began, "payload": run_season(job)}
    except (Exception, SystemExit) as error:  # noqa: BLE001 - the parent records every failure
        return {**job, "status": "failed", "error": "".join(traceback.format_exception(error)),
                "seconds": time.perf_counter() - began}


# ---------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------

def p_matrix(losses, oracle, anchor, index):
    """P per row of ``index`` (storm resamples) and column of ``losses`` (scored storms x plans): (mean loss of the
    anchor - mean loss of the plan) / (mean loss of the anchor - mean perfect-foresight loss), NaN where that gap is at
    most 1e-9, as rolling_evaluation.bootstrap_summary computes it."""
    means = losses[index].mean(axis=1)
    gap = means[:, anchor] - oracle[index].mean(axis=1)
    valid = gap > 1e-9
    return np.where(valid[:, None], (means[:, [anchor]] - means) / np.where(valid, gap, 1.0)[:, None], np.nan)


def interval(values):
    finite = values[np.isfinite(values)]
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))] if len(finite) else None


def plan_names(plan):
    """The arms' plan names in run order."""
    names = []
    for arm in plan:
        names += list(run.plan_names(arm))
    return names


def setting_scores(storm_rows, policies, rng):
    """One setting's scores: rolling_evaluation.bootstrap_summary over the pipeline policies and the arms' plans (its
    storm resamples taken from ``rng``, as the main run's), each plan's realized CVaR90 beside the main run's CVaR80,
    and the paired differences in P of every arm plan against both G0 plans and quantile on the same resamples."""
    scored = [row for row in storm_rows if row["scored_counties"]]
    state = rng.bit_generator.state
    summary = rolling_evaluation.bootstrap_summary(storm_rows, policies, rng)
    replay = np.random.default_rng()
    replay.bit_generator.state = state
    index = replay.integers(0, len(scored), size=(rolling_evaluation.BOOTSTRAP_DRAWS, len(scored)))
    losses = np.array([[row[f"{name}_loss"] for name in policies] for row in scored], dtype=float)
    oracle = np.array([row["oracle_loss"] for row in scored], dtype=float)
    anchor = policies.index("unconditional")
    point = p_matrix(losses, oracle, anchor, np.arange(len(scored))[None, :])[0]
    draws = p_matrix(losses, oracle, anchor, index)
    weights = np.full(len(scored), 1 / len(scored))
    for column, name in enumerate(policies):
        summary["policies"][name]["tail_loss_cvar90"] = float(cvar(losses[:, column], weights, 0.9))
    paired = []
    arms = [name for name in policies if name not in rolling_evaluation.POLICIES]
    for name in arms:
        for other in COMPARATORS:
            if other == name or other not in policies:
                continue
            a, b = policies.index(name), policies.index(other)
            paired.append({"plan": name, "minus": other, "difference": float(point[a] - point[b]),
                           "interval": interval(draws[:, a] - draws[:, b])})
    summary["paired_differences"] = paired
    return summary


def loss_difference(mine, theirs):
    """The relative difference between two storm losses; a storm without scored counties has no loss (None, or an
    empty cell in rolling_storms.csv), which matches only another missing loss."""
    missing = [value is None or value == "" for value in (mine, theirs)]
    if any(missing):
        return 0.0 if all(missing) else math.inf
    mine, theirs = float(mine), float(theirs)
    return abs(mine - theirs) / max(1.0, abs(theirs))


def saved_losses():
    with SAVED_STORMS.open(newline="") as stream:
        return {(row["setting"], row["storm_id"]): row for row in csv.DictReader(stream)}


def assemble(finished, frozen, plan, seasons, smoke):
    """The record of the run from the finished season jobs: checks against the saved run, scores per setting, fits,
    failures, deviations and runtime."""
    failed = [result for result in finished if result["status"] != "done"]
    payloads = sorted((result["payload"] for result in finished if result["status"] == "done"),
                      key=lambda payload: payload["season"])
    saved = json.loads(SAVED_SUMMARY.read_text())
    mismatched = [payload["season"] for payload in payloads
                  if json.loads(json.dumps(payload["selections"])) != saved["selections"][str(payload["season"])]]
    stored, worst = saved_losses(), 0.0
    for payload in payloads:
        for setting, rows in payload["settings"].items():
            for row in rows:
                reference = stored[(setting, row["storm_id"])]
                for name in (*rolling_evaluation.POLICIES, "oracle"):
                    worst = max(worst, loss_difference(row[f"{name}_loss"], reference[f"{name}_loss"]))
    if mismatched or worst > TOLERANCE:
        raise SystemExit(f"The captured pipeline does not reproduce the saved run (selections differ in "
                         f"{mismatched}; largest relative loss difference {worst:.3g})")
    complete = not failed and len(payloads) == len(seasons) == len(saved["selections"])
    rng = np.random.default_rng(rolling_evaluation.SEED)
    settings, reproduction = {}, 0.0
    all_names = [*rolling_evaluation.POLICIES, *plan_names(plan)]
    for setting in SETTINGS:
        storm_rows = [row for payload in payloads for row in payload["settings"].get(setting, [])]
        if not storm_rows:
            continue
        names = [name for name in all_names if all(f"{name}_loss" in row for row in storm_rows)]
        missing = [name for name in all_names if name not in names
                   and any(f"{name}_loss" in row for row in storm_rows)]
        scores = setting_scores(storm_rows, names, rng)
        if complete:
            reference = saved["settings_results"][setting]["policies"]
            for name in rolling_evaluation.POLICIES:
                ours, theirs = scores["policies"][name], reference[name]
                reproduction = max(reproduction, abs(ours["prescriptiveness"] - theirs["prescriptiveness"]),
                                   *(abs(x - y) for x, y in zip(ours["prescriptiveness_95ci"],
                                                                theirs["prescriptiveness_95ci"])))
        scores["incomplete_plans"] = missing
        settings[setting] = scores
    rows = regression.read_table(TABLE, CANDIDATE_FEATURES)
    ineligible = [row for row in rows if exclusion_reason(row) is not None]
    storms = sorted({row["storm_id"] for row in ineligible})
    return {
        "kind": "real_gendfl", "plan": "storm_join/simulation_plan.md (Exploratory run on the real storms)",
        "status": "exploratory: no decision rule applies; the realized tail rests on about five storms; the main "
                  "pipeline's results and policies do not change",
        "smoke": bool(smoke), "complete": complete, "seasons": list(seasons),
        "protocol": {
            "design": "the main run's adopted design, its test seasons and saved selections (rolling_summary.json)",
            "pipeline": "rolling_evaluation.run per test season, unchanged but for the exact vectorized expected-loss "
                        "dispatch, with the frontier and whole-crew analyses stubbed out; settings "
                        f"{list(SETTINGS)}",
            "arms": {arm: list(names) for arm, names in plan.items()},
            "seeds": f"seed root {REAL_SEED}, keyed by test season (the 80/20 split and torch seeds, stream "
                     f"{sm.TRAINING}) and by storm (generator planning draws, stream {sm.GENERATOR})",
            "scores": "realized storm loss on the scored storms; P with rolling_evaluation.bootstrap_summary (2,000 "
                      "storm resamples, seed 0, settings in the main run's order); paired differences in P against "
                      "both G0 plans and quantile on the same resamples; realized across-storm CVaR80 and CVaR90",
        },
        "frozen": frozen, "smoke_overrides": SMOKE if smoke else None,
        "checks": {"selections_match_saved_run": not mismatched,
                   "pipeline_realized_loss_max_relative_difference": worst,
                   "pipeline_p_and_interval_max_abs_difference_from_saved_run": reproduction if complete else None},
        "settings": settings,
        "fits": [fit for payload in payloads for fit in payload["fits"]],
        "failures": [{"season": payload["season"], **failure} for payload in payloads
                     for failure in payload["failures"]]
                    + [{"season": result["season"], "error": result.get("error", "")[-3000:]} for result in failed],
        "deviations": [{
            "id": "real-training-fleets",
            "text": f"On the real table {len(ineligible)} of {len(rows)} rows are ineligible, in {len(storms)} storms. "
                    "The simulated harness sizes a training storm's fleet on its full roster (group_rosters keeps "
                    "ineligible rows) while the storm's decision problem covers its eligible fitting rows only; "
                    "every simulated row is eligible, so the simulated runs are unaffected. The real run sizes each "
                    "training storm's fleet from the out-of-season 11-feature Ridge forecast summed over its "
                    "eligible counties, the counties its decision problem plans (the Day-4 review's finding G-3). "
                    "Test storms are planned exactly as the pipeline plans them.",
            "affects": "the exploratory run on the real storms"}],
        "provenance": {**run.code_fields(allow_uncommitted=True), "plan_sha256": regression.sha256(run.PLAN),
                       "table_sha256": regression.sha256(TABLE), "features_sha256": regression.sha256(CANDIDATE_FEATURES),
                       "saved_summary_sha256": regression.sha256(SAVED_SUMMARY),
                       "saved_storms_sha256": regression.sha256(SAVED_STORMS),
                       "environment": run.recorded_environment(run.PACKAGES)},
        "runtime": {"seasons": {str(payload["season"]): {"stages": payload["seconds"], "arms": payload["arm_seconds"]}
                                for payload in payloads},
                    "jobs": {str(result["season"]): result["seconds"] for result in finished}},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--pilot-record", type=Path, default=PILOT_RECORD)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--seasons", default="", help="comma-separated test seasons (smoke runs)")
    parser.add_argument("--smoke", action="store_true", help=f"short fits ({SMOKE}); writes outside storm_join/results")
    parser.add_argument("--allow-uncommitted", action="store_true", help="smoke runs only")
    args = parser.parse_args(argv)
    if args.allow_uncommitted and not args.smoke:
        raise SystemExit("--allow-uncommitted is for smoke runs only; the real-storm run runs from committed code")
    output = guard_output(args.output, smoke=args.smoke or bool(args.seasons))
    run.code_fields(args.allow_uncommitted)  # refuses a dirty checkout unless allowed
    if regression.EXCLUDE_CENSORED:
        raise SystemExit("The real-storm run uses the main run's labels: unset STORM_JOIN_EXCLUDE_CENSORED")
    frozen = frozen_inputs(args.pilot_record, args.config)
    plan = arm_settings(frozen["arms"], frozen["g2s_25"])
    saved = json.loads(SAVED_SUMMARY.read_text())
    seasons = ([int(year) for year in args.seasons.split(",") if year.strip()] if args.seasons
               else sorted(int(year) for year in saved["selections"]))
    s_gen = SMOKE["s_gen"] if args.smoke else frozen["s_gen"]
    overrides = {key: value for key, value in SMOKE.items() if key != "s_gen"} if args.smoke else None
    jobs = [{"layout": "real", "cell": "real", "replication": season, "season": season, "table": str(TABLE),
             "features": str(CANDIDATE_FEATURES), "settings": list(SETTINGS),
             "plan": {arm: list(names) for arm, names in plan.items()}, "betas": frozen["betas"], "s_gen": s_gen,
             "overrides": overrides} for season in seasons]
    for name in run.THREAD_VARIABLES:  # spawned workers inherit these before numpy loads
        os.environ[name] = "1"
    began = time.time()
    finished, _ = run.dispatch(jobs, args.workers, 0.0, limit_seconds=math.inf, worker=season_job)
    record = assemble(finished, frozen, plan, seasons, args.smoke)
    record["runtime"]["wall_seconds"] = time.time() - began
    run.write_atomic(output, run.json_text(record))
    print(f"wrote {output}", flush=True)
    for setting, scores in record["settings"].items():
        values = {name: scores["policies"][name]["prescriptiveness"] for name in plan_names(plan)
                  if name in scores["policies"]}
        print(f"{setting}: " + ", ".join(f"{name} {value:.3f}" for name, value in values.items() if value is not None))
    if record["failures"]:
        print(f"{len(record['failures'])} failures recorded", flush=True)


if __name__ == "__main__":
    main()
