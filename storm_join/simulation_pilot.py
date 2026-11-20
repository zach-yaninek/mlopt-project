"""Pilot tools of the simulation study (storm_join/simulation_plan.md, "References: SAA check", "Compute budget and
shrinkages" and the Day-4 Gen-DFL pilot under "Order of work"): the SAA check that fixes S_ref, the rolling pilot's
runtime projection, and the Gen-DFL pilot.

The Gen-DFL pilot (task ``gendfl``) builds replications 0..R-1 (default 3) of the fixed-layout B0 cell on the pilot
seed root exactly as simulation_run.run_replication builds them (layout, labels, the patched pipeline with the
capture, the arms' context), then at the 25%, 50% and 100% fleets fits G1, G2-s and G2-r at every beta of the grid
{0.1, 1, 10}, runs the gradient probe, and runs G0, G0-80, G0q, G2-p (at every beta of G2-s's grid, in the same pass)
and quantile_fleet for timing. Its decision record freezes beta per arm, applies the stop rule and the 25% decision
for G2-s, checks prediction 7, reports every arm's per-replication unit cost at its frozen beta and projects the
fixed-layout harness's wall time on 4 workers with the shrinkage steps it triggers. The training curves go to a CSV
flagged as pilot. Each finished replication is kept in WORK_DIR/gendfl/, so an interrupted pilot resumes where it
stopped; the record is written once every replication has finished.

usage:
  python -m storm_join.simulation_pilot saa PILOT_DIR [--output FILE]
  python -m storm_join.simulation_pilot project PILOT_DIR
  python -m storm_join.simulation_pilot gendfl WORK_DIR [--replications 3] [--betas 0.1,1,10] [--measured DIR]
         [--saa-record FILE] [--max-new N] [--output FILE] [--curves FILE]

PILOT_DIR is a pilot run's output folder (simulation_run.py --pilot). WORK_DIR holds the Gen-DFL pilot's replications
and must lie outside every checkout; --measured names a simulation_run output folder with a measured fixed-layout
replication, whose references and scoring enter the projection. Pilot outputs are never results.
"""

import argparse
import copy
import csv
import gzip
import json
import math
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import regression, simulation_mechanism as sm, simulation_references as sr
from .rolling_evaluation import all_settings
from .simulation_calibrate import SIMULATION_RESULTS, Real

SAA_SIZES = (1000, 2000, 4000)
SAA_SMALL_ONLY = 50  # S = 4,000 only up to 50 counties
SAA_STORMS = 12
SAA_SCORING = 50_000
SAA_REPLICATION = 1000  # a pilot-root key no pilot replication uses
SAA_SETTINGS = ("primary", "fleet_100pct")
CEILING_SHARE, LOSS_SHARE = 0.10, 0.0005
LARGE_ROSTER, SLOW_SECONDS = 100, 60.0


def pilot_storms(pilot_dir):
    """(roster, counties, setting, fleet) for every scored original storm in the pilot's rolling B0 replications."""
    found = {}
    for path in sorted(Path(pilot_dir).glob("runs/rolling/B0/*/storms.csv.gz")):
        with gzip.open(path, "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("policy") not in ("EL*", "CV*") or row["setting"] not in SAA_SETTINGS:
                    continue
                key = (int(row["roster"]), row["setting"])
                found.setdefault(key, (int(row["counties"]), float(row["fleet"])))
    return found


def choose_storms(found, count=SAA_STORMS):
    """Rosters spanning the sizes seen in the pilot (both settings present), evenly spaced in size order."""
    rosters = sorted({roster for roster, setting in found if all((roster, s) in found for s in SAA_SETTINGS)},
                     key=lambda roster: (found[(roster, SAA_SETTINGS[0])][0], roster))
    picks = np.unique(np.round(np.linspace(0, len(rosters) - 1, min(count, len(rosters)))).astype(int))
    return [rosters[i] for i in picks]


def run_saa(pilot_dir, calibration_path):
    """CV* at S = 1,000, 2,000 and 4,000 (4,000 up to 50 counties) for 12 pilot storms at the 25% and 100% fleets,
    scored on 50,000 fresh true draws; S_ref per size band, and the residual SAA error."""
    real = Real()
    base = sm.Mechanism.from_dict(json.loads(Path(calibration_path).read_text())["base"])
    settings = {setting.name: setting for setting in all_settings()}
    found = pilot_storms(pilot_dir)
    rows = []
    for roster in choose_storms(found):
        counties = found[(roster, SAA_SETTINGS[0])][0]
        index = real.drivers.rows_of(roster)
        customers = real.drivers.customers[index]
        sizes = [s for s in SAA_SIZES if s < SAA_SIZES[-1] or counties <= SAA_SMALL_ONLY]

        def draws(stream, size):
            rng = sm.storm_rng(sm.PILOT_SEED, SAA_REPLICATION, stream, roster, 0)
            return sm.labels_from_fractions(sm.sample_storm(base, real.drivers, roster, size, rng), customers)

        planning = draws(sm.REFERENCE, sr.S_REF_EL)
        validation = draws(sm.VALIDATION, sr.VALIDATION_DRAWS)
        scoring = draws(sm.SCORING, SAA_SCORING)
        for name in SAA_SETTINGS:
            setting = settings[name]
            scale = 1.0 / setting.customers_per_crew
            fleet = found[(roster, name)][1]
            plans, seconds = {}, {}
            for size in sizes:
                began = time.perf_counter()
                result = sr.reference_plans(planning * scale, validation * scale, fleet, setting, size)
                seconds[size] = time.perf_counter() - began
                plans[size] = result["CV*"]
                el = result["EL*"]
            tails = {size: sr.equal_cvar(sr.losses(plan, scoring * scale, setting), sr.ALPHA)
                     for size, plan in plans.items()}
            tail_el = sr.equal_cvar(sr.losses(el, scoring * scale, setting), sr.ALPHA)
            best = min(min(tails.values()), tail_el)
            ceiling = tail_el - best
            threshold = max(CEILING_SHARE * ceiling, LOSS_SHARE * tail_el)
            rows.append({"roster": roster, "counties": counties, "setting": name, "fleet": fleet,
                         "cvar_el": tail_el, "best": best, "ceiling": ceiling, "threshold": threshold,
                         **{f"excess_{s}": tails[s] - best for s in sizes},
                         **{f"seconds_{s}": seconds[s] for s in sizes},
                         "passes": [s for s in sizes if tails[s] - best <= threshold]})
    return rows, s_ref_bands(rows)


def s_ref_bands(rows):
    """S_ref per size band (at most 40 counties; above), the smallest S at which every storm in the band passes;
    for rosters above 100 counties an S slower than 60 s per LP falls back to 2,000."""
    bands = {}
    for band, members in (("small", [r for r in rows if r["counties"] <= sr.S_REF_LIMIT]),
                          ("large", [r for r in rows if r["counties"] > sr.S_REF_LIMIT])):
        if not members:
            continue
        candidates = sorted({s for r in members for s in SAA_SIZES if f"excess_{s}" in r})
        chosen = next((s for s in candidates if all(s in r["passes"] for r in members if f"excess_{s}" in r)),
                      candidates[-1])
        slow = [r for r in members if r["counties"] > LARGE_ROSTER and r.get(f"seconds_{chosen}", 0) > SLOW_SECONDS]
        if slow and chosen > 2000:
            chosen = 2000
        residual = max(r.get(f"excess_{chosen}", float("nan")) / r["cvar_el"] for r in members)
        bands[band] = {"s_ref": int(chosen), "storms": len(members), "all_pass": all(chosen in r["passes"]
                                                                                   for r in members),
                       "largest_relative_excess": float(residual)}
    return bands


def project(pilot_dir):
    """Per-replication seconds from the pilot's runtime records, by layout and cell."""
    seconds = {}
    for path in sorted(Path(pilot_dir).glob("runs/*/*/*/runtime.json")):
        layout, cell = path.parts[-4], path.parts[-3]
        record = json.loads(path.read_text())
        total = record.get("seconds", {}).get("total") or sum(record.get("seconds", {}).values())
        seconds.setdefault((layout, cell), []).append(float(total))
    return {f"{layout}/{cell}": {"replications": len(v), "mean_seconds": float(np.mean(v)),
                                 "max_seconds": float(np.max(v))} for (layout, cell), v in seconds.items()}


# ---------------------------------------------------------------------------------------------------------------
# The Gen-DFL pilot (Day 4)
# ---------------------------------------------------------------------------------------------------------------

GENDFL_CELL = "B0"
GENDFL_REPLICATIONS = 3
GENDFL_BETAS = (0.1, 1.0, 10.0)
PILOT_FLEETS = ("primary", "fleet_50pct", "fleet_100pct")  # the 25%, 50% and 100% fleets
QUARTER, HALF, FULL = PILOT_FLEETS
HOLDOUT_FLEETS = (HALF, FULL)  # the stop rule's "at the 50% or 100% fleet"
GRADIENT_SHARE = 0.25  # the stop rule's gradient threshold, also the 25% decision's
FIT_LIMIT_SECONDS = 300.0  # "one fit takes at most 5 minutes"
IMPROVED_IN = 2  # "in at least 2 of 3 replications at one and the same fleet"
G1_IMPROVEMENT = 0.01  # G1: best holdout task loss at least 1% below its start
PROBE_LOSSES = ("g2s", "g2r", "g2s_alpha_1")
ARM_ORDER = ("g0", "g0_80", "g2s", "g2r", "g1", "g0q", "g2p", "quantile_fleet")  # simulation_run.ARMS["fixed"]
FINETUNED_ARMS = ("g1", "g2s", "g2r", "g2p")
PERFECT_PROXY_ARMS = ("g0q", "g2p")
S_GEN_FULL, S_GEN_STEP_4 = 500, 250
STEP_2_S_REF = 1000
HARNESS_REPLICATIONS = {"B0": 30, "TC": 20, "F+": 20, "I0": 20}
NONBASE_STEP_6 = 12
TRIGGER_HOURS = 6.0
WORKERS = 4
SHRINK_ORDER = ("2", "4", "6a", "6b", "6c", "6d", "6e", "6f")
STEP_TEXT = {"2": "S_ref = 1,000 for every roster", "4": "S_gen = 250", "6a": "drop G2-s at the 25% fleet",
             "6b": "drop cell F+", "6c": "drop the perfect-proxy pair (G0q, G2-p)", "6d": "drop G2-r",
             "6e": "R = 12 in the remaining non-base fixed-layout cells", "6f": "drop G1"}
SAA_RECORD = SIMULATION_RESULTS / "pilot_rolling.json"
CURVE_FIELDS = ("pilot", "replication", "arm", "setting", "beta", "season", "fit", "step", "training_loss",
                "holdout_loss", "nll", "gradient_norm", "pool_size")
PROBE_FIELDS = ("replication", "setting", "season", "storm_id", "counties", "fleet", "single_county", "zero_fleet",
                "pool_size", *PROBE_LOSSES, *(f"{name}_counted" for name in PROBE_LOSSES),
                *(f"{name}_loss" for name in PROBE_LOSSES))
FIT_FIELDS = ("start_holdout", "best_holdout", "best_step", "improved", "relative_improvement", "updates",
              "training_storms", "holdout_storms", "zero_fleet_training", "zero_fleet_holdout", "target_only_pools",
              "lp_solves", "lp_seconds")
COMPONENT_FITS = {"g0": "g0_fit", "g0_80": "start", "g0q": "mleq", "quantile_fleet": "quantile"}


# --- The decisions (pure functions of the pilot's fits and probe rows) --------------------------------------------

def frozen_beta(fits, arm, fleets):
    """The plan's frozen beta: the one with the lowest mean holdout loss over the arm's fleets, the mean taken over
    those fleets and the pilot's replications of each fit's best holdout loss (the loss of the iterate it keeps).
    Exact ties go to the smaller beta. Returns (beta or None, {beta: mean or None})."""
    means = {}
    for beta in sorted({fit["beta"] for fit in fits if fit["arm"] == arm}):
        values = [fit["best_holdout"] for fit in fits if fit["arm"] == arm and fit["beta"] == beta
                  and fit["setting"] in fleets and fit.get("best_holdout") is not None]
        means[beta] = float(np.mean(values)) if values else None
    defined = [beta for beta, mean in means.items() if mean is not None]
    return (min(defined, key=lambda beta: (means[beta], beta)) if defined else None), means


def gradient_shares(rows, name):
    """Per setting, pooled over the probe rows given (every pilot replication's training storms): the storms and how
    many have an exactly zero or a nonzero gradient norm of loss ``name`` at initialization, single-county rosters
    counted as zero (the probe's "_counted" values), with both shares."""
    out = {}
    for setting in dict.fromkeys(row["setting"] for row in rows):
        values = [float(row[f"{name}_counted"]) for row in rows if row["setting"] == setting]
        zero = int(sum(value == 0.0 for value in values))
        out[setting] = {"storms": len(values), "zero": zero, "nonzero": len(values) - zero,
                        "zero_share": zero / len(values), "nonzero_share": (len(values) - zero) / len(values)}
    return out


def gradient_passes(shares, setting, threshold=GRADIENT_SHARE):
    """The gradient is nonzero for at least ``threshold`` of the training storms at ``setting``."""
    entry = shares.get(setting) or {}
    return bool(entry.get("storms")) and entry["nonzero_share"] >= threshold


def probe_decision(g2s_shares):
    """G2-s at the 25% fleet is fitted in every fixed-layout cell when its gradient (at alpha = 0.1) is nonzero for at
    least 25% of the training storms at that fleet, pooled over the pilot's replications."""
    entry = g2s_shares.get(QUARTER) or {}
    return {"nonzero_share": entry.get("nonzero_share"), "storms": entry.get("storms"), "threshold": GRADIENT_SHARE,
            "fitted": gradient_passes(g2s_shares, QUARTER)}


def improved(fit):
    """The best holdout loss lies below its starting value."""
    start, best = fit.get("start_holdout"), fit.get("best_holdout")
    return start is not None and best is not None and best < start


def improved_by(share):
    """The best holdout loss lies at least ``share`` (relative) below its starting value."""
    def criterion(fit):
        start, best = fit.get("start_holdout"), fit.get("best_holdout")
        return start is not None and best is not None and start > 0 and start - best >= share * start
    return criterion


def holdout_counts(fits, arm, beta, fleets, criterion):
    """Per fleet: how many replications have a fit of ``arm`` at ``beta`` and how many of them meet ``criterion``."""
    counts = {}
    for fleet in fleets:
        chosen = [fit for fit in fits if fit["arm"] == arm and fit["beta"] == beta and fit["setting"] == fleet]
        counts[fleet] = {"replications": len(chosen), "met": int(sum(bool(criterion(fit)) for fit in chosen))}
    return counts


def same_fleet(counts, required=IMPROVED_IN):
    """The plan's reading of "in at least 2 of 3 replications at the 50% or 100% fleet": at least ``required``
    replications at one and the same fleet; counts are never added across fleets."""
    return any(entry["met"] >= required for entry in counts.values())


def stop_rule(fits, shares, frozen, g2s_fleets):
    """Each arm's stop-rule outcome at its frozen beta, as the plan states it.

    G2-s proceeds only if its gradient at initialization is nonzero for at least 25% of training storms at the 100%
    fleet (pooled over the pilot's replications), one fit takes at most 5 minutes (every G2-s fit at its frozen beta
    and at the fleets it will run at, ``g2s_fleets``; fine-tuning seconds without the shared decision problems), and
    its best holdout loss is below its start in at least 2 of the replications at one and the same fleet, 50% or
    100%. G2-r: the same, with its gradient checked at the 25% fleet as well (fit times at all three fleets). G1: its
    best holdout task loss at least 1% below its start in at least 2 replications at one and the same fleet."""
    out = {}
    for arm, gradient_fleets, timed in (("g2s", (FULL,), tuple(g2s_fleets)), ("g2r", (FULL, QUARTER), PILOT_FLEETS)):
        beta = frozen.get(arm)
        gradient = {fleet: {"nonzero_share": (shares[arm].get(fleet) or {}).get("nonzero_share"),
                            "passes": gradient_passes(shares[arm], fleet)} for fleet in gradient_fleets}
        seconds = [fit["fit_seconds"] for fit in fits if fit["arm"] == arm and fit["beta"] == beta
                   and fit["setting"] in timed and fit.get("fit_seconds") is not None]
        timing = {"fleets": list(timed), "fits": len(seconds), "max_seconds": max(seconds) if seconds else None,
                  "limit_seconds": FIT_LIMIT_SECONDS, "passes": bool(seconds) and max(seconds) <= FIT_LIMIT_SECONDS}
        counts = holdout_counts(fits, arm, beta, HOLDOUT_FLEETS, improved)
        out[arm] = {"beta": beta, "gradient": gradient, "fit_time": timing,
                    "holdout": {"rule": "best holdout loss below its start in at least 2 replications at one and the "
                                        "same fleet (50% or 100%)", "counts": counts, "passes": same_fleet(counts)},
                    "proceeds": (all(entry["passes"] for entry in gradient.values()) and timing["passes"]
                                 and same_fleet(counts))}
    beta = frozen.get("g1")
    counts = holdout_counts(fits, "g1", beta, HOLDOUT_FLEETS, improved_by(G1_IMPROVEMENT))
    seconds = [fit["fit_seconds"] for fit in fits if fit["arm"] == "g1" and fit["beta"] == beta
               and fit.get("fit_seconds") is not None]
    out["g1"] = {"beta": beta, "fit_time": {"max_seconds": max(seconds) if seconds else None, "informational": True},
                 "holdout": {"rule": "best holdout task loss at least 1% below its start in at least 2 replications "
                                     "at one and the same fleet (50% or 100%)", "counts": counts,
                             "passes": same_fleet(counts)},
                 "proceeds": same_fleet(counts)}
    return out


def prediction_7(shares):
    """Prediction 7, a pilot measurement (gradients at initialization, single-county rosters counted as zero at every
    fleet, pooled over the pilot's training storms): (1) G2-s's gradient is nonzero for at least 25% of training
    storms at the 25% fleet, so G2-s is fitted there; (2) the share of training storms whose G2-s gradient is exactly
    zero is larger at the 25% fleet than at the 100% fleet; (3) G2-r's gradient is nonzero for more than half of the
    training storms at every fleet. Confirmed if all three hold; contradicted if (1) or (3) fails or the zero share is
    smaller at 25% than at 100%; otherwise (equal zero shares) unresolved."""
    g2s, g2r = shares["g2s"], shares["g2r"]
    first = gradient_passes(g2s, QUARTER)
    zero_25, zero_100 = ((g2s.get(fleet) or {}).get("zero_share") for fleet in (QUARTER, FULL))
    second = zero_25 is not None and zero_100 is not None and zero_25 > zero_100
    majority = {fleet: (g2r.get(fleet) or {}).get("nonzero_share") for fleet in PILOT_FLEETS}
    third = all(share is not None and share > 0.5 for share in majority.values())
    if first and second and third:
        outcome = "confirmed"
    elif not first or not third or (zero_25 is not None and zero_100 is not None and zero_25 < zero_100):
        outcome = "contradicted"
    else:
        outcome = "unresolved"
    return {"status": "a pilot measurement, not a simulated result",
            "clauses": {"g2s_nonzero_at_25pct": {"nonzero_share": (g2s.get(QUARTER) or {}).get("nonzero_share"),
                                                 "holds": first},
                        "g2s_zero_share_larger_at_25pct_than_100pct": {"zero_share_25pct": zero_25,
                                                                       "zero_share_100pct": zero_100,
                                                                       "holds": second},
                        "g2r_nonzero_for_most_storms_at_every_fleet": {"nonzero_shares": majority, "holds": third}},
            "outcome": outcome}


# --- The cost model and the projection ------------------------------------------------------------------------------

def arm_components(arm, fleet):
    """The shared pieces an arm needs at a fleet; each is built once per replication, by the first arm that needs
    it: G0's fit, the 80% start, the out-of-season forecasts, the scenario proxies, each fleet's decision problems
    (scenario targets, true-law targets or G1's outcomes), G0q's fit with the true-law draws, quantile_fleet's fits."""
    return {"g0": ("g0_fit",), "g0_80": ("start",),
            "g2s": ("start", "forecasts", "proxies", f"problems:scenario:{fleet}"),
            "g2r": ("start", "forecasts", "proxies", f"problems:scenario:{fleet}"),
            "g1": ("start", "forecasts", f"problems:task:{fleet}"),
            "g0q": ("mleq", "true_draws"),
            "g2p": ("mleq", "true_draws", "forecasts", f"problems:true:{fleet}"),
            "quantile_fleet": ("quantile",)}[arm]


def component_key(record):
    """The shared piece a timing record (simulation_run.timing_records) measures; None for plans, fine-tuning and call
    totals."""
    kind = record["kind"]
    if kind == "problems":
        return f"problems:{record['fit']}:{record['setting']}"
    if kind == "fit":
        return COMPONENT_FITS.get(record.get("fit"))
    return {"forecasts": "forecasts", "proxy": "proxies", "true_draws": "true_draws"}.get(kind)


def replication_seconds(costs, plan, s_gen_ratio=1.0):
    """One replication's extra-arm seconds under a cell plan {arm: fleets}: each planned (arm, fleet) call's own
    seconds (``costs["own"]["arm@fleet"]``, its generator plans ``costs["plan"]`` scaled by ``s_gen_ratio``) plus every
    shared piece the plan needs, once (``costs["components"]``). Returns (seconds, {arm: seconds, with each shared
    piece attributed to the first arm that needs it in the harness's call order: fleets 25%, 50%, 100%, and the arms
    in run order within each}, the (arm, fleet) calls without a measurement)."""
    total, by_arm, missing, seen = 0.0, {}, [], set()
    for fleet in PILOT_FLEETS:
        for arm in ARM_ORDER:
            if fleet not in plan.get(arm, ()):
                continue
            key = f"{arm}@{fleet}"
            if key not in costs["own"]:
                missing.append(key)
                continue
            plans = costs["plan"].get(key, 0.0)
            seconds = costs["own"][key] - plans + plans * s_gen_ratio
            for component in arm_components(arm, fleet):
                if component not in seen:
                    seen.add(component)
                    seconds += costs["components"].get(component, 0.0)
            by_arm[arm] = by_arm.get(arm, 0.0) + seconds
            total += seconds
    return total, by_arm, missing


def apply_step(step, state):
    """The state after one shrinkage step of the fixed-layout harness, and whether the step changed anything."""
    state = copy.deepcopy(state)
    if step == "2":
        target = {"small": STEP_2_S_REF, "large": STEP_2_S_REF}
        changed, state["s_ref"] = state["s_ref"] != target, target
    elif step == "4":
        changed, state["s_gen"] = state["s_gen"] != S_GEN_STEP_4, S_GEN_STEP_4
    elif step == "6a":
        changed, state["g2s_25"] = bool(state["g2s_25"]), False
    elif step == "6b":
        changed = state["cells"].pop("F+", None) is not None
    elif step in ("6c", "6d", "6f"):
        dropped = {"6c": PERFECT_PROXY_ARMS, "6d": ("g2r",), "6f": ("g1",)}[step]
        changed = any(arm in state["arms"] for arm in dropped)
        state["arms"] = [arm for arm in state["arms"] if arm not in dropped]
    elif step == "6e":
        changed = any(count > NONBASE_STEP_6 for cell, count in state["cells"].items() if cell != "B0")
        state["cells"] = {cell: (count if cell == "B0" else min(count, NONBASE_STEP_6))
                          for cell, count in state["cells"].items()}
    else:
        raise ValueError(f"Unknown shrinkage step {step!r}")
    return state, changed


def shrink(hours, state, trigger=TRIGGER_HOURS):
    """The plan's per-harness rule for the fixed layout: steps 2 and 4, then step 6's drops in order (G2-s at 25%, F+,
    the perfect-proxy pair, G2-r, R = 12 in the non-base cells, G1), each applied only while the projection
    ``hours(state)`` exceeds ``trigger``; a step that would change nothing is passed over. Returns (stages, applied)."""
    stages, applied = [{"step": None, "hours": hours(state), "state": state}], []
    for step in SHRINK_ORDER:
        if stages[-1]["hours"] <= trigger:
            break
        new, changed = apply_step(step, stages[-1]["state"])
        if changed:
            applied.append(step)
            stages.append({"step": step, "text": STEP_TEXT[step], "hours": hours(new), "state": new})
    return stages, applied


def saa_ratio(storms, counties, source, target, limit=sr.S_REF_LIMIT):
    """The SAA check's measured ratio of reference-planning seconds at S = target to S = source, over its storms in the
    roster's size band (at most ``limit`` counties, or more)."""
    if source == target:
        return 1.0
    small = counties <= limit
    members = [storm for storm in storms or () if (storm["counties"] <= limit) == small
               and storm.get(f"seconds_{source}") is not None and storm.get(f"seconds_{target}") is not None]
    if not members:
        raise ValueError(f"The SAA check timed no {'small' if small else 'large'} roster at S = {source} and {target}")
    return sum(storm[f"seconds_{target}"] for storm in members) / sum(storm[f"seconds_{source}"] for storm in members)


def measured_overhead(records, s_ref, saa_storms, limit=sr.S_REF_LIMIT):
    """Per measured fixed-layout replication (its runtime.json): every stage but the extra arms (layout, labels, the
    pipeline, sampling, references, scoring, storm tails, writing), with its references re-timed at ``s_ref``
    ({"small", "large"}) by the SAA check's ratios. Returns (mean, maximum, per-replication rows)."""
    rows = []
    for record in records:
        seconds, planning = record["seconds"], record["planning"]
        measured = sum(item["references"] for item in planning)
        rest = seconds["total"] - seconds.get("extra_arms", 0.0) - measured
        references = sum(item["references"] * saa_ratio(saa_storms, item["counties"], item["s_ref"],
                                                        s_ref["small"] if item["counties"] <= limit else s_ref["large"],
                                                        limit) for item in planning)
        rows.append({"rest": rest, "references_measured": measured, "references": references,
                     "total": rest + references})
    totals = [row["total"] for row in rows]
    return float(np.mean(totals)), float(np.max(totals)), rows


def frozen_costs(result, frozen, betas):
    """One pilot replication's costs at the frozen betas: each (arm, fleet) call's own and plan seconds (the
    fine-tuned arms' at their frozen beta, G2-p's at G2-s's, the smallest beta where none was frozen) and its shared
    pieces."""
    own, plans = {}, {}
    for call in result["calls"]:
        arm = call["arm"]
        if call["tag"] or call["outcome"] != "plans" or arm not in ARM_ORDER:
            continue
        if arm in FINETUNED_ARMS:
            beta = frozen.get("g2s" if arm == "g2p" else arm)
            if call["beta"] != (beta if beta is not None else min(betas)):
                continue
        own[f"{arm}@{call['setting']}"] = call["own_seconds"]
        plans[f"{arm}@{call['setting']}"] = call["plan_seconds"]
    return {"own": own, "plan": plans, "components": dict(result["components"])}


def s_gen_ratio(results):
    """Generator planning seconds at S_gen = 250 over those at 500, from G0's plans timed both ways."""
    def total(tag):
        return sum(call["plan_seconds"] for result in results for call in result["calls"]
                   if call["arm"] == "g0" and call["tag"] == tag and call["outcome"] == "plans")
    full = total("")
    return total("s_gen_250") / full if full > 0 else None


def projection(costs, overhead_of, ratio, cells_by_name, arms, g2s_25, s_ref_baseline, replications=None,
               trigger=TRIGGER_HOURS, workers=WORKERS):
    """The fixed-layout harness's projected wall time on ``workers`` workers: per cell, the measured replication's
    stages but the arms (``overhead_of(s_ref)``) plus the pilot's mean extra-arm seconds under the cell's plan (the
    harness's own arm_fleets: the perfect-proxy pair only in B0, TC and F+), times the cell's replications (B0 30, TC,
    F+ and I0 20), over the workers; then the shrinkage it triggers (``shrink``)."""
    from . import simulation_run as run

    def plan_of(state, name):
        return {arm: fleets for arm in state["arms"]
                if (fleets := run.cell_arm_fleets(arm, cells_by_name[name], state["g2s_25"]))}

    def unit(state, name, reduce=np.mean):
        scale = ratio if state["s_gen"] == S_GEN_STEP_4 else 1.0
        return overhead_of(state["s_ref"]) + float(reduce([replication_seconds(c, plan_of(state, name), scale)[0]
                                                           for c in costs]))

    def hours(state):
        return sum(count * unit(state, name) for name, count in state["cells"].items()) / workers / 3600.0

    start = {"s_ref": dict(s_ref_baseline), "s_gen": S_GEN_FULL, "g2s_25": bool(g2s_25) and "g2s" in arms,
             "cells": dict(replications or HARNESS_REPLICATIONS), "arms": [arm for arm in ARM_ORDER if arm in arms]}
    stages, applied = shrink(hours, start, trigger)
    final = stages[-1]["state"]
    missing = sorted({key for c in costs for name in final["cells"]
                      for key in replication_seconds(c, plan_of(final, name))[2]})
    return {"workers": workers, "trigger_hours": trigger,
            "unit_seconds": {name: unit(start, name) for name in start["cells"]},
            "unit_seconds_final": {name: unit(final, name) for name in final["cells"]},
            "stages": stages, "steps_applied": applied, "hours": stages[-1]["hours"], "final": final,
            "slowest_seconds": max(unit(final, name, np.max) for name in final["cells"]),
            "missing_measurements": missing}


def launch_command(final, frozen, applied, record_path, slowest):
    """The fixed-layout harness's first chunk as the pilot's decisions and shrinkage set it (later chunks repeat it)."""
    arms = final["arms"]
    betas = ",".join(f"{arm}={frozen[arm]:g}" for arm in ("g1", "g2s", "g2r")
                     if frozen.get(arm) is not None and (arm in arms or (arm == "g2s" and "g2p" in arms)))
    steps = [step for step in ("2", "4") if step in applied]
    steps += ["6"] if any(step.startswith("6") for step in applied) else []
    parts = ["python -m storm_join.simulation_run --layout fixed", f"--cells {','.join(final['cells'])}",
             f"--arms {','.join(arms)}", f"--betas {betas}", *(["--g2s-25"] if final["g2s_25"] else []),
             f"--s-ref-small {final['s_ref']['small']} --s-ref-large {final['s_ref']['large']}",
             *([f"--shrinkage-steps {','.join(steps)}"] if steps else []),
             *([f"--nonbase-replications {NONBASE_STEP_6}"] if "6e" in applied else []),
             f"--pilot-record {record_path}", f"--slowest {math.ceil(slowest)}" if slowest else "--slowest SECONDS",
             "--workers 4 --resume"]
    return " ".join(parts)


def gendfl_record(results, betas, cells_by_name, measured=None, saa=None, provenance=None, record_path="RECORD"):
    """The Gen-DFL pilot's decision record from its finished replications (``gendfl_replication``): the frozen beta per
    arm, the probe's pooled shares and the decision on G2-s at the 25% fleet, the stop rule, prediction 7, every arm's
    per-replication unit cost at its frozen beta and, given measured fixed-layout replications (their runtime.json
    records) and the SAA check (pilot_rolling.json's "saa_check"), the projected harness and its shrinkage."""
    fits = [fit for result in results for fit in result["fits"]]
    probe_rows = [row for result in results for row in result["probe"]]
    shares = {name: gradient_shares(probe_rows, name) for name in PROBE_LOSSES}
    decision = probe_decision(shares["g2s"])
    g2s_fleets = ((QUARTER,) if decision["fitted"] else ()) + HOLDOUT_FLEETS
    frozen, means = {}, {}
    for arm, fleets in (("g1", PILOT_FLEETS), ("g2s", g2s_fleets), ("g2r", PILOT_FLEETS)):
        frozen[arm], means[arm] = frozen_beta(fits, arm, fleets)
    frozen["g2p"] = frozen["g2s"]
    rule = stop_rule(fits, shares, frozen, g2s_fleets)
    arms = [arm for arm in ARM_ORDER if rule.get(arm, {}).get("proceeds", True)]
    costs = [frozen_costs(result, frozen, betas) for result in results]
    full_plan = {arm: [fleet for fleet in PILOT_FLEETS
                       if arm not in PERFECT_PROXY_ARMS or fleet != QUARTER]
                 for arm in ARM_ORDER}
    full_plan["g2s"] = list(g2s_fleets)
    attributed = [replication_seconds(c, full_plan)[1] for c in costs]
    unit_costs = {arm: {"own_seconds": {fleet: float(np.mean([c["own"][f"{arm}@{fleet}"] for c in costs
                                                              if f"{arm}@{fleet}" in c["own"]]))
                                        for fleet in full_plan[arm]
                                        if any(f"{arm}@{fleet}" in c["own"] for c in costs)},
                        "seconds_per_replication": float(np.mean([a.get(arm, 0.0) for a in attributed])),
                        "per_replication": [a.get(arm) for a in attributed]}
                  for arm in ARM_ORDER}
    ratio = s_gen_ratio(results)
    record = {
        "kind": "gendfl_pilot", "pilot": True, "complete": True, "layout": "fixed", "cell": GENDFL_CELL,
        "seed_root": sm.PILOT_SEED, "replications": len(results), "beta_grid": list(betas),
        "g2p_betas": "every beta of G2-s's grid, in the same pass; G2-p's frozen beta is G2-s's",
        "provenance": provenance or {},
        "frozen_betas": frozen,
        "beta_choice": {"rule": "the beta with the lowest mean best holdout loss over the arm's fleets and the "
                                "pilot's replications; exact ties go to the smaller beta",
                        "fleets": {"g1": list(PILOT_FLEETS), "g2s": list(g2s_fleets), "g2r": list(PILOT_FLEETS)},
                        "mean_best_holdout": means},
        "probe": {"pooled": shares,
                  "zero_shares": {name: {fleet: entry["zero_share"] for fleet, entry in pooled.items()}
                                  for name, pooled in shares.items()},
                  "g2s_25pct": decision},
        "stop_rule": rule, "arms_after_stop_rule": arms, "prediction_7": prediction_7(shares),
        "unit_costs": {"arms": unit_costs, "components_mean": {
            key: float(np.mean([c["components"].get(key, 0.0) for c in costs]))
            for key in sorted({key for c in costs for key in c["components"]})},
            "attribution": "each shared piece goes to the first arm that needs it in the harness's call order (fleets "
                           "25%, 50%, 100%; arms g0, g0_80, g2s, g2r, g1, g0q, g2p, quantile_fleet), under the full "
                           "B0 plan (G2-s at 25% only if the probe passed)",
            "s_gen_250_ratio": ratio},
        "fits": fits,
        "calls": [call for result in results for call in result["calls"]],
        "errors": [error for result in results for error in result["errors"]],
    }
    if not measured:
        record["projection"] = {"computed": False, "reason": "no measured fixed-layout replication (--measured)"}
        return record
    bands = (saa or {}).get("bands") or {}
    if "small" in bands and "large" in bands:
        baseline = {"small": int(bands["small"]["s_ref"]), "large": int(bands["large"]["s_ref"])}
    else:
        used = measured[0]["planning"]
        baseline = {"small": max((i["s_ref"] for i in used if i["counties"] <= sr.S_REF_LIMIT), default=1000),
                    "large": max((i["s_ref"] for i in used if i["counties"] > sr.S_REF_LIMIT), default=1000)}
    storms = (saa or {}).get("storms")
    result = projection(costs, lambda s_ref: measured_overhead(measured, s_ref, storms)[0],
                        ratio if ratio is not None else 1.0, cells_by_name, arms, decision["fitted"], baseline)
    final, applied = result["final"], result["steps_applied"]
    record["projection"] = {
        "computed": True, **result, "s_ref_baseline": baseline,
        "overhead_seconds": {"baseline": measured_overhead(measured, baseline, storms)[2],
                             "step_2": measured_overhead(measured, {"small": STEP_2_S_REF, "large": STEP_2_S_REF},
                                                         storms)[2]},
        "model": "per cell and replication: the measured fixed-layout replication's stages but the arms, references "
                 "re-timed by the SAA check's ratios at the stage's S_ref, plus the pilot's mean extra-arm seconds at "
                 "the frozen betas under the cell's arm plan (generator plans scaled by the measured S_gen ratio "
                 "under step 4); wall time = the summed seconds over 4 workers",
        "steps": sorted({int(step[0]) for step in applied}),
        "step_6": [step for step in applied if step.startswith("6")]}
    record["launch"] = {"command": launch_command(final, frozen, applied, record_path, result["slowest_seconds"]),
                        "final": final}
    return record


# --- Running the pilot --------------------------------------------------------------------------------------------

def gendfl_replication(cell, replication, work_dir, source, betas, log=print, arm_settings=None):
    """One pilot replication: built exactly as simulation_run.run_replication builds it (prepare_replication,
    arm_context, the same hook and instrumentation), then at each of the 25%, 50% and 100% fleets: G0 (and its plans
    again at S_gen = 250, for the step-4 ratio), G0-80, the gradient probe, G2-s, G2-r and G1 at every beta, G0q and
    G2-p at every beta (50% and 100% only) and quantile_fleet. Returns its fits, calls, training curves, probe rows,
    timing records, shared-piece seconds and errors (JSON-ready)."""
    from . import simulation_generator as sg, simulation_run as run

    root = sm.PILOT_SEED
    watch = run.Stopwatch()
    folder = Path(work_dir) / "runs" / cell.layout / cell.name / str(replication)
    prepared = run.prepare_replication(cell, replication, root, folder, source, watch=watch)
    every = {arm: PILOT_FLEETS for arm in run.FIXED_ARMS}
    context = run.arm_context(cell, prepared.simulated, prepared.table, prepared.features, root, replication, every,
                              **(arm_settings or {}))
    inputs = run.ArmInputs(run.storm_generators(prepared.simulated, root, replication), run.S_GEN, context, None)
    if len(prepared.groups) != 1:
        raise ValueError("The fixed layout scores one test season")
    (block, items), = prepared.groups
    season = int(block.rows[0]["season"])
    selections = prepared.summary["selections"][str(season)]
    out = {"replication": replication, "season": season, "fits": [], "calls": [], "curves": [], "probe": [],
           "timing": [], "errors": [], "prepare_seconds": dict(watch.seconds)}
    run._FITTED.clear()

    def record(setting, arm, beta, tag, result):
        timing = result.get("timing", [])
        out["timing"].extend({**entry, "replication": replication, "beta": beta, "tag": tag} for entry in timing)
        shared = sum(entry["seconds"] for entry in timing if component_key(entry) is not None)
        plans = sum(entry["seconds"] for entry in timing if entry["kind"] == "plan")
        finetune = sum(entry["seconds"] for entry in timing if entry["kind"] == "finetune")
        problems = sum(entry["seconds"] for entry in timing if entry["kind"] == "problems")
        outcome = "error" if "error" in result else "skipped" if "skipped" in result else "plans"
        out["calls"].append({"replication": replication, "arm": arm, "setting": setting, "beta": beta, "tag": tag,
                             "outcome": outcome, "seconds": result["seconds"],
                             "own_seconds": result["seconds"] - shared, "plan_seconds": plans, "shared_seconds": shared,
                             "plan_scenarios": sorted({entry["scenarios"] for entry in timing
                                                       if entry["kind"] == "plan"})})
        log(f"replication {replication} {setting} {arm}" + (f" beta {beta:g}" if beta is not None else "")
            + (f" ({tag})" if tag else "") + f": {outcome} in {result['seconds']:.1f} s", flush=True)
        if outcome == "error":
            out["errors"].append({"replication": replication, "arm": arm, "setting": setting, "beta": beta,
                                  "tag": tag, "error": result["error"], "traceback": result.get("traceback")})
            log(result.get("traceback", result["error"]), flush=True)
            return
        for fit in result.get("fits", ()):
            if "updates" in fit:  # a fine-tuning
                out["fits"].append({"replication": replication, "arm": arm, "setting": setting, "beta": beta,
                                    **{key: fit.get(key) for key in FIT_FIELDS}, "fit_seconds": finetune,
                                    "problems_seconds": problems, "plan_seconds": plans,
                                    "call_seconds": result["seconds"]})
        out["curves"].extend({"pilot": 1, "replication": replication, "arm": arm, "setting": setting, "beta": beta,
                              **row} for row in result.get("training", ()))

    def call(item, arm, beta=None, s_gen=None, tag=""):
        chosen = {} if beta is None else ({"g2s": beta, "g2p": beta} if arm == "g2p" else {arm: beta})
        result = run.extra_arms(block, item.setting, item.budgets, selections, [arm],
                                replace(inputs, betas=chosen, s_gen=s_gen or inputs.s_gen))[arm]
        record(item.setting.name, arm, beta, tag, result)

    for item in items:
        name = item.setting.name
        call(item, "g0")
        call(item, "g0", s_gen=S_GEN_STEP_4, tag="s_gen_250")
        call(item, "g0_80")
        events, began = [], time.perf_counter()
        try:
            with run.instrumented(events):
                probe = sg.gradient_probe(context, block, item.setting, selections)
        except Exception as error:  # noqa: BLE001 - recorded, and the pilot carries on
            probe = {"rows": []}
            result = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(limit=5)}
        else:
            result = {}
        seconds = time.perf_counter() - began
        record(name, "probe", None, "", {**result, "seconds": seconds,
                                         "timing": run.timing_records("probe", season, name, result, events, seconds)})
        out["probe"].extend({"replication": replication, **row} for row in probe["rows"])
        for beta in betas:
            for arm in ("g2s", "g2r", "g1"):
                call(item, arm, beta)
        if name in HOLDOUT_FLEETS:
            call(item, "g0q")
            for beta in betas:
                call(item, "g2p", beta)
        call(item, "quantile_fleet")
    run._FITTED.clear()
    out["components"] = {}
    for entry in out["timing"]:
        key = component_key(entry)
        if key is not None:
            out["components"][key] = out["components"].get(key, 0.0) + entry["seconds"]
    return out


def write_rows(path, fields, rows):
    from . import simulation_run as run

    run.write_gzip_csv(path, fields, rows)


def run_gendfl(work_dir, replications=GENDFL_REPLICATIONS, betas=GENDFL_BETAS, calibration=None, measured=None,
               saa_record=SAA_RECORD, max_new=None, output=None, curves=None, log=print):
    """The Gen-DFL pilot: replications 0..R-1 of the fixed-layout B0 cell on the pilot root (``gendfl_replication``),
    each kept in WORK_DIR/gendfl/ once finished (a rerun resumes, refusing files made under other settings or code),
    then the decision record (``gendfl_record``), the training curves (flagged as pilot) and the probe rows. With
    ``max_new`` it stops after that many new replications. Returns the record, or None while replications remain."""
    import torch

    from . import simulation_generator  # noqa: F401 - loads the remaining native libraries before the limits
    from . import simulation_run as run

    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)  # one CPU: every loaded BLAS and OpenMP pool at one thread
    except ImportError:
        pass
    torch.set_num_threads(1)
    work_dir = Path(work_dir).resolve()
    run.guard_output(work_dir, pilot=True)
    calibration = Path(calibration or run.CALIBRATION).resolve()
    cells_by_name = run.cells(calibration)["fixed"]
    cell = cells_by_name[GENDFL_CELL]
    source = run.load_source()
    run.check_source(source, json.loads(calibration.read_text()))
    betas = tuple(float(beta) for beta in betas)
    settings = {"cell": cell.name, "layout": cell.layout, "seed_root": sm.PILOT_SEED, "betas": list(betas),
                "code_sha256": run.code_sha256(), "calibration_sha256": regression.sha256(calibration),
                "plan_sha256": regression.sha256(run.PLAN)}
    folder = work_dir / "gendfl"
    folder.mkdir(parents=True, exist_ok=True)
    results, new = [], 0
    for replication in range(replications):
        path = folder / f"replication_{replication}.json"
        if path.exists():
            stored = json.loads(path.read_text())
            if stored.get("settings") != settings:
                differences = sorted(key for key in settings if stored.get("settings", {}).get(key) != settings[key])
                raise SystemExit(f"{path} was made under other settings ({', '.join(differences)}); remove it or "
                                 "use another WORK_DIR")
            log(f"replication {replication}: kept from {path}", flush=True)
            results.append(stored)
            continue
        if max_new is not None and new >= max_new:
            break
        result = gendfl_replication(cell, replication, work_dir, source, betas, log)
        result["settings"] = settings
        run.write_atomic(path, run.json_text(result))
        results.append(json.loads(path.read_text()))
        new += 1
    if len(results) < replications:
        log(f"{len(results)} of {replications} pilot replications finished; rerun the same command to continue",
            flush=True)
        return None
    output = Path(output) if output else work_dir / "pilot_gendfl.json"
    curves = Path(curves) if curves else work_dir / "gendfl_training_pilot.csv.gz"
    probe_path = curves.with_name("gendfl_probe_pilot.csv.gz")
    measured_records, measured_paths = [], []
    if measured:
        measured_paths = sorted(Path(measured).glob("runs/fixed/*/*/runtime.json"))
        if not measured_paths:
            raise SystemExit(f"No fixed-layout runtime.json under {measured}/runs/fixed")
        measured_records = [json.loads(path.read_text()) for path in measured_paths]
    saa = None
    if saa_record and Path(saa_record).exists():
        saa = json.loads(Path(saa_record).read_text()).get("saa_check")
    provenance = {**run.code_fields(allow_uncommitted=True), "plan_sha256": settings["plan_sha256"],
                  "calibration_sha256": settings["calibration_sha256"],
                  "measured_replications": [str(path) for path in measured_paths],
                  "saa_record": str(saa_record) if saa else None,
                  "saa_record_sha256": regression.sha256(saa_record) if saa else None,
                  "environment": run.recorded_environment(run.PACKAGES)}
    record = gendfl_record(results, betas, cells_by_name, measured_records, saa, provenance, run.display_path(output))
    record["outputs"] = {"curves": str(curves), "probe_rows": str(probe_path),
                         "replications": [str(folder / f"replication_{r}.json") for r in range(replications)]}
    write_rows(curves, CURVE_FIELDS, [row for result in results for row in result["curves"]])
    write_rows(probe_path, PROBE_FIELDS, [row for result in results for row in result["probe"]])
    run.write_atomic(output, run.json_text(record))
    log(f"wrote {output}, {curves} and {probe_path}", flush=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("saa", "project", "gendfl"))
    parser.add_argument("pilot_dir", type=Path,
                        help="saa, project: a pilot run's output folder; gendfl: the pilot's working folder")
    parser.add_argument("--calibration", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "simulation" / "calibration.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replications", type=int, default=GENDFL_REPLICATIONS, help="gendfl: pilot replications")
    parser.add_argument("--betas", default=",".join(f"{beta:g}" for beta in GENDFL_BETAS),
                        help="gendfl: the beta grid (default 0.1,1,10)")
    parser.add_argument("--measured", type=Path, default=None,
                        help="gendfl: a simulation_run output folder with a measured fixed-layout replication")
    parser.add_argument("--saa-record", type=Path, default=SAA_RECORD,
                        help="gendfl: the rolling pilot's record with the SAA check (S_ref bands and timings)")
    parser.add_argument("--max-new", type=int, default=None,
                        help="gendfl: run at most this many new replications, then stop (finished ones are kept)")
    parser.add_argument("--curves", type=Path, default=None,
                        help="gendfl: the training curves' CSV (default WORK_DIR/gendfl_training_pilot.csv.gz)")
    args = parser.parse_args(argv)
    if args.task == "gendfl":
        betas = [float(beta) for beta in args.betas.split(",") if beta.strip()]
        record = run_gendfl(args.pilot_dir, args.replications, betas, args.calibration, args.measured,
                            args.saa_record, args.max_new, args.output, args.curves)
        if record is not None:
            summary = {key: record[key] for key in ("frozen_betas", "arms_after_stop_rule")}
            summary["g2s_25pct"] = record["probe"]["g2s_25pct"]
            summary["stop_rule"] = {arm: outcome["proceeds"] for arm, outcome in record["stop_rule"].items()}
            summary["prediction_7"] = record["prediction_7"]["outcome"]
            projection_ = record["projection"]
            if projection_.get("computed"):
                summary["projection"] = {"stages": [(stage["step"], round(stage["hours"], 2))
                                                    for stage in projection_["stages"]],
                                         "steps": projection_["steps"], "step_6": projection_["step_6"]}
                summary["launch"] = record["launch"]["command"]
            print(json.dumps(summary, indent=2))
        return
    if args.task == "saa":
        rows, bands = run_saa(args.pilot_dir, args.calibration)
        payload = {"storms": rows, "bands": bands}
    else:
        payload = project(args.pilot_dir)
    text = json.dumps(payload, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
