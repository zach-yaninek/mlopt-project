"""Truth-planned references and population scoring for the simulation study (storm_join/simulation_plan.md,
"References" and "Metrics").

For each test storm, the declared mechanism's true conditional law is sampled forward. EL* is the expected-loss
plan from 10,000 true draws; CV* is the CVaR90 plan from S_ref true draws (the pipeline's CVaR LP with the tie
rule), replaced by EL* when EL* has the lower CVaR90 on 20,000 separate validation draws. Every plan is scored on
M = 20,000 fresh true draws shared by every plan and setting.
"""

import numpy as np

from .risk_allocation import cvar, mean_cvar_allocation, scenario_losses
from .rolling_evaluation import tie_broken
from .simulation_dispatch import fast_expected_loss_dispatch

ALPHA = 0.9
TAIL_LEVELS = (0.8, 0.9, 0.95)
S_REF_EL, VALIDATION_DRAWS, SCORING_DRAWS = 10_000, 20_000, 20_000
S_REF_SMALL, S_REF_LARGE, S_REF_LIMIT = 2000, 1000, 40
DENOMINATOR_FLOOR = 1e-9


def s_ref(counties, small=S_REF_SMALL, large=S_REF_LARGE, limit=S_REF_LIMIT):
    """CV*'s planning draws: 2,000 for rosters of at most 40 counties and 1,000 above (subject to the SAA check)."""
    return small if counties <= limit else large


def losses(plan, demand, setting):
    """Storm loss per draw: shortage * sum (d - y)^+ + idle * sum (y - d)^+ (rows of ``demand`` are draws)."""
    return scenario_losses(np.asarray(plan, dtype=float), demand, setting.shortage, setting.idle)


def expected_loss_plan(demand, fleet, setting):
    """The exact expected-loss plan on equally weighted joint draws, by the vectorized dispatch."""
    mass = np.full(len(demand), 1.0 / len(demand))
    return fast_expected_loss_dispatch([(demand[:, county], mass) for county in range(demand.shape[1])],
                                       budget=fleet, shortage=setting.shortage, idle=setting.idle)


def equal_cvar(values, alpha):
    return float(cvar(values, np.full(len(values), 1.0 / len(values)), alpha))


def reference_plans(planning, validation, fleet, setting, counties_s_ref):
    """EL*, CV*, the tie and validation-choice flags, and the S used.

    ``planning`` holds S_REF_EL true draws in crews (stream 2); CV* uses its first ``counties_s_ref`` rows.
    ``validation`` holds VALIDATION_DRAWS separate true draws (stream 3).
    """
    el = expected_loss_plan(planning, fleet, setting)
    sample = planning[:counties_s_ref]
    probabilities = np.full(len(sample), 1.0 / len(sample))
    result = mean_cvar_allocation(sample, probabilities, fleet, ALPHA, 1.0, setting.shortage, setting.idle)
    reference = expected_loss_plan(sample, fleet, setting)
    reference_value = cvar(losses(reference, sample, setting), probabilities, ALPHA)
    ties = []
    cv = np.asarray(tie_broken(result, reference, reference_value, ties), dtype=float)
    validation_el = equal_cvar(losses(el, validation, setting), ALPHA)
    validation_cv = equal_cvar(losses(cv, validation, setting), ALPHA)
    replaced = validation_el < validation_cv
    return {
        "EL*": el, "CV*": el.copy() if replaced else cv, "cv_tied": bool(ties[0]), "cv_replaced_by_el": bool(replaced),
        "s_ref": int(len(sample)), "lp_status": result.status, "lp_seconds": float(result.seconds),
    }


def score(plans, demand, fleet, setting, realized=None):
    """Per-plan population metrics on shared true draws, plus perfect foresight and the storm's scarcity.

    ``plans`` maps names to crew vectors; it must hold 'EL*' and 'CV*' for the paper's relative regret.
    ``realized`` is the table's own label in crews (scored counties), giving each plan's realized loss.
    """
    total = demand.sum(axis=1)
    oracle = setting.shortage * np.maximum(total - fleet, 0.0)
    out = {"__storm__": {
        "oracle_mean": float(oracle.mean()), "oracle_cvar_90": equal_cvar(oracle, 0.9),
        "p_demand_above_fleet": float((total > fleet).mean()),
        "expected_demand_over_fleet": float(total.mean() / fleet) if fleet > 0 else float("inf"),
        "expected_demand": float(total.mean()),
    }}
    loss_of = {name: losses(plan, demand, setting) for name, plan in plans.items()}
    reference_cv, reference_el = loss_of["CV*"], loss_of["EL*"]
    e_cv, e_el = float(reference_cv.mean()), float(reference_el.mean())
    for name, plan in plans.items():
        plan = np.asarray(plan, dtype=float)
        residual = demand - plan[None, :]
        storm_loss = loss_of[name]
        row = {
            "mean": float(storm_loss.mean()),
            **{f"cvar_{round(100 * level)}": equal_cvar(storm_loss, level) for level in TAIL_LEVELS},
            "shortage": float(np.maximum(residual, 0).sum(axis=1).mean()),
            "share_short": float((residual > 0).mean()),
            "any_short": float((residual > 0).any(axis=1).mean()),
            "idle": float(np.maximum(-residual, 0).sum(axis=1).mean()),
            "held_back": float(fleet - plan.sum()),
            "regret_cvar_90": equal_cvar(storm_loss - reference_cv, 0.9),
            "relative_regret_10": (equal_cvar(storm_loss - reference_cv, 0.9) / e_cv
                                   if e_cv > DENOMINATOR_FLOOR else float("nan")),
            "relative_regret_100": (float(storm_loss.mean()) - e_el) / e_el if e_el > DENOMINATOR_FLOOR else float("nan"),
        }
        if realized is not None:
            gap = np.asarray(realized, dtype=float) - plan  # every simulated county is scored
            row["realized_loss"] = float(setting.shortage * np.maximum(gap, 0).sum()
                                         + setting.idle * np.maximum(-gap, 0).sum())
        out[name] = row
    return out


def storm_tail(losses_by_storm, alpha):
    """The CVaR of the loss distribution pooled over storms (equal storm weights) and their draws, and the effective
    number of storms contributing to its tail (the inverse Herfindahl index of the storms' tail shares)."""
    values = np.concatenate(losses_by_storm)
    storms = len(losses_by_storm)
    owner = np.concatenate([np.full(len(v), s) for s, v in enumerate(losses_by_storm)])
    weights = np.concatenate([np.full(len(v), 1.0 / (storms * len(v))) for v in losses_by_storm])
    order = np.argsort(-values, kind="stable")
    cumulative = np.cumsum(weights[order])
    tail_mass = 1 - alpha
    take = np.minimum(weights[order], np.maximum(tail_mass - (cumulative - weights[order]), 0.0))
    share = np.bincount(owner[order], weights=take, minlength=storms) / tail_mass
    return float(cvar(values, weights, alpha)), float(1.0 / np.sum(share ** 2))
