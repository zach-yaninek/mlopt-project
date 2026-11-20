"""Truth-planned references and population scoring for the simulation study (storm_join/simulation_plan.md,
"References" and "Metrics").

For each test storm, the declared mechanism's true conditional law is sampled forward. EL* is the expected-loss
plan from 10,000 true draws; CV* is the CVaR90 plan from S_ref true draws (the pipeline's CVaR LP with the tie
rule), replaced by EL* when EL* has the lower CVaR90 on 20,000 separate validation draws. Every plan is scored on
M = 20,000 fresh true draws shared by every plan and setting. ``star_indices`` turns pooled sums into the plan's
population indices (P*_mean, P*_tail, P_PF and the CVaR ceiling).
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


def equal_cvars(values, levels):
    """risk_allocation.cvar of equally weighted values at each level, without sorting them.

    With equal probabilities the cumulative tail mass is the same in every order, so the VaR is the value at the rank
    cvar's sort would reach, found here by a partition; the rest of the arithmetic is cvar's, so the values are too.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Losses must be a nonempty finite vector, got shape {values.shape}")
    probabilities = np.full(len(values), 1.0 / len(values))
    probabilities = probabilities / probabilities.sum()
    tail_mass = np.cumsum(probabilities)
    out = {}
    for alpha in levels:
        if not 0 <= alpha < 1:
            raise ValueError(f"alpha must lie in [0, 1), got {alpha}")
        if alpha == 0:
            out[alpha] = float(probabilities @ values)
            continue
        position = len(values) - 1 - min(int(np.searchsorted(tail_mass, 1 - alpha)), len(values) - 1)
        var = np.partition(values, position)[position]
        out[alpha] = float(var + probabilities @ np.maximum(values - var, 0) / (1 - alpha))
    return out


def equal_cvar(values, alpha):
    return equal_cvars(values, (alpha,))[alpha]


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


def score(plans, demand, fleet, setting, realized=None, keep_losses=False):
    """Per-plan population metrics on shared true draws, plus perfect foresight and the storm's scarcity.

    ``plans`` maps names to crew vectors; it must hold 'EL*' and 'CV*' for the paper's relative regret.
    ``realized`` is the table's own label in crews (scored counties), giving each plan's realized loss and perfect
    foresight's. With ``keep_losses``, '__losses__' maps every plan, and 'oracle' (perfect foresight), to its loss
    on each draw, for the pooled storm tails. Each plan's residuals are formed once and every CVaR comes from
    ``equal_cvars``; the values are those of ``losses`` and ``equal_cvar``.
    """
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 2 or 0 in demand.shape or not np.isfinite(demand).all() or np.any(demand < 0):
        raise ValueError(f"Demand must be a nonempty, finite, nonnegative draws-by-counties matrix, got {demand.shape}")
    total = demand.sum(axis=1)
    oracle = setting.shortage * np.maximum(total - fleet, 0.0)
    oracle_tails = equal_cvars(oracle, TAIL_LEVELS)
    out = {"__storm__": {
        "oracle_mean": float(oracle.mean()), "oracle_cvar_90": oracle_tails[0.9],
        "p_demand_above_fleet": float((total > fleet).mean()),
        "expected_demand_over_fleet": float(total.mean() / fleet) if fleet > 0 else float("inf"),
        "expected_demand": float(total.mean()),
        **{f"oracle_cvar_{round(100 * level)}": oracle_tails[level] for level in TAIL_LEVELS if level != 0.9},
    }}
    if realized is not None:
        realized_total = float(np.sum(realized))
        out["__storm__"].update({"realized_demand": realized_total,
                                 "realized_oracle_loss": float(setting.shortage * max(realized_total - fleet, 0.0))})
    loss_of, counts = {}, {}
    for name, plan in plans.items():
        plan = np.asarray(plan, dtype=float)
        if plan.shape != demand.shape[1:] or not np.isfinite(plan).all():
            raise ValueError(f"Expected {demand.shape[1]} finite crew counts for {name}, got shape {plan.shape}")
        residual = demand - plan[None, :]
        short, spare, positive = np.maximum(residual, 0), np.maximum(-residual, 0), residual > 0
        loss_of[name] = (setting.shortage * short + setting.idle * spare).sum(axis=1)
        counts[name] = {"shortage": float(short.sum(axis=1).mean()), "share_short": float(positive.mean()),
                        "any_short": float(positive.any(axis=1).mean()), "idle": float(spare.sum(axis=1).mean()),
                        "held_back": float(fleet - plan.sum())}
    reference_cv, reference_el = loss_of["CV*"], loss_of["EL*"]
    e_cv, e_el = float(reference_cv.mean()), float(reference_el.mean())
    for name, plan in plans.items():
        storm_loss = loss_of[name]
        tails = equal_cvars(storm_loss, TAIL_LEVELS)
        regret = equal_cvar(storm_loss - reference_cv, 0.9)
        row = {
            "mean": float(storm_loss.mean()),
            **{f"cvar_{round(100 * level)}": tails[level] for level in TAIL_LEVELS},
            **counts[name],
            "regret_cvar_90": regret,
            "relative_regret_10": regret / e_cv if e_cv > DENOMINATOR_FLOOR else float("nan"),
            "relative_regret_100": (float(storm_loss.mean()) - e_el) / e_el if e_el > DENOMINATOR_FLOOR else float("nan"),
        }
        if realized is not None:
            gap = np.asarray(realized, dtype=float) - np.asarray(plan, dtype=float)  # every simulated county is scored
            row["realized_loss"] = float(setting.shortage * np.maximum(gap, 0).sum()
                                         + setting.idle * np.maximum(-gap, 0).sum())
        out[name] = row
    if keep_losses:
        out["__losses__"] = {**loss_of, "oracle": oracle}
    return out


def star_indices(sums, anchor="unconditional"):
    """The plan's population indices from summed per-storm scores (over an analysis set's storms and replications).

    ``sums`` maps each policy, with ``anchor`` (U), 'EL*', 'CV*' and 'oracle' (O) among them, to its summed mean loss
    ('mean') and summed conditional CVaR90 ('cvar_90'). Per policy m: P*_mean = (E_U - E_m) / (E_U - E_EL*), P*_tail
    = (C_U - C_m) / (C_U - C_CV*) and P_PF = (E_U - E_m) / (E_U - E_O); beside them the CVaR ceiling Gamma = 1 -
    P*_tail(EL*) and its mean cost 1 - P*_mean(CV*). An index whose denominator is at most 1e-9 is NaN.
    """
    def ratio(numerator, denominator):
        return numerator / denominator if denominator > DENOMINATOR_FLOOR else float("nan")

    e_u, c_u = sums[anchor]["mean"], sums[anchor]["cvar_90"]
    mean_gap, tail_gap = e_u - sums["EL*"]["mean"], c_u - sums["CV*"]["cvar_90"]
    oracle_gap = e_u - sums["oracle"]["mean"]
    indices = {name: {"p_star_mean": ratio(e_u - values["mean"], mean_gap),
                      "p_star_tail": ratio(c_u - values["cvar_90"], tail_gap),
                      "p_pf": ratio(e_u - values["mean"], oracle_gap)} for name, values in sums.items()}
    return {"policies": indices, "ceiling": 1 - indices["EL*"]["p_star_tail"],
            "ceiling_mean_cost": 1 - indices["CV*"]["p_star_mean"]}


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
