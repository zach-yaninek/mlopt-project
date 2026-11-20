"""Report the simulation study: pooled statistics with cluster-bootstrap intervals, the verdicts for Q1-Q4, the
prediction checks and the inference check (storm_join/simulation_plan.md, Metrics and Decision criteria).

It reads the committed aggregates under storm_join/results/simulation/ (replications.csv.gz, inference_b0.csv.gz,
replication_log.jsonl.gz and runtime.jsonl.gz), config.json, calibration.json and the Gen-DFL pilot's record, and
writes simulation_summary.json beside them. Only rows computed under a harness's configuration hash enter a statistic;
pilot rows never do.

From the project root:
  uv run -q --with-requirements storm_join/requirements.txt python -m storm_join.simulation_report
Add --check-runs to first recompute every replication's summed columns, weighted mean and realized storm tails from
its folder under results/simulation/runs/ (where the folder exists in this checkout) and compare them, and the storm
tails its replication.json stores, with the aggregate rows.

Readings of the plan that its text leaves open, fixed here before any verdict is read:
- Where P*_mean is flat (E_U - E_EL* below 0.5% of E_U), a Q1 or Q3 pair whose tail favors the CVaR plan (or G2-s)
  is "helps at comparable mean cost" ("adds value") when the mean guard passes (upper bound of (E_A - E_B)/E_U below
  0.5%), and otherwise "... mean cost unresolved": "trades" needs a P*_mean category, which a flat cell does not
  issue.
- Q4 compares, for each headline statistic, the verdict that statistic carries in its question: the ceiling category
  for Gamma, Q1's pair verdict for cvar_90 vs storm_scenarios, the general rule (or "flat") for the Q2 differences,
  and Q3's primary verdict for G2-s vs G0.
- The replication SD beside each Q3 verdict is sqrt(R) times the SD of the pooled paired difference's resampled values
  (the replication-level SD of its linearized contributions), so that t_{R-1,0.975} SD / sqrt(R) is about the widened
  interval's half-width, as the plan's "Cells and replications" says.
- The pseudo-realization coverage interval is the same widened cluster bootstrap over replications as every other
  interval.
- Q4's monotonicity across a factor's three levels is read from the signs of the two paired contrasts against B0.
"""

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from . import candidate_report, regression
from . import simulation_run as run
from .candidate_report import LOWER, UPPER, bootstrap_p_value, by_draw, holm, multiplicities, resamples
from .risk_allocation import cvar
from .simulation_calibrate import SIMULATION_RESULTS

DELTA = 0.05  # practical significance: 5% of the achievable gain
FLAT_SHARE = 0.005  # the flat rules: C_U - C_CV* (or E_U - E_EL*) below 0.5% of C_U (E_U)
RESAMPLES = 2000  # the cluster bootstrap over replications (seed 0)
P_VALUE_RESAMPLES = 10000  # Holm's p-values and prediction 4's
SEED = 0
POWER_Z = 0.84  # the smallest detectable difference at power 0.8
HOLM_ALPHA = candidate_report.HOLM_ALPHA
U, O, EL, CV = "unconditional", "oracle", "EL*", "CV*"
MAIN, SEASONS_2021_2025, N_MINUS_KEPT = run.MAIN, run.SEASONS_2021_2025, run.N_MINUS_KEPT
FLEET_NAMES = {"fleet_10pct": "10%", "primary": "25%", "fleet_50pct": "50%", "fleet_100pct": "100%"}
FLEET_ORDER = tuple(FLEET_NAMES)
P25, P50, P100, P10 = "primary", "fleet_50pct", "fleet_100pct", "fleet_10pct"
BASE = ("B0",)
REFERENCE_POLICIES = (U, O, EL, CV)
AGGREGATE_LIMIT_BYTES = 10 * 1024 * 1024  # the plan's bound on the committed aggregates

Q1_PAIRS = (("cvar_90", "storm_scenarios"), ("gen_mle_cvar_90", "gen_mle_el"), ("cvar_90", "quantile"),
            ("cvar_90", "ridge"), ("gen_mle_cvar_90", "quantile"))
Q1_REPORTED = ((CV, EL), ("cvar_80", "storm_scenarios"), ("cvar_95", "storm_scenarios"), ("robust", "storm_scenarios"))
Q2_REPRESENTATIVES = ("rf", "storm_scenarios", "gen_mle_el")
Q2_REPORTED = (("knn", "quantile"), ("tree", "quantile"), ("ridge", "quantile"), ("rf", "ridge"),
               ("storm_scenarios", "ridge"), ("gen_mle_el", "ridge"), ("knn", "ridge"), ("tree", "ridge"))
G2S, G0C, G0E = "gendfl_scen_cvar_90", "gen_mle_cvar_90", "gen_mle_el"
G2R, G1E, G1C = "gendfl_regret_cvar_90", "gen_task_el", "gen_task_cvar_90"
G080C, G080E = "gen_mle80_cvar_90", "gen_mle80_el"
G0QC, G2PC = "gen_mleq_cvar_90", "gendfl_true_cvar_90"
BAN_RUDIN = ("quantile", "quantile_fleet")
HOLM_CELLS, HOLM_FLEETS = ("B0", "TC", "F+"), (P50, P100)
REGRET_ARMS = (("gendfl_scen", "G2-s"), ("gendfl_regret", "G2-r"), ("gen_task", "G1"))
Q4_LEVELS = {"F": ("F-", "F+"), "R": ("R-", "R+"), "N": ("N-", "N+")}

Q1_NAMES = {"helps": "helps at comparable mean cost", "trades": "trades mean for tail",
            "helps_unresolved": "helps the tail, mean cost unresolved", "no_gain": "no tail gain",
            "hurts": "hurts the tail"}
Q3_NAMES = {"helps": "adds value", "trades": "trades", "helps_unresolved": "tail gain, mean cost unresolved",
            "no_gain": "no value", "hurts": "harms"}
Q3_GAINS = ("adds value", "trades", "tail gain, mean cost unresolved")
NOT_RUN, FLAT, UNDEFINED = "not run", "flat", "undefined"

# The deviations recorded during the work, before any verdict was read (the plan: "Any later change is a deviation
# and is reported as one"). Computed deviations (the launch's differences from the pilot record, the aggregates'
# size, the real-storm run's own) are added when the summary is written.
RECORDED_DEVIATIONS = (
    {"id": "provisional-calibration-smoke",
     "text": "The Day-2 smoke runs (pilot seeds, never results) ran against the provisional calibration file of "
             "bd453bb, before calibration.json was frozen at 805eacf. Its fitted parameters and cells are identical "
             "to the frozen file's; the freeze changed only reported fields and provenance, after the code review.",
     "affects": "no reported result"},
    {"id": "g2r-holdout-pool",
     "text": "G2-r's holdout surrogate averages over each holdout storm's step-0 pool (the target, the proxy's "
             "expected-loss plan and the generator's initial CVaR90 plan), the same for every beta, while its "
             "training pools keep growing. The plan gives each holdout storm its own pool that grows like the "
             "training pools; a growing holdout pool makes successive holdout values average over different plans "
             "(the Day-4 review's finding A-1, fixed in 77bd51f before the Gen-DFL pilot). G2-s and G2-p are "
             "unchanged, since their maximum does not depend on earlier plans.",
     "affects": "G2-r's early stopping, its stop-rule criterion and its frozen beta"},
    {"id": "pilot-curves-file",
     "text": "The Gen-DFL pilot's training curves and gradient-probe rows are committed as "
             "gendfl_training_pilot.csv.gz (every row flagged pilot, with each fit's beta) and "
             "gendfl_probe_pilot.csv.gz (pilot rows only, by construction) beside gendfl_training.csv.gz rather than "
             "inside it, because that aggregate is rebuilt from the harnesses' replications after every chunk and "
             "has no beta column.",
     "affects": "no result (file layout only)"},
)


# ---------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------

class Group:
    """The aggregate rows of one (layout, cell, setting, analysis set): {policy: {replication: row}}."""

    def __init__(self, layout, cell, setting, analysis_set):
        self.key = (layout, cell, setting, analysis_set)
        self.rows = {}

    def add(self, row):
        self.rows.setdefault(row["policy"], {})[int(row["replication"])] = row

    def has(self, *policies):
        return all(self.rows.get(name) for name in policies)

    def replications(self, *policies):
        """The replications in which every listed policy has a row (contrasts use only these)."""
        if not policies or not self.has(*policies):
            return []
        return sorted(set.intersection(*(set(self.rows[name]) for name in policies)))

    def column(self, policy, field, replications):
        rows = self.rows[policy]
        return np.array([number(rows[r].get(field)) for r in replications], dtype=float)

    def set_value(self, field, replications):
        """A per-(replication, setting, analysis set) column, read from any policy's row (they all carry it)."""
        return self.column(O if self.has(O) else next(iter(self.rows)), field, replications)


def number(text):
    if text in ("", None):
        return math.nan
    return float(text)


class Data:
    """The committed aggregates of every harness in config.json, kept under each harness's configuration hash."""

    def __init__(self, folder=SIMULATION_RESULTS, calibration=None, pilot_record=None):
        self.folder = Path(folder)
        self.calibration_path = Path(calibration) if calibration else self.folder / "calibration.json"
        self.config = json.loads((self.folder / run.CONFIG).read_text())
        self.calibration = json.loads(self.calibration_path.read_text())
        self.blocks = {block["layout"]: block for block in self.config.values() if not block.get("pilot")}
        self.hashes = {layout: run.configuration_hash(block, self.calibration_path)
                       for layout, block in self.blocks.items()}
        self.groups, self.excluded = {}, Counter()
        for row in run.read_gzip_csv(self.folder / "replications.csv.gz"):
            if not self.valid(row):
                self.excluded[(row["layout"], row["cell"], row["config_hash"][:12], row["pilot"])] += 1
                continue
            key = (row["layout"], row["cell"], row["setting"], row["analysis_set"])
            self.groups.setdefault(key, Group(*key)).add(row)
        self.inference = [row for row in self.read_optional_csv("inference_b0.csv.gz") if self.valid(row)]
        self.log = [r for r in self.read_optional_jsonl("replication_log.jsonl.gz") if self.valid(r)]
        self.runtime = [r for r in self.read_optional_jsonl("runtime.jsonl.gz") if self.valid(r, pilot=False)]
        path = Path(pilot_record) if pilot_record else self.folder / "pilot_gendfl.json"
        self.pilot_record_path = path if path.exists() else None
        self.pilot = json.loads(path.read_text()) if path.exists() else None

    def valid(self, row, pilot=True):
        flag = row.get("pilot", 0)
        is_pilot = flag not in (0, "0", "", False, None, "False")
        return self.hashes.get(row["layout"]) == row["config_hash"] and not (pilot and is_pilot)

    def read_optional_csv(self, name):
        path = self.folder / name
        return run.read_gzip_csv(path) if path.exists() else []

    def read_optional_jsonl(self, name):
        path = self.folder / name
        return run.read_gzip_jsonl(path) if path.exists() else []

    def group(self, layout, cell, setting, analysis_set=MAIN):
        return self.groups.get((layout, cell, setting, analysis_set))

    def cells(self, layout):
        block = self.blocks.get(layout)
        if not block:
            return []
        order = run.CELL_ORDER[layout]
        return sorted(block["cells"], key=lambda name: (order.index(name) if name in order else len(order), name))

    def fleets(self, layout, cell):
        fleets = self.blocks[layout]["cells"][cell]["fleets"]
        return [name for name in FLEET_ORDER if name in fleets]

    def arm_runs(self, arm, cell, setting):
        """Whether a fixed-layout extra arm runs at (cell, setting), per the block's arm_fleets."""
        block = self.blocks.get("fixed")
        return bool(block) and setting in (block.get("arm_fleets", {}).get(arm, {}).get(cell) or [])


def load(folder=SIMULATION_RESULTS, calibration=None, pilot_record=None):
    return Data(folder, calibration, pilot_record)


# ---------------------------------------------------------------------------------------------------------------
# Pooled statistics and the cluster bootstrap
# ---------------------------------------------------------------------------------------------------------------

_WEIGHTS = {}


def replication_bootstrap(n, draws=RESAMPLES, seed=SEED):
    """(1 + draws) x n multiplicities of the replications: row 0 counts each replication once (the point estimate);
    rows 1.. are candidate_report.resamples' draws of n replications with replacement (seed 0)."""
    key = (n, draws, seed)
    if key not in _WEIGHTS:
        _WEIGHTS[key] = multiplicities(resamples(n, draws, seed), n) if n else np.zeros((1 + draws, 0))
    return _WEIGHTS[key]


class Sums:
    """Pooled sums of one group's columns over a fixed list of replications, per weight row: every statistic is a
    ratio of these sums (storm tails are averaged over replications instead)."""

    def __init__(self, group, replications, weights):
        self.group, self.replications, self.weights = group, list(replications), weights
        self.n = len(self.replications)
        self.cache = {}

    def __call__(self, policy, field):
        key = (policy, field)
        if key not in self.cache:
            self.cache[key] = self.weights @ self.group.column(policy, field, self.replications)
        return self.cache[key]

    def average(self, policy, field):
        """The mean over (resampled) replications of a per-replication statistic (the storm tails)."""
        return self(policy, field) / self.weights.sum(axis=1)

    def set_sum(self, field):
        key = ("<set>", field)
        if key not in self.cache:
            self.cache[key] = self.weights @ self.group.set_value(field, self.replications)
        return self.cache[key]


def pooled(group, replications, weights=None):
    """Sums over the replications (point estimate only unless resampling weights are given)."""
    weights = np.ones((1, len(replications))) if weights is None else weights
    return Sums(group, replications, weights)


def p_mean(S, m):
    """P*_mean(m) = (E_U - E_m) / (E_U - E_EL*)."""
    return by_draw(S(U, "sum_mean") - S(m, "sum_mean"), S(U, "sum_mean") - S(EL, "sum_mean"))


def p_tail(S, m):
    """P*_tail(m) = (C_U - C_m) / (C_U - C_CV*), C the conditional CVaR90 summed over storms."""
    return by_draw(S(U, "sum_cvar_90") - S(m, "sum_cvar_90"), S(U, "sum_cvar_90") - S(CV, "sum_cvar_90"))


def p_pf(S, m):
    return by_draw(S(U, "sum_mean") - S(m, "sum_mean"), S(U, "sum_mean") - S(O, "sum_mean"))


def p_realized(S, m):
    return by_draw(S(U, "sum_realized_loss") - S(m, "sum_realized_loss"),
                   S(U, "sum_realized_loss") - S(O, "sum_realized_loss"))


def p_mean_weighted(S, m):
    return by_draw(S(U, "sum_weighted_mean") - S(m, "sum_weighted_mean"),
                   S(U, "sum_weighted_mean") - S(EL, "sum_weighted_mean"))


def ceiling(S):
    """Gamma = 1 - P*_tail(EL*) = (C_EL* - C_CV*) / (C_U - C_CV*)."""
    return by_draw(S(EL, "sum_cvar_90") - S(CV, "sum_cvar_90"), S(U, "sum_cvar_90") - S(CV, "sum_cvar_90"))


def ceiling_mean_cost(S):
    """1 - P*_mean(CV*)."""
    return 1 - p_mean(S, CV)


def absolute_ceiling(S):
    """(C_EL* - C_CV*) / C_U."""
    return by_draw(S(EL, "sum_cvar_90") - S(CV, "sum_cvar_90"), S(U, "sum_cvar_90"))


def per_storm(S, m, field):
    return by_draw(S(m, field), S(m, "storms"))


def excess_mean(S, m):
    return by_draw(S(m, "sum_mean") - S(EL, "sum_mean"), S(m, "storms"))


def excess_tail(S, m):
    return by_draw(S(m, "sum_cvar_90") - S(CV, "sum_cvar_90"), S(m, "storms"))


def relative_regret(S, m, alpha):
    """The paper's average relative regret, in percent: the mean over storms of R_s (alpha 10 or 100)."""
    return 100 * by_draw(S(m, f"sum_relative_regret_{alpha}"), S(m, f"storms_relative_regret_{alpha}"))


def pooled_regret(S, m, alpha):
    """The pooled forms, in percent: sum CVaR-regret / sum E(CV*) (alpha 10); sum (E_m - E_EL*) / sum E(EL*) (100)."""
    if alpha == 10:
        return 100 * by_draw(S(m, "sum_regret_cvar_90"), S(CV, "sum_mean"))
    return 100 * by_draw(S(m, "sum_mean") - S(EL, "sum_mean"), S(EL, "sum_mean"))


def mean_share(S, a, b):
    """(E_A - E_B) / E_U, the flat-mean guard's statistic."""
    return by_draw(S(a, "sum_mean") - S(b, "sum_mean"), S(U, "sum_mean"))


def scaled_storm_tail(S, a, b):
    """(K90_A - K90_B) / (K90_U - K90_O), storm tails averaged over replications; below 0 favors A."""
    return by_draw(S.average(a, "storm_tail_90") - S.average(b, "storm_tail_90"),
                   S.average(U, "storm_tail_90") - S.average(O, "storm_tail_90"))


def flat_flags(S):
    """The flat rules at the point estimate: tail flat if C_U - C_CV* < 0.5% of C_U; mean flat likewise for E."""
    c_u, c_cv = S(U, "sum_cvar_90")[0], S(CV, "sum_cvar_90")[0]
    e_u, e_el = S(U, "sum_mean")[0], S(EL, "sum_mean")[0]
    return {"tail": bool(c_u - c_cv < FLAT_SHARE * c_u), "mean": bool(e_u - e_el < FLAT_SHARE * e_u)}


def widening(replications):
    """f = t_{R-1,0.975} / (1.96 sqrt((R-1)/R)): 1.06 at R = 30, 1.10 at 20, 1.13 at 15, 1.17 at 12."""
    if replications < 2:
        return math.nan
    return float(stats.t.ppf(0.975, replications - 1) / (1.96 * math.sqrt((replications - 1) / replications)))


def entry(values, replications):
    """The point estimate (row 0) and its widened 95% percentile interval over the finite resampled values."""
    values = np.asarray(values, dtype=float)
    point = float(values[0])
    draws = values[1:]
    finite = draws[np.isfinite(draws)]
    result = {"value": point if math.isfinite(point) else None, "interval": None}
    if math.isfinite(point) and len(finite) and replications >= 2:
        low, high = np.percentile(finite, [LOWER, UPPER])
        factor = widening(replications)
        result["interval"] = [point - factor * (point - low), point + factor * (high - point)]
    if len(finite) < len(draws):
        result["finite_draws"] = int(len(finite))
    return result


def point(values):
    value = float(np.asarray(values, dtype=float)[0])
    return value if math.isfinite(value) else None


# ---------------------------------------------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------------------------------------------

def category(item, delta=DELTA):
    """The general rule for a paired difference A - B: the first that applies of "favors A", "favors B",
    "equivalent", "nonzero, size unresolved" and "unresolved" ("undefined" without an interval)."""
    if item is None or item.get("value") is None or item.get("interval") is None:
        return UNDEFINED
    value, (low, high) = item["value"], item["interval"]
    if value >= delta and low > 0:
        return "favors A"
    if value <= -delta and high < 0:
        return "favors B"
    if -delta < low and high < delta:
        return "equivalent"
    if (low > 0 or high < 0) and abs(value) < delta:
        return "nonzero, size unresolved"
    return "unresolved"


def excludes_zero(item):
    return bool(item and item.get("interval") and (item["interval"][0] > 0 or item["interval"][1] < 0))


def labeled(item, flat=False):
    """An entry with its general-rule category, or "flat" (no category issued); "nonzero" marks an equivalence
    whose interval also excludes 0."""
    item = dict(item)
    item["category"] = FLAT if flat else category(item)
    if item["category"] == "equivalent" and excludes_zero(item):
        item["nonzero"] = True
    return item


def ceiling_category(item, flat):
    """Q1's ceiling: "room" if Gamma >= delta and lo > 0; "no room" if hi < delta; "flat" (counts as no room)."""
    if flat:
        return FLAT
    if item.get("value") is None or item.get("interval") is None:
        return UNDEFINED
    if item["value"] >= DELTA and item["interval"][0] > 0:
        return "room"
    if item["interval"][1] < DELTA:
        return "no room"
    return "unresolved"


def no_room(verdict):
    return verdict in ("no room", FLAT)


def tail_verdict(tail, mean, share, flats, names):
    """Q1's learned-pair rule (names Q1_NAMES) or Q3's primary rule (Q3_NAMES), tried in the plan's order."""
    if flats["tail"]:
        return FLAT
    if tail.get("value") is None or tail.get("interval") is None:
        return UNDEFINED
    rule = category(tail)
    if rule == "favors A":
        if flats["mean"]:
            guard = share.get("interval") is not None and share["interval"][1] < FLAT_SHARE
            return names["helps"] if guard else names["helps_unresolved"]
        if mean.get("interval") is not None and mean["interval"][0] > -DELTA:
            return names["helps"]
        if category(mean) == "favors B":
            return names["trades"]
        return names["helps_unresolved"]
    if rule == "favors B":
        return names["hurts"]
    if tail["interval"][1] < DELTA:
        return names["no_gain"]
    return "unresolved"


def mean_verdict(mean, flats):
    """Q3's rule on Delta P*_mean alone (G1's): "adds value", "no value", "harms" or "unresolved"."""
    if flats["mean"]:
        return FLAT
    rule = category(mean)
    if rule == "favors A":
        return "adds value"
    if rule == "favors B":
        return "harms"
    if rule == UNDEFINED:
        return UNDEFINED
    if mean["interval"][1] < DELTA:
        return "no value"
    return "unresolved"


def companion_category(item):
    """The proposal's metric: a scaled K90 difference below 0 favors the CVaR plan ("carries over")."""
    rule = category(item)
    return {"favors B": "carries over", "favors A": "reverses"}.get(rule, rule)


# ---------------------------------------------------------------------------------------------------------------
# Comparisons within a cell and fleet
# ---------------------------------------------------------------------------------------------------------------

def base_sums(group, extra=(), weights=None):
    replications = group.replications(*REFERENCE_POLICIES, *extra)
    if not replications:
        return None
    return Sums(group, replications, replication_bootstrap(len(replications)) if weights is None else weights)


def ceiling_record(group):
    """Gamma with its category, its mean cost and the absolute ceiling, on the replications with every reference."""
    S = base_sums(group)
    if S is None:
        return {"status": NOT_RUN}
    flats = flat_flags(S)
    gamma = entry(ceiling(S), S.n)
    return {"replications": S.n, "flat_tail": flats["tail"], "flat_mean": flats["mean"],
            "ceiling": {**gamma, "category": ceiling_category(gamma, flats["tail"])},
            "ceiling_mean_cost": entry(ceiling_mean_cost(S), S.n), "absolute_ceiling": entry(absolute_ceiling(S), S.n),
            "c_u_minus_c_cv_share": point(by_draw(S(U, "sum_cvar_90") - S(CV, "sum_cvar_90"), S(U, "sum_cvar_90"))),
            "e_u_minus_e_el_share": point(by_draw(S(U, "sum_mean") - S(EL, "sum_mean"), S(U, "sum_mean")))}


def pair_values(S, a, b):
    """The resampled values of Delta P*_tail, Delta P*_mean, the flat-mean guard's statistic and the scaled K90
    difference, A minus B (row 0 the point estimate)."""
    return {"tail": p_tail(S, a) - p_tail(S, b), "mean": p_mean(S, a) - p_mean(S, b), "share": mean_share(S, a, b),
            "storm_tail": scaled_storm_tail(S, a, b)}


def pair_entries(S, a, b):
    """``pair_values`` as entries (point estimate and widened interval)."""
    return {key: entry(values, S.n) for key, values in pair_values(S, a, b).items()}


def add_power(item, values, replications):
    """The replication SD and the smallest detectable difference beside a Q3 verdict's statistic."""
    sd = replication_sd(values, replications)
    item["replication_sd"] = sd
    item["smallest_detectable"] = detectable(sd, replications)


def companion(values, replications, effective):
    """The proposal's metric beside a pair: the scaled K90 difference with its category (an equivalence whose
    interval excludes 0 is noted "nonzero", as in the general rule) and K90's effective storm counts."""
    item = entry(values, replications)
    item["category"] = companion_category(item)
    if item["category"] == "equivalent" and excludes_zero(item):
        item["nonzero"] = True
    item["effective_storms"] = effective
    return item


def replication_sd(values, replications):
    """The replication-level SD behind a pooled statistic: sqrt(R) times the SD (ddof 1) of its finite resampled
    values (rows 1..), so that SE = SD / sqrt(R) is the bootstrap SE and t_{R-1,0.975} SE is about the half-width of
    the widened interval, as the plan's "Cells and replications" says."""
    draws = np.asarray(values, dtype=float)[1:]
    finite = draws[np.isfinite(draws)]
    if replications < 2 or len(finite) < 2:
        return None
    return float(math.sqrt(replications) * np.std(finite, ddof=1))


def detectable(sd, replications):
    """max(delta + 0.84 SE, (t_{R-1,0.975} + 0.84) SE), SE = SD / sqrt(R)."""
    if sd is None or replications < 2:
        return None
    se = sd / math.sqrt(replications)
    return float(max(DELTA + POWER_Z * se, (stats.t.ppf(0.975, replications - 1) + POWER_Z) * se))


def tail_pair(group, a, b, names, power=False):
    """A tail comparison (Q1 learned pair or Q3 primary form) with its mean guard and the proposal-metric
    companion, on the replications in which both arms and every reference ran."""
    record = {"a": a, "b": b}
    if group is None or not group.has(a, b):
        return {**record, "verdict": NOT_RUN}
    S = base_sums(group, (a, b))
    if S is None:
        return {**record, "verdict": NOT_RUN}
    flats = flat_flags(S)
    values = pair_values(S, a, b)
    entries = {key: entry(value, S.n) for key, value in values.items()}
    effective = {name: point(S.average(name, "storm_tail_90_effective_storms")) for name in (a, b)}
    record.update({"replications": S.n, "flat_tail": flats["tail"], "flat_mean": flats["mean"],
                   "tail": labeled(entries["tail"], flats["tail"]), "mean": labeled(entries["mean"], flats["mean"]),
                   "mean_share": entries["share"],
                   "verdict": tail_verdict(entries["tail"], entries["mean"], entries["share"], flats, names),
                   "storm_tail": companion(values["storm_tail"], S.n, effective),
                   "p_tail": {name: entry(p_tail(S, name), S.n) for name in (a, b)},
                   "p_mean": {name: entry(p_mean(S, name), S.n) for name in (a, b)}})
    if power:
        for key in ("tail", "mean"):
            add_power(record[key], values[key], S.n)
    return record


def mean_pair(group, a, b, power=False):
    """A comparison on Delta P*_mean (general rule; Q3's mean-only verdict beside it), with Delta P*_tail reported."""
    record = {"a": a, "b": b}
    if group is None or not group.has(a, b):
        return {**record, "verdict": NOT_RUN}
    S = base_sums(group, (a, b))
    if S is None:
        return {**record, "verdict": NOT_RUN}
    flats = flat_flags(S)
    values = pair_values(S, a, b)
    entries = {key: entry(value, S.n) for key, value in values.items()}
    mean = labeled(entries["mean"], flats["mean"])
    record.update({"replications": S.n, "flat_tail": flats["tail"], "flat_mean": flats["mean"], "mean": mean,
                   "tail": labeled(entries["tail"], flats["tail"]), "verdict": mean["category"],
                   "mean_only_verdict": mean_verdict(entries["mean"], flats)})
    if power:
        add_power(record["mean"], values["mean"], S.n)
    return record


POLICY_STATISTICS = {
    "p_star_mean": p_mean, "p_star_tail": p_tail, "p_pf": p_pf, "p_realized": p_realized,
    "p_star_mean_weighted": p_mean_weighted, "mean_loss": lambda S, m: per_storm(S, m, "sum_mean"),
    "conditional_tail": lambda S, m: per_storm(S, m, "sum_cvar_90"), "excess_mean": excess_mean,
    "excess_tail": excess_tail, "storm_tail_90": lambda S, m: S.average(m, "storm_tail_90"),
    "storm_tail_80": lambda S, m: S.average(m, "storm_tail_80"),
    "realized_tail_80": lambda S, m: S.average(m, "realized_tail_80"),
    "realized_tail_90": lambda S, m: S.average(m, "realized_tail_90"),
    "relative_regret_10": lambda S, m: relative_regret(S, m, 10),
    "relative_regret_100": lambda S, m: relative_regret(S, m, 100),
    "pooled_regret_10": lambda S, m: pooled_regret(S, m, 10),
    "pooled_regret_100": lambda S, m: pooled_regret(S, m, 100),
}
POINT_STATISTICS = {f"{field}_per_storm": f"sum_{field}" for field in
                    ("cvar_80", "cvar_95", "shortage", "share_short", "any_short", "idle", "held_back",
                     "realized_loss")}


def policy_table(group):
    """Every policy's pooled statistics with intervals (on the replications where it and the references ran)."""
    table = {}
    for name in sorted(group.rows):
        S = base_sums(group, (name,))
        if S is None:
            continue
        row = {"replications": S.n}
        for key, statistic in POLICY_STATISTICS.items():
            if name == O and key.startswith(("relative_regret", "pooled_regret_10")):
                continue
            values = statistic(S, name)
            if np.isfinite(values[0]):
                row[key] = entry(values, S.n)
        for key, field in POINT_STATISTICS.items():
            value = point(per_storm(S, name, field))
            if value is not None:
                row[key] = value
        row["storm_tail_90_effective_storms"] = point(S.average(name, "storm_tail_90_effective_storms"))
        if name not in (O,):
            row.update(regret_counts(S, name))
            for alpha in (10, 100):
                row[f"relative_regret_{alpha}_top3_share"] = top_share(group, name, S.replications, alpha)
        table[name] = row
    return table


def regret_counts(S, name):
    """The storms whose R_s enters the paper's average relative regret, and those left out (denominator at most
    1e-9), at alpha 0.1 and 1 (the plan: "none is expected to be left out; the count is reported")."""
    out = {}
    for alpha in (10, 100):
        counted = point(S(name, f"storms_relative_regret_{alpha}"))
        if counted is not None:
            out[f"relative_regret_{alpha}_storms"] = int(round(counted))
            out[f"relative_regret_{alpha}_storms_left_out"] = int(round(point(S(name, "storms")) - counted))
    return out


def top_share(group, name, replications, alpha=10):
    """The share of the pooled sum of R_s (alpha 10: the paper's 0.1; 100: its 1) carried by the three largest R_s
    over the pooled storms."""
    total = np.nansum(group.column(name, f"sum_relative_regret_{alpha}", replications))
    largest = np.concatenate([group.column(name, f"relative_regret_{alpha}_largest_{k}", replications)
                              for k in (1, 2, 3)])
    largest = np.sort(largest[np.isfinite(largest)])[::-1][:3]
    return float(largest.sum() / total) if total > 0 else None


def set_descriptives(group):
    """Per cell and fleet: the realized binding share, the mean P(D > B), and the replications' median E[D]/B."""
    replications = group.replications(O)
    if not replications:
        return {}
    storms = group.set_value("storms", replications)
    return {"replications": len(replications), "storms_per_replication": float(np.mean(storms)),
            "binding_share": float(np.nansum(group.set_value("binding_storms", replications)) / storms.sum()),
            "mean_p_demand_above_fleet": float(np.nansum(group.set_value("sum_p_demand_above_fleet",
                                                                         replications)) / storms.sum()),
            "median_expected_demand_over_fleet": float(np.nanmedian(group.set_value(
                "median_expected_demand_over_fleet", replications))),
            "top3_gap_share_median": nanmedian(group.set_value("top3_gap_share", replications))}


def nanmedian(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else None


# ---------------------------------------------------------------------------------------------------------------
# Q1-Q4
# ---------------------------------------------------------------------------------------------------------------

def cell_fleets(data, layout):
    for cell in data.cells(layout):
        for setting in data.fleets(layout, cell):
            group = data.group(layout, cell, setting)
            if group is not None:
                yield cell, setting, group


def q1(data, layout="rolling"):
    """Per cell and fleet: the ceiling and the learned pairs (rolling layout); the headline beside the ceiling."""
    rows = []
    for cell, setting, group in cell_fleets(data, layout):
        record = {"cell": cell, "setting": setting, "fleet": FLEET_NAMES[setting], **ceiling_record(group),
                  "descriptives": set_descriptives(group)}
        S = base_sums(group, (EL,))
        if S is not None:
            record["p_star_tail_el_star"] = entry(p_tail(S, EL), S.n)
            record["p_star_mean_cv_star"] = entry(p_mean(S, CV), S.n)
        record["pairs"] = [tail_pair(group, a, b, Q1_NAMES) for a, b in Q1_PAIRS]
        record["reported_pairs"] = [tail_pair(group, a, b, Q1_NAMES) for a, b in Q1_REPORTED]
        rows.append(record)
    headline = []
    for record in rows:
        pair = record["pairs"][0]
        headline.append({"cell": record["cell"], "fleet": record["fleet"],
                         "ceiling": record.get("ceiling", {}).get("category"), "verdict": pair["verdict"],
                         "helps_at_comparable_mean_cost": pair["verdict"] == Q1_NAMES["helps"]})
    return {"layout": layout, "cells": rows, "headline": headline,
            "helps_at_comparable_mean_cost": [f"{h['cell']} {h['fleet']}" for h in headline
                                              if h["helps_at_comparable_mean_cost"]]}


def q2(data, layout="rolling"):
    rows = []
    for cell, setting, group in cell_fleets(data, layout):
        S = base_sums(group)
        flats = flat_flags(S) if S is not None else {"tail": False, "mean": False}
        representatives = [mean_pair(group, rep, "quantile") for rep in Q2_REPRESENTATIVES]
        if flats["mean"]:
            verdict = FLAT
        else:
            categories = [item["verdict"] for item in representatives]
            for_distribution = sum(c == "favors A" for c in categories)
            for_point = sum(c == "favors B" for c in categories)
            if for_distribution >= 2 and for_point == 0:
                verdict = "Conditional-distribution methods beat point rules"
            elif for_point >= 2 and for_distribution == 0:
                verdict = "Point rules beat them"
            else:
                verdict = "mixed or equivalent"
        rows.append({"cell": cell, "setting": setting, "fleet": FLEET_NAMES[setting], "flat_mean": flats["mean"],
                     "representatives": representatives, "verdict": verdict,
                     "reported": [mean_pair(group, a, b) for a, b in Q2_REPORTED]})
    return {"layout": layout, "cells": rows}


def better_ban_rudin(group):
    """The one of quantile and quantile_fleet with the higher P*_tail there (point estimate), or None."""
    scores = {}
    for name in BAN_RUDIN:
        if group is not None and group.has(name):
            S = base_sums(group, (name,), weights=None)
            if S is not None:
                scores[name] = point(p_tail(S, name))
    scores = {name: value for name, value in scores.items() if value is not None}
    return max(scores, key=scores.get) if scores else None


def g2s_fleets(data):
    """The fixed-layout fleets of Q3's primary verdict: 50% and 100%, and 25% when G2-s is fitted there."""
    block = data.blocks.get("fixed", {})
    return ((P25,) if block.get("g2s_25pct") else ()) + (P50, P100)


def g2s_25_status(data):
    """Why G2-s has no verdict at the 25% fleet: the pilot's probe failed ("not fitted: zero gradient"), or the
    probe passed and shrinkage step 6 dropped it."""
    probe = ((data.pilot or {}).get("probe") or {}).get("g2s_25pct") or {}
    if probe and not probe.get("fitted"):
        return "not fitted: zero gradient"
    return "not run (shrinkage step 6)" if probe.get("fitted") else NOT_RUN


def q3(data):
    """Per fixed-layout cell and fleet: the primary verdict, the Ban-Rudin and secondary comparisons, the relative
    regrets, the smallest detectable differences, Holm's procedure and the overall answer."""
    block = data.blocks.get("fixed")
    if not block:
        return {"status": "the fixed-layout runs are not in config.json"}
    g2s_ran = "g2s" in block["arms"]
    rows, ceilings = [], {}
    for cell, setting, group in cell_fleets(data, "fixed"):
        record = {"cell": cell, "setting": setting, "fleet": FLEET_NAMES[setting], "descriptives": set_descriptives(group)}
        ceiling_ = ceiling_record(group)
        record["fixed_ceiling"] = ceiling_
        ceilings[(cell, setting)] = ceiling_.get("ceiling", {}).get("category")
        better = better_ban_rudin(group)
        if data.arm_runs("g2s", cell, setting):
            record["primary"] = tail_pair(group, G2S, G0C, Q3_NAMES, power=True)
            record["ban_rudin"] = [tail_pair(group, G2S, name, Q3_NAMES, power=True) for name in BAN_RUDIN]
            record["better_ban_rudin"] = better
            record["primary_vs_start"] = tail_pair(group, G2S, G080C, Q3_NAMES, power=True)
            record["distill"] = tail_pair(group, G2S, "cvar_90", Q3_NAMES, power=True)
        elif g2s_ran and setting == P25:
            record["primary"] = {"a": G2S, "b": G0C, "verdict": g2s_25_status(data)}
        record["g0_vs_better_ban_rudin"] = (tail_pair(group, G0C, better, Q3_NAMES, power=True) if better
                                            else {"a": G0C, "b": None, "verdict": NOT_RUN})
        if data.arm_runs("g2r", cell, setting):
            record["g2r"] = tail_pair(group, G2R, G0C, Q3_NAMES, power=True)
        if data.arm_runs("g1", cell, setting):
            record["g1"] = mean_pair(group, G1E, G0E, power=True)
            record["g1"]["verdict"] = record["g1"].get("mean_only_verdict", NOT_RUN)
            record["g1_tail"] = tail_pair(group, G1C, G0C, Q3_NAMES, power=True)
            record["g1_vs_start"] = mean_pair(group, G1E, G080E, power=True)
            record["g1_vs_start"]["verdict"] = record["g1_vs_start"].get("mean_only_verdict", NOT_RUN)
        if data.arm_runs("g2p", cell, setting):
            record["perfect_proxy"] = tail_pair(group, G2PC, G0QC, Q3_NAMES, power=True)
        record["relative_regret"] = relative_regret_table(group)
        rows.append(record)
    holm_values = holm_p_values(data) if g2s_ran else {}
    tested = holm(holm_values, HOLM_ALPHA) if holm_values else {}
    for record in rows:
        name = f"{record['cell']} {record['fleet']}"
        if name in tested and "primary" in record:
            record["primary"]["holm"] = tested[name]
    return {"cells": rows, "holm": tested, "overall": q3_overall(data, rows, ceilings, tested, g2s_ran),
            "fleets_of_primary": [FLEET_NAMES[s] for s in g2s_fleets(data)], "g2s_ran": g2s_ran}


def relative_regret_table(group):
    """The paper's average relative regret (alpha 0.1 and 1) for every arm, and the paired differences of G2-s,
    G2-r and G1 against G0 on it (both plans), with intervals and no categories."""
    out = {"arms": {}, "differences": []}
    for name in sorted(group.rows):
        if name in (O,):
            continue
        S = base_sums(group, (name,))
        if S is None:
            continue
        out["arms"][name] = {**{f"alpha_{a}": entry(relative_regret(S, name, alpha), S.n)
                                for a, alpha in (("0.1", 10), ("1", 100))}, **regret_counts(S, name)}
    for prefix, label in REGRET_ARMS:
        for suffix in ("cvar_90", "el"):
            a, b = f"{prefix}_{suffix}", f"gen_mle_{suffix}"
            if not group.has(a, b):
                continue
            S = base_sums(group, (a, b))
            if S is None:
                out["differences"].append({"arm": label, "a": a, "b": b, "status": NOT_RUN})
                continue
            out["differences"].append({"arm": label, "a": a, "b": b, "replications": S.n, **{
                f"alpha_{key}": entry(relative_regret(S, a, alpha) - relative_regret(S, b, alpha), S.n)
                for key, alpha in (("0.1", 10), ("1", 100))}})
    return out


def holm_p_values(data):
    """Two-sided cluster-bootstrap p-values (10,000 replication resamples, seed 0) of Q3's primary Delta P*_tail in
    B0, TC and F+ at 50% and 100%. The family is the design's: every comparison the fixed-layout block plans
    (four when F+ is not run); one that is planned but has no rows enters with p = None, which Holm counts as 1."""
    values = {}
    for cell in HOLM_CELLS:
        for setting in HOLM_FLEETS:
            if not data.arm_runs("g2s", cell, setting):
                continue
            name = f"{cell} {FLEET_NAMES[setting]}"
            group = data.group("fixed", cell, setting)
            replications = group.replications(*REFERENCE_POLICIES, G2S, G0C) if group is not None else []
            if len(replications) < 2:
                values[name] = None
                continue
            S = Sums(group, replications, replication_bootstrap(len(replications), P_VALUE_RESAMPLES))
            values[name] = bootstrap_p_value(p_tail(S, G2S) - p_tail(S, G0C))
    return values


def q3_overall(data, rows, ceilings, tested, g2s_ran):
    """The overall Q3 answer (Decision criteria, Q3)."""
    if not g2s_ran:
        return {"answer": "Gen-DFL's contrastive fine-tuning was not carried out at scale",
                "reason": "G2-s did not pass the pilot's stop rule"}
    by_key = {(r["cell"], r["setting"]): r for r in rows}
    qualifying, gains_without_room, harms = [], [], []
    for (cell, setting), record in by_key.items():
        primary = record.get("primary")
        if not primary or primary["verdict"] == NOT_RUN:
            continue
        name = f"{cell} {FLEET_NAMES[setting]}"
        room = ceilings.get((cell, setting)) == "room"
        if (cell in HOLM_CELLS and setting in HOLM_FLEETS and primary["verdict"] == "adds value"
                and tested.get(name, {}).get("rejected") and room):
            qualifying.append(name)
        elif primary["verdict"] in Q3_GAINS and not room:
            gains_without_room.append({"cell_fleet": name, "verdict": primary["verdict"],
                                       "ceiling": ceilings.get((cell, setting))})
        start = record.get("primary_vs_start", {})
        if primary["verdict"] == "harms" and start.get("verdict") == "harms":
            harms.append(name)
    beyond = []
    for name in qualifying:
        cell, fleet = name.split(" ")
        setting = next(s for s, label in FLEET_NAMES.items() if label == fleet)
        record = by_key[(cell, setting)]
        better = record.get("better_ban_rudin")
        verdicts = {item["b"]: item["verdict"] for item in record.get("ban_rudin", [])}
        if better and verdicts.get(better) == "adds value":
            beyond.append(name)
    adds = bool(qualifying) and not harms
    answer = ("Gen-DFL's decision-focused training adds value beyond likelihood" if adds
              else "Gen-DFL's decision-focused training does not add value beyond likelihood")
    return {"answer": answer, "qualifying": qualifying, "harms_against_g0_and_start": harms,
            "also_beyond_ban_rudin": beyond if adds else [], "gains_at_fleets_without_room": gains_without_room,
            "holm_comparisons": len(tested)}


def contrast_entries(group_x, group_b, replications, statistics):
    """Cell-minus-base paired differences on the shared replications and the same resamples, with each side's own
    entries (for the categories on that restriction)."""
    weights = replication_bootstrap(len(replications))
    Sx, Sb = Sums(group_x, replications, weights), Sums(group_b, replications, weights)
    out = {}
    for key, statistic in statistics.items():
        x, b = statistic(Sx), statistic(Sb)
        out[key] = {"cell": entry(x, len(replications)), "base": entry(b, len(replications)),
                    "difference": entry(x - b, len(replications))}
    return out, flat_flags(Sx), flat_flags(Sb)


def base_set(cell):
    """B0's analysis set shared with a cell: S its 2021-2025 seasons, N- its kept storms, otherwise all storms."""
    return {"S": SEASONS_2021_2025, "N-": N_MINUS_KEPT}.get(cell, MAIN)


ROLLING_HEADLINES = {
    "ceiling": ((), ceiling),
    "q1_cvar_90_vs_storm_scenarios": (("cvar_90", "storm_scenarios"), None),
    **{f"q2_{rep}_vs_quantile": ((rep, "quantile"), None) for rep in Q2_REPRESENTATIVES},
}


def headline_verdicts(entries, flats, kind):
    """The verdict a headline statistic carries in its question, on a restriction."""
    if kind == "ceiling":
        return ceiling_category(entries["ceiling"], flats["tail"])
    if kind == "q1":
        return tail_verdict(entries["tail"], entries["mean"], entries["share"], flats, Q1_NAMES)
    if kind == "q3":
        return tail_verdict(entries["tail"], entries["mean"], entries["share"], flats, Q3_NAMES)
    return FLAT if flats["mean"] else category(entries["mean"])


def headline_contrast(data, layout, cell, setting, key, pair, kind, base_cell="B0"):
    """One headline statistic, cell minus base, with both verdicts on the shared restriction and whether the factor
    changes the answer (verdicts differ and the difference's interval excludes zero)."""
    group_x = data.group(layout, cell, setting, MAIN)
    group_b = data.group(layout, base_cell, setting, base_set(cell) if layout == "rolling" else MAIN)
    if group_x is None or group_b is None or (pair and not (group_x.has(*pair) and group_b.has(*pair))):
        return {"statistic": key, "status": NOT_RUN}
    policies = (*REFERENCE_POLICIES, *pair)
    replications = sorted(set(group_x.replications(*policies)) & set(group_b.replications(*policies)))
    if len(replications) < 2:
        return {"statistic": key, "status": NOT_RUN}
    if kind == "ceiling":
        statistics = {"ceiling": ceiling}
    else:
        a, b = pair
        statistics = {"tail": lambda S: p_tail(S, a) - p_tail(S, b), "mean": lambda S: p_mean(S, a) - p_mean(S, b),
                      "share": lambda S: mean_share(S, a, b)}
    entries, flats_x, flats_b = contrast_entries(group_x, group_b, replications, statistics)
    main = "ceiling" if kind == "ceiling" else ("mean" if kind == "q2" else "tail")
    verdict_x = headline_verdicts({k: v["cell"] for k, v in entries.items()}, flats_x, kind)
    verdict_b = headline_verdicts({k: v["base"] for k, v in entries.items()}, flats_b, kind)
    difference = entries[main]["difference"]
    return {"statistic": key, "replications": len(replications), "cell_value": entries[main]["cell"],
            "base_value": entries[main]["base"], "difference": difference, "cell_verdict": verdict_x,
            "base_verdict": verdict_b, "base_analysis_set": group_b.key[3],
            "changes_the_answer": bool(verdict_x != verdict_b and excludes_zero(difference)),
            "inside_delta": bool(difference.get("interval") and -DELTA < difference["interval"][0]
                                 and difference["interval"][1] < DELTA)}


def headline_kinds(layout):
    if layout == "rolling":
        return [("ceiling", (), "ceiling"), ("q1_cvar_90_vs_storm_scenarios", ("cvar_90", "storm_scenarios"), "q1"),
                *[(f"q2_{rep}_vs_quantile", (rep, "quantile"), "q2") for rep in Q2_REPRESENTATIVES]]
    return [("ceiling", (), "ceiling"), ("q3_primary", (G2S, G0C), "q3")]


def q4(data):
    """For each factor level against B0: the headline statistics' cell-minus-base differences and verdict changes;
    fleet effects within each cell; monotonicity across three-level factors; I0 beside B0 (no verdict)."""
    out = {"rolling": [], "fixed": [], "monotonicity": [], "i0_beside_b0": []}
    for layout in ("rolling", "fixed"):
        for cell in data.cells(layout):
            if cell == "B0":
                continue
            for setting in data.fleets(layout, cell):
                if setting not in data.fleets(layout, "B0"):
                    continue
                contrasts = []
                for key, pair, kind in headline_kinds(layout):
                    if kind == "q3" and not data.arm_runs("g2s", cell, setting):
                        continue
                    contrasts.append(headline_contrast(data, layout, cell, setting, key, pair, kind))
                record = {"cell": cell, "setting": setting, "fleet": FLEET_NAMES[setting], "statistics": contrasts}
                if cell == "I0":
                    for item in contrasts:
                        item.pop("changes_the_answer", None)
                    out["i0_beside_b0"].append(record)
                else:
                    record["changes"] = [item["statistic"] for item in contrasts if item.get("changes_the_answer")]
                    out[layout].append(record)
    for factor, (low, high) in Q4_LEVELS.items():
        for setting in (P25, P100):
            for key, _, _ in headline_kinds("rolling"):
                differences = []
                for level in (low, high):
                    record = next((r for r in out["rolling"] if r["cell"] == level and r["setting"] == setting), None)
                    item = next((s for s in (record or {}).get("statistics", []) if s["statistic"] == key), None)
                    differences.append((item or {}).get("difference", {}).get("value"))
                if None in differences:
                    shape = NOT_RUN
                elif differences[0] < 0 < differences[1]:
                    shape = "increasing"
                elif differences[0] > 0 > differences[1]:
                    shape = "decreasing"
                else:
                    shape = "not monotone"
                out["monotonicity"].append({"factor": factor, "levels": [low, "B0", high],
                                            "fleet": FLEET_NAMES[setting], "statistic": key,
                                            "low_minus_base": differences[0], "high_minus_base": differences[1],
                                            "shape": shape})
    out["fleet_effects"] = fleet_effects(data)
    return out


def fleet_effects(data):
    """Gamma's change across fleets within each cell (paired on the cell's replications and storms), beside the
    realized binding share and the median E[D]/B per cell and fleet."""
    out = []
    for layout in ("rolling", "fixed"):
        for cell in data.cells(layout):
            fleets = data.fleets(layout, cell)
            descriptives = {FLEET_NAMES[s]: set_descriptives(data.group(layout, cell, s)) for s in fleets
                            if data.group(layout, cell, s) is not None}
            changes = []
            for low, high in ((P25, P100), (P10, P25), (P25, P50), (P50, P100)):
                if low in fleets and high in fleets:
                    changes.append(fleet_difference(data, layout, cell, low, high, ceiling, "ceiling"))
            out.append({"layout": layout, "cell": cell, "descriptives": descriptives, "ceiling_changes": changes})
    return out


def fleet_difference(data, layout, cell, low, high, statistic, label):
    """statistic(high) - statistic(low) within one cell, paired by replication and storm on the same resamples."""
    group_low, group_high = data.group(layout, cell, low), data.group(layout, cell, high)
    if group_low is None or group_high is None:
        return {"statistic": label, "status": NOT_RUN}
    replications = sorted(set(group_low.replications(*REFERENCE_POLICIES))
                          & set(group_high.replications(*REFERENCE_POLICIES)))
    weights = replication_bootstrap(len(replications))
    values = statistic(Sums(group_high, replications, weights)) - statistic(Sums(group_low, replications, weights))
    return {"statistic": label, "from": FLEET_NAMES[low], "to": FLEET_NAMES[high], "replications": len(replications),
            "difference": entry(values, len(replications))}


# ---------------------------------------------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------------------------------------------

def combine(outcomes):
    """The plan's clause logic: contradicted if any checked clause is; confirmed if every checked clause is;
    not checked if no clause can be checked; otherwise unresolved."""
    checked = [o for o in outcomes if o != "not checked"]
    if not checked:
        return "not checked"
    if "contradicted" in checked:
        return "contradicted"
    if all(o == "confirmed" for o in checked):
        return "confirmed"
    return "unresolved"


def above_zero(item):
    if not item or item.get("interval") is None:
        return None
    low, high = item["interval"]
    return "above" if low > 0 else "below" if high < 0 else "straddles"


def find(rows, cell, setting):
    return next((r for r in rows if r["cell"] == cell and r["setting"] == setting), None)


def predictions(data, results):
    q1_rows, q3_block, q4_block = results["q1"]["cells"], results["q3"], results["q4"]
    out = {}

    # 1. Gamma is "no room" at 10% and 25% in B0 and at 25% in R+ and TS (R+ only if its ICC exceeds B0's).
    icc = data.calibration.get("rho_levels", {}).get("simulated_icc", {})
    clauses = [("B0", P10), ("B0", P25), ("TS", P25)]
    r_plus_checked = icc.get("R+") is not None and icc.get("B0") is not None and icc["R+"] > icc["B0"]
    if r_plus_checked:
        clauses.append(("R+", P25))
    items = []
    for cell, setting in clauses:
        record = find(q1_rows, cell, setting)
        verdict = record.get("ceiling", {}).get("category") if record else None
        outcome = ("not checked" if verdict is None else "confirmed" if no_room(verdict)
                   else "contradicted" if verdict == "room" else "unresolved")
        items.append({"cell": cell, "fleet": FLEET_NAMES[setting], "ceiling": verdict, "outcome": outcome})
    out["1"] = {"clauses": items, "r_plus_clause_checked": r_plus_checked, "outcome": combine([i["outcome"] for i in items])}

    # 2. Gamma(100%) - Gamma(25%) > 0 in every rolling cell, and Gamma(TC) - Gamma(B0) > 0 at 100%.
    items = []
    for cell in data.cells("rolling"):
        change = fleet_difference(data, "rolling", cell, P25, P100, ceiling, "ceiling")
        side = above_zero(change.get("difference"))
        items.append({"clause": f"{cell}: Gamma(100%) - Gamma(25%)", "difference": change.get("difference"),
                      "outcome": "not checked" if side is None else
                      {"above": "confirmed", "below": "contradicted"}.get(side, "unresolved")})
    record = find(q4_block["rolling"], "TC", P100)
    item = next((s for s in (record or {}).get("statistics", []) if s["statistic"] == "ceiling"), None)
    side = above_zero((item or {}).get("difference"))
    items.append({"clause": "Gamma(TC) - Gamma(B0) at 100%", "difference": (item or {}).get("difference"),
                  "outcome": "not checked" if side is None else
                  {"above": "confirmed", "below": "contradicted"}.get(side, "unresolved")})
    out["2"] = {"clauses": items, "outcome": combine([i["outcome"] for i in items])}

    # 3. Where the ceiling is "no room", cvar_90 vs storm_scenarios is "no tail gain"; where it is "room",
    #    Delta P*_tail(cvar_90 - storm_scenarios) - Gamma/2 lies below 0.
    part_a, part_b = [], []
    for record in q1_rows:
        verdict = record.get("ceiling", {}).get("category")
        pair = record["pairs"][0]
        name = f"{record['cell']} {record['fleet']}"
        if no_room(verdict):
            rule = pair.get("tail", {}).get("category")
            ok = pair["verdict"] in (Q1_NAMES["no_gain"], FLAT)
            outcome = ("confirmed" if ok else "contradicted" if rule in ("favors A", "favors B") else "unresolved")
            part_a.append({"cell_fleet": name, "pair_verdict": pair["verdict"], "outcome": outcome})
        elif verdict == "room":
            group = data.group("rolling", record["cell"], record["setting"])
            S = base_sums(group, ("cvar_90", "storm_scenarios"))
            gap = entry(p_tail(S, "cvar_90") - p_tail(S, "storm_scenarios") - ceiling(S) / 2, S.n)
            beside = entry(p_tail(S, "cvar_90") - p_tail(S, EL), S.n)
            side = above_zero(gap)
            part_b.append({"cell_fleet": name, "tail_minus_half_ceiling": gap,
                           "p_tail_cvar_90_minus_p_tail_el_star": beside,
                           "outcome": {"below": "confirmed", "above": "contradicted"}.get(side, "unresolved")})
    out["3"] = {"no_room": part_a, "room": part_b,
                "no_room_outcome": combine([i["outcome"] for i in part_a]) if part_a else "not checked",
                "room_outcome": combine([i["outcome"] for i in part_b]) if part_b else "not checked"}
    out["3"]["outcome"] = combine([out["3"]["no_room_outcome"], out["3"]["room_outcome"]])

    # 4. TS changes none of the five headline answers at 25% and 100%; TC changes at least one at 100%.
    five = [key for key, _, _ in headline_kinds("rolling")]
    ts_items, ts_changes, ts_inside = [], False, True
    for setting in (P25, P100):
        record = find(q4_block["rolling"], "TS", setting)
        for item in (record or {}).get("statistics", []):
            if item["statistic"] not in five or item.get("status") == NOT_RUN:
                continue
            ts_changes |= bool(item["changes_the_answer"])
            ts_inside &= bool(item["inside_delta"])
            ts_items.append({"fleet": FLEET_NAMES[setting], "statistic": item["statistic"],
                             "changes_the_answer": item["changes_the_answer"], "inside_delta": item["inside_delta"]})
    ts_outcome = ("not checked" if not ts_items else "contradicted" if ts_changes
                  else "confirmed" if ts_inside else "unresolved")
    tc_items, tc_p = [], {}
    record = find(q4_block["rolling"], "TC", P100)
    for item in (record or {}).get("statistics", []):
        if item["statistic"] in five and item.get("status") != NOT_RUN:
            tc_items.append(item)
            tc_p[item["statistic"]] = q4_p_value(data, "TC", P100, item["statistic"])
    tested = holm(tc_p, HOLM_ALPHA) if tc_p else {}
    survives = [i["statistic"] for i in tc_items if i["changes_the_answer"] and tested[i["statistic"]]["rejected"]]
    if not tc_items:
        tc_outcome = "not checked"
    elif survives:
        tc_outcome = "confirmed"
    elif all(i["inside_delta"] for i in tc_items):
        tc_outcome = "contradicted"
    else:
        tc_outcome = "unresolved"
    out["4"] = {"ts": {"items": ts_items, "outcome": ts_outcome},
                "tc": {"changes": [i["statistic"] for i in tc_items if i["changes_the_answer"]], "holm": tested,
                       "changes_surviving_holm": survives, "outcome": tc_outcome},
                "outcome": combine([ts_outcome, tc_outcome])}

    # 5. Delta P*_mean of rf and storm_scenarios vs quantile is larger in F+ than F- and in N+ than N- (kept storms).
    items = []
    for setting in (P25, P100):
        for rep in ("rf", "storm_scenarios"):
            for high, low, high_set in (("F+", "F-", MAIN), ("N+", "N-", N_MINUS_KEPT)):
                difference = cells_difference(data, "rolling", high, high_set, low, MAIN, setting,
                                              lambda S, r=rep: p_mean(S, r) - p_mean(S, "quantile"),
                                              (rep, "quantile"))
                side = above_zero(difference)
                items.append({"fleet": FLEET_NAMES[setting], "representative": rep, "contrast": f"{high} - {low}",
                              "difference": difference, "outcome": "not checked" if side is None else
                              {"above": "confirmed", "below": "contradicted"}.get(side, "unresolved")})
    out["5"] = {"clauses": items, "outcome": combine([i["outcome"] for i in items])}

    # 6. In I0, G2-s vs G0 "no value" at 50% and 100% and G1 vs G0 "no value" at every fleet; G2-s's gain smaller
    #    in I0 than in B0, TC and F+.
    q3_rows = q3_block.get("cells", [])
    clauses = []
    bad = ("adds value", "trades", "tail gain, mean cost unresolved", "harms")
    for setting in (P50, P100):
        record = find(q3_rows, "I0", setting)
        verdict = (record or {}).get("primary", {}).get("verdict")
        clauses.append({"clause": f"I0 {FLEET_NAMES[setting]}: G2-s vs G0", "verdict": verdict})
    for setting in (P25, P50, P100):
        record = find(q3_rows, "I0", setting)
        verdict = (record or {}).get("g1", {}).get("verdict")
        clauses.append({"clause": f"I0 {FLEET_NAMES[setting]}: G1 vs G0 (mean)", "verdict": verdict})
    for clause in clauses:
        verdict = clause["verdict"]
        clause["outcome"] = ("not checked" if verdict in (None, NOT_RUN) else
                             "confirmed" if verdict in ("no value", FLAT) else
                             "contradicted" if verdict in bad else "unresolved")
    smaller = []
    for cell in ("B0", "TC", "F+"):
        for setting in (P50, P100):
            if not (data.arm_runs("g2s", "I0", setting) and data.arm_runs("g2s", cell, setting)):
                smaller.append({"contrast": f"I0 - {cell}", "fleet": FLEET_NAMES[setting], "outcome": "not checked"})
                continue
            difference = cells_difference(data, "fixed", "I0", MAIN, cell, MAIN, setting,
                                          lambda S: p_tail(S, G2S) - p_tail(S, G0C), (G2S, G0C))
            side = above_zero(difference)
            smaller.append({"contrast": f"I0 - {cell}", "fleet": FLEET_NAMES[setting], "difference": difference,
                            "outcome": "not checked" if side is None else
                            {"below": "confirmed", "above": "contradicted"}.get(side, "unresolved")})
    first, second = combine([c["outcome"] for c in clauses]), combine([c["outcome"] for c in smaller])
    out["6"] = {"no_value": {"clauses": clauses, "outcome": first},
                "smaller_in_i0": {"clauses": smaller, "outcome": second}, "outcome": combine([first, second])}

    # 7. The Day-4 probe: a pilot measurement, read from the pilot's record.
    pilot = data.pilot or {}
    seven = pilot.get("prediction_7")
    out["7"] = {"source": "the Gen-DFL pilot's gradient probe (a pilot measurement, not a simulated result)",
                "record": seven, "outcome": (seven or {}).get("outcome", "not checked")}

    # 8. At 25%, G2-r vs G0 is not "adds value" in any fixed-layout cell (flat counts as not "adds value").
    items = []
    for cell in data.cells("fixed"):
        record = find(q3_rows, cell, P25)
        verdict = (record or {}).get("g2r", {}).get("verdict")
        items.append({"cell": cell, "verdict": verdict})
    checked = [i for i in items if i["verdict"] not in (None, NOT_RUN)]
    out["8"] = {"clauses": items, "outcome": "not checked" if not checked else
                "contradicted" if any(i["verdict"] == "adds value" for i in checked) else "confirmed"}
    return out


def cells_difference(data, layout, cell_a, set_a, cell_b, set_b, setting, statistic, pair):
    """statistic(cell_a) - statistic(cell_b) at one fleet, paired by replication (and by storm, through the analysis
    sets), on the same resamples."""
    group_a, group_b = data.group(layout, cell_a, setting, set_a), data.group(layout, cell_b, setting, set_b)
    if group_a is None or group_b is None or not (group_a.has(*pair) and group_b.has(*pair)):
        return None
    policies = (*REFERENCE_POLICIES, *pair)
    replications = sorted(set(group_a.replications(*policies)) & set(group_b.replications(*policies)))
    if len(replications) < 2:
        return None
    weights = replication_bootstrap(len(replications))
    values = statistic(Sums(group_a, replications, weights)) - statistic(Sums(group_b, replications, weights))
    return {**entry(values, len(replications)), "replications": len(replications)}


def q4_p_value(data, cell, setting, key):
    """Two-sided cluster-bootstrap p-value (10,000 replication resamples, seed 0) of a rolling cell-minus-B0
    headline difference."""
    pair = dict((k, p) for k, p, _ in headline_kinds("rolling"))[key]
    kind = dict((k, kd) for k, _, kd in headline_kinds("rolling"))[key]
    group_x = data.group("rolling", cell, setting, MAIN)
    group_b = data.group("rolling", "B0", setting, base_set(cell))
    policies = (*REFERENCE_POLICIES, *pair)
    replications = sorted(set(group_x.replications(*policies)) & set(group_b.replications(*policies)))
    weights = replication_bootstrap(len(replications), P_VALUE_RESAMPLES)
    if kind == "ceiling":
        statistic = ceiling
    elif kind == "q1":
        statistic = lambda S: p_tail(S, pair[0]) - p_tail(S, pair[1])  # noqa: E731
    else:
        statistic = lambda S: p_mean(S, pair[0]) - p_mean(S, pair[1])  # noqa: E731
    values = statistic(Sums(group_x, replications, weights)) - statistic(Sums(group_b, replications, weights))
    return bootstrap_p_value(values)


# ---------------------------------------------------------------------------------------------------------------
# The inference check, failures, runtime and deviations
# ---------------------------------------------------------------------------------------------------------------

def clopper_pearson(successes, trials, level=0.95):
    if trials == 0:
        return None
    tail = (1 - level) / 2
    low = 0.0 if successes == 0 else float(stats.beta.ppf(tail, successes, trials - successes + 1))
    high = 1.0 if successes == trials else float(stats.beta.ppf(1 - tail, successes + 1, trials - successes))
    return [low, high]


def inference_check(data):
    """B0's realized-label P intervals against the same-storm P_PF (a) and B0's pooled P_PF (b), with Clopper-Pearson
    intervals over the replications; pseudo-realization coverage of (a); the quantile - storm_scenarios paired
    interval; the three-storm concentration of the gap per replication. Descriptive, with no decision rule."""
    rows = [r for r in data.inference if r["setting"] == "primary" and r["analysis_set"] == MAIN]
    if not rows:
        return {"status": NOT_RUN}
    group = data.group("rolling", "B0", "primary", MAIN)
    policies = sorted({r["policy"] for r in rows if r["statistic"] == "P"})
    out = {"policies": {}, "replications": len({r["replication"] for r in rows})}
    for name in policies:
        chosen = sorted((r for r in rows if r["statistic"] == "P" and r["policy"] == name),
                        key=lambda r: int(r["replication"]))
        reps = [int(r["replication"]) for r in chosen]
        replications = group.replications(*REFERENCE_POLICIES, name)
        pooled_target = point(p_pf(pooled(group, replications), name)) if replications else None
        realized = np.array([number(r["realized"]) for r in chosen])
        low = np.array([number(r["realized_lo"]) for r in chosen])
        high = np.array([number(r["realized_hi"]) for r in chosen])
        population = np.array([number(r["population"]) for r in chosen])
        covered_a = int(np.sum((low <= population) & (population <= high)))
        covered_b = int(np.sum((low <= pooled_target) & (pooled_target <= high))) if pooled_target is not None else None
        pseudo = pseudo_coverage(chosen)
        out["policies"][name] = {
            "replications": len(chosen), "replication_ids": reps,
            "mean_realized_p": float(np.mean(realized)), "mean_same_storm_p_pf": float(np.mean(population)),
            "pooled_p_pf": pooled_target, "mean_interval_width": float(np.mean(high - low)),
            "coverage_same_storm": {"covered": covered_a, "share": covered_a / len(chosen),
                                    "clopper_pearson": clopper_pearson(covered_a, len(chosen))},
            "coverage_pooled": None if covered_b is None else {
                "covered": covered_b, "share": covered_b / len(chosen),
                "clopper_pearson": clopper_pearson(covered_b, len(chosen))},
            "pseudo_realizations": pseudo,
            "per_replication": [{"replication": r, "realized": float(v), "interval": [float(a), float(b)],
                                 "same_storm_p_pf": float(t)}
                                for r, v, a, b, t in zip(reps, realized, low, high, population)]}
    pair_rows = sorted((r for r in rows if r["statistic"] == "P_difference"), key=lambda r: int(r["replication"]))
    if pair_rows:
        low = np.array([number(r["realized_lo"]) for r in pair_rows])
        high = np.array([number(r["realized_hi"]) for r in pair_rows])
        population = np.array([number(r["population"]) for r in pair_rows])
        excludes = (low > 0) | (high < 0)
        covered = int(np.sum((low <= population) & (population <= high)))
        out["paired_difference"] = {
            "pair": pair_rows[0]["policy"], "replications": len(pair_rows),
            "per_replication": [{"replication": int(r["replication"]), "realized": number(r["realized"]),
                                 "interval": [float(a), float(b)], "population": float(t)}
                                for r, a, b, t in zip(pair_rows, low, high, population)],
            "coverage": {"covered": covered, "share": covered / len(pair_rows),
                         "clopper_pearson": clopper_pearson(covered, len(pair_rows))},
            "excludes_zero": {"population_positive": {"replications": int(np.sum(population > 0)),
                                                      "excluding_zero": int(np.sum(excludes & (population > 0)))},
                              "population_negative": {"replications": int(np.sum(population < 0)),
                                                      "excluding_zero": int(np.sum(excludes & (population < 0)))},
                              "population_zero": {"replications": int(np.sum(population == 0)),
                                                  "excluding_zero": int(np.sum(excludes & (population == 0)))}},
            "pseudo_realizations": pseudo_coverage(pair_rows, excludes_zero=True)}
    shares = group.set_value("top3_gap_share", group.replications(O)) if group else np.array([])
    out["three_storm_gap_share"] = {"per_replication": [None if not math.isfinite(v) else float(v) for v in shares],
                                    "median": nanmedian(shares),
                                    "min": float(np.nanmin(shares)) if len(shares) else None,
                                    "max": float(np.nanmax(shares)) if len(shares) else None}
    return out


def pseudo_coverage(rows, excludes_zero=False):
    """Coverage of the same-storm target over each replication's pseudo-realizations: sum covered / sum defined,
    with a widened cluster-bootstrap interval over replications."""
    covered = np.array([number(r["pseudo_covered"]) for r in rows])
    defined = np.array([number(r["pseudo_defined"]) for r in rows])
    weights = replication_bootstrap(len(rows))
    out = {"covered": int(np.nansum(covered)), "defined": int(np.nansum(defined)),
           "share": entry(by_draw(weights @ covered, weights @ defined), len(rows))}
    if excludes_zero:
        excluding = np.array([number(r["pseudo_excludes_zero"]) for r in rows])
        out["excluding_zero_share"] = entry(by_draw(weights @ excluding, weights @ defined), len(rows))
    return out


def failures(data):
    """Arm failures per layout and cell, from the replication log (contrasts with a failed arm use the
    replications in which both arms ran)."""
    out = defaultdict(lambda: {"replications": 0, "failed_arms": Counter(), "failures": []})
    for record in data.log:
        key = f"{record['layout']} {record['cell']}"
        out[key]["replications"] += 1
        failed = (record.get("arms") or {}).get("failed") or {}
        items = failed.items() if isinstance(failed, dict) else [(item, "") for item in failed]
        for arm, message in items:
            out[key]["failed_arms"][arm] += 1
            out[key]["failures"].append({"replication": record["replication"], "arm": arm,
                                         "message": str(message)[:300]})
    return {key: {**value, "failed_arms": dict(value["failed_arms"])} for key, value in out.items()}


def describe_seconds(values):
    values = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    if not len(values):
        return None
    return {"count": int(len(values)), "mean": float(values.mean()), "median": float(np.median(values)),
            "max": float(values.max()), "total": float(values.sum())}


def runtime_table(data):
    """Seconds per replication by stage; planning seconds per storm for each solver and scenario count; training
    and planning seconds per generator arm."""
    stages, arms, planning, arm_timing = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for record in data.runtime:
        cell = f"{record['layout']} {record['cell']}"
        for stage, seconds in (record.get("seconds") or {}).items():
            stages[(cell, stage)].append(seconds)
        for arm, seconds in (record.get("arms_seconds") or {}).items():
            arms[(record["layout"], arm)].append(seconds)
        for item in record.get("planning") or []:
            band = "up to 40 counties" if item.get("counties", 0) <= 40 else "above 40 counties"
            planning[(record["layout"], "cvar_lp", item.get("s_ref"), band)].append(item.get("cvar_lp"))
            planning[(record["layout"], "references", item.get("s_ref"), band)].append(item.get("references"))
        for item in record.get("arm_timing") or []:
            arm_timing[(item.get("arm"), item.get("kind"), item.get("scenarios"))].append(item.get("seconds"))
    return {
        "per_replication_by_stage": [{"cell": cell, "stage": stage, **describe_seconds(values)}
                                     for (cell, stage), values in stages.items() if describe_seconds(values)],
        "per_arm_seconds_per_replication": [{"layout": layout, "arm": arm, **describe_seconds(values)}
                                            for (layout, arm), values in arms.items() if describe_seconds(values)],
        "planning_seconds_per_storm": [{"layout": layout, "solver": solver, "s_ref": s_ref, "band": band,
                                        **describe_seconds(values)}
                                       for (layout, solver, s_ref, band), values in planning.items()
                                       if describe_seconds(values)],
        "arm_seconds_per_storm_or_fit": [{"arm": arm, "kind": kind, "scenarios": scenarios,
                                          **describe_seconds(values)}
                                         for (arm, kind, scenarios), values in arm_timing.items()
                                         if describe_seconds(values)],
    }


def deviations(data):
    """The recorded deviations, plus those computed from the inputs."""
    out = [dict(item) for item in RECORDED_DEVIATIONS]
    record = (data.blocks.get("fixed") or {}).get("pilot_record") or {}
    for difference in record.get("differences") or []:
        out.append({"id": "launch-differs-from-pilot", "text": difference,
                    "affects": "the fixed-layout runs"})
    size = sum((data.folder / name).stat().st_size for name in run.AGGREGATE_FILES if (data.folder / name).exists())
    if size > AGGREGATE_LIMIT_BYTES:
        out.append({"id": "aggregate-size", "text": f"The committed aggregates hold {size / 2**20:.1f} MB, above the "
                    f"plan's estimate of 10 MB.", "affects": "no result"})
    real = data.folder / "real_gendfl.json"
    if real.exists():
        for item in json.loads(real.read_text()).get("deviations", []):
            out.append({**item, "affects": item.get("affects", "the exploratory run on the real storms")})
    return out


def fidelity(data):
    """The fidelity check (the patched pipeline once on the real table, every policy's P against the saved main run;
    reported, not gated), from results/simulation/fidelity.json when it is committed."""
    path = data.folder / "fidelity.json"
    if not path.exists():
        return {"status": NOT_RUN}
    report = json.loads(path.read_text())
    differences = [abs(row["difference"]) for row in report["policies"]]
    return {"test_storms": report.get("test_storms"), "policies": report["policies"],
            "largest_absolute_difference": max(differences) if differences else None,
            "seasons_with_changed_selections": sorted(report.get("changed_selections") or {}),
            "provenance": report.get("provenance"), "sha256": regression.sha256(path)}


def determinism(data):
    """The determinism reruns (one replication per cell, from its harness's checkout, byte-identical outputs), from
    results/simulation/determinism.json when it is committed."""
    path = data.folder / "determinism.json"
    if not path.exists():
        return {"status": NOT_RUN}
    record = json.loads(path.read_text())
    layouts = {layout: {"commit": entry.get("commit"), "cells_checked": entry.get("cells_checked"),
                        "cells_planned": entry.get("cells_planned"), "all_identical": entry.get("all_identical"),
                        "identical": {cell: item["identical"] for cell, item in entry.get("cells", {}).items()}}
               for layout, entry in (record.get("layouts") or {}).items()}
    return {"execution": record.get("execution"), "layouts": layouts, "notes": record.get("notes"),
            "sha256": regression.sha256(path)}


def real_storms(data):
    """The exploratory run on the real storms (results/simulation/real_gendfl.json), summarized: no decision rule."""
    path = data.folder / "real_gendfl.json"
    if not path.exists():
        return {"status": NOT_RUN}
    record = json.loads(path.read_text())
    settings = {}
    for setting, scores in (record.get("settings") or {}).items():
        settings[setting] = {
            "test_storms": scores.get("test_storms"),
            "policies": {name: {key: value for key, value in entry.items()
                                if key in ("prescriptiveness", "prescriptiveness_95ci", "mean_storm_loss",
                                           "tail_loss_cvar80", "tail_loss_cvar90")}
                         for name, entry in (scores.get("policies") or {}).items()},
            "paired_differences": scores.get("paired_differences"), "incomplete_plans": scores.get("incomplete_plans")}
    return {"status": record.get("status"), "complete": record.get("complete"), "smoke": record.get("smoke"),
            "checks": record.get("checks"), "frozen": record.get("frozen"), "failures": record.get("failures"),
            "settings": settings, "sha256": regression.sha256(path)}


def shrinkage(data):
    out = {}
    for layout, block in data.blocks.items():
        replications = {cell: info["replications"] for cell, info in block["cells"].items()}
        out[layout] = {"steps_applied": block.get("shrinkage_steps", []), "replications": replications,
                       "s_ref": block.get("draws", {}).get("s_ref"), "s_gen": block.get("s_gen"),
                       "arms": block.get("arms"), "g2s_25pct": block.get("g2s_25pct")}
    return out


def coverage_counts(data):
    """Replications present per layout, cell and fleet against the block's planned count."""
    out = []
    for layout in data.blocks:
        for cell in data.cells(layout):
            planned = data.blocks[layout]["cells"][cell]["replications"]
            for setting in data.fleets(layout, cell):
                group = data.group(layout, cell, setting)
                present = len(group.replications(O)) if group else 0
                out.append({"layout": layout, "cell": cell, "fleet": FLEET_NAMES[setting], "planned": planned,
                            "present": present})
    return out


# ---------------------------------------------------------------------------------------------------------------
# Checks against the per-replication files
# ---------------------------------------------------------------------------------------------------------------

CHECKED_SUMS = ("mean", "cvar_80", "cvar_90", "cvar_95", "shortage", "share_short", "any_short", "idle", "held_back",
                "regret_cvar_90", "realized_loss")


def relative_difference(a, b):
    if (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b))):
        return 0.0
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return math.inf
    return abs(a - b) / max(1.0, abs(b))


INFERENCE_FIELDS = ("storms", "realized", "realized_lo", "realized_hi", "population", "pseudo_realizations",
                    "pseudo_defined", "pseudo_covered", "pseudo_excludes_zero")


def expected_row(row, chosen, storm_level, unconditional, tails):
    """The aggregate columns of one row recomputed from its replication's storm-level rows (``chosen``: the policy's
    rows in the set; ``storm_level`` and ``unconditional``: the set's perfect-foresight and covariate-free rows) and
    the storm tails its replication.json stores."""
    expected = {"storms": float(len(chosen))}
    for field in CHECKED_SUMS:
        values = [number(s[field]) for s in chosen]
        expected[f"sum_{field}"] = math.nan if any(math.isnan(v) for v in values) else float(sum(values))
    expected["sum_weighted_mean"] = float(sum(
        number(s["mean"]) / max(number(s["fleet"]), number(s["expected_demand"]))
        for s in chosen if max(number(s["fleet"]), number(s["expected_demand"])) > 0))
    realized = np.array([number(s["realized_loss"]) for s in chosen])
    if len(realized) and np.isfinite(realized).all():
        weights = np.full(len(realized), 1 / len(realized))
        for level, name in ((0.8, "realized_tail_80"), (0.9, "realized_tail_90")):
            expected[name] = float(cvar(realized, weights, level))
    for level in (80, 90):
        for suffix in ("", "_effective_storms"):
            key = f"cvar_{level}{suffix}"
            if key in tails:
                expected[f"storm_tail_{level}{suffix}"] = math.nan if tails[key] is None else float(tails[key])
    for alpha in (10, 100):
        values = sorted((v for v in (number(s[f"relative_regret_{alpha}"]) for s in chosen) if math.isfinite(v)),
                        reverse=True)
        defined = row["policy"] != O
        expected[f"sum_relative_regret_{alpha}"] = float(sum(values)) if defined else math.nan
        expected[f"storms_relative_regret_{alpha}"] = float(len(values)) if defined else math.nan
        for k in range(3):
            expected[f"relative_regret_{alpha}_largest_{k + 1}"] = (values[k] if defined and k < len(values)
                                                                    else math.nan)
    fleets = np.array([number(s["fleet"]) for s in storm_level])
    demand = np.array([number(s["realized_demand"]) for s in storm_level])
    expected["binding_storms"] = float(np.sum(demand > fleets))
    expected["sum_p_demand_above_fleet"] = float(sum(number(s["p_demand_above_fleet"]) for s in storm_level))
    ratios = [number(s["expected_demand_over_fleet"]) for s in storm_level]
    expected["median_expected_demand_over_fleet"] = float(np.median(ratios)) if ratios else math.nan
    gaps = np.sort([number(a["realized_loss"]) - number(b["realized_loss"])
                    for a, b in zip(unconditional, storm_level, strict=True)])[::-1]
    expected["top3_gap_share"] = (float(gaps[:3].sum() / gaps.sum()) if len(gaps) and gaps.sum() > run.GAP_TOLERANCE
                                  else math.nan)
    return expected


def check_runs(data, runs=None):
    """Recompute every aggregate column of each replication's rows from its storms.csv.gz (storm counts, summed
    metrics, the weighted mean, the realized storm tails, the relative-regret sums, counts and three largest values,
    and the per-set binding count, P(D > B) sum, median E[D]/B and three-storm gap share), compare the storm tails and
    their effective storm counts with its replication.json, and compare its inference_b0.csv.gz rows with the
    replication.json's inference records. Folders absent from this checkout are counted, not checked."""
    runs = Path(runs) if runs else data.folder / "runs"
    groups = defaultdict(list)
    for group in data.groups.values():
        for policy, by_replication in group.rows.items():
            for replication, row in by_replication.items():
                groups[(row["layout"], row["cell"], replication)].append(row)
    inference = defaultdict(list)
    for row in data.inference:
        inference[(row["layout"], row["cell"], int(row["replication"]))].append(row)
    result = {"replications_checked": 0, "replications_missing": 0, "rows_checked": 0, "inference_rows_checked": 0,
              "max_relative_difference": 0.0, "mismatches": []}

    def compare(where, field, aggregate, value):
        difference = relative_difference(aggregate, value)
        result["max_relative_difference"] = max(result["max_relative_difference"], difference)
        if difference > 1e-9:
            result["mismatches"].append({**where, "field": field, "aggregate": aggregate, "recomputed": value})

    for (layout, cell, replication), rows in sorted(groups.items()):
        folder = runs / layout / cell / str(replication)
        if not (folder / "storms.csv.gz").exists() or not (folder / "replication.json").exists():
            result["replications_missing"] += 1
            continue
        record = json.loads((folder / "replication.json").read_text())
        name = f"{layout} {cell} {replication}"
        if record["config_hash"] != rows[0]["config_hash"]:
            result["mismatches"].append({"replication": name, "field": "config_hash"})
            continue
        storms = run.read_gzip_csv(folder / "storms.csv.gz")
        result["replications_checked"] += 1
        members = defaultdict(list)
        for storm in storms:
            for set_name in run.ANALYSIS_SETS:
                if storm.get(set_name) == "1":
                    members[(storm["setting"], set_name, storm["policy"])].append(storm)
        for row in rows:
            setting, set_name, policy = row["setting"], row["analysis_set"], row["policy"]
            tails = record.get("storm_tails", {}).get(setting, {}).get(set_name, {}).get(policy, {})
            expected = expected_row(row, members[(setting, set_name, policy)], members[(setting, set_name, O)],
                                    members[(setting, set_name, U)], tails)
            result["rows_checked"] += 1
            where = {"replication": name, "setting": setting, "analysis_set": set_name, "policy": policy}
            for field, value in expected.items():
                compare(where, field, number(row.get(field)), value)
        stored = {(item["statistic"], item["policy"]): item for item in record.get("inference") or []}
        for row in inference.get((layout, cell, replication), []):
            item = stored.get((row["statistic"], row["policy"]))
            where = {"replication": name, "statistic": row["statistic"], "policy": row["policy"]}
            if item is None:
                result["mismatches"].append({**where, "field": "inference record missing"})
                continue
            result["inference_rows_checked"] += 1
            for field in INFERENCE_FIELDS:
                value = item.get(field)
                compare(where, field, number(row.get(field)), math.nan if value is None else float(value))
    result["mismatches"] = result["mismatches"][:200]
    return result


# ---------------------------------------------------------------------------------------------------------------
# The summary
# ---------------------------------------------------------------------------------------------------------------

def provenance(data, allow_uncommitted):
    try:
        commit = run.git("rev-parse", "HEAD").strip()
        dirty = run.git("status", "--porcelain", "--", "storm_join").strip().splitlines()
    except (OSError, subprocess.SubprocessError) as error:
        if not allow_uncommitted:
            raise SystemExit(f"git is needed to record the summary's commit ({error})")
        commit, dirty = None, ["(git unavailable)"]
    code_changes = [line for line in dirty if line[3:].endswith(".py")]
    if code_changes and not allow_uncommitted:
        raise SystemExit("storm_join/*.py has uncommitted changes; commit first, or pass --allow-uncommitted for a "
                         "development run")
    sources = {path.name: regression.sha256(path) for path in sorted(run.PACKAGE.glob("simulation*.py"))}
    return {"commit": commit, "uncommitted_code": code_changes, "plan_sha256": regression.sha256(run.PLAN),
            "calibration_sha256": regression.sha256(data.calibration_path),
            "configuration_hashes": data.hashes, "code_sha256": run.code_sha256(), "sources_sha256": sources,
            "real_inputs": data.calibration.get("inputs"),
            "pilot_record": None if data.pilot_record_path is None else {
                "path": run.display_path(data.pilot_record_path),
                "sha256": regression.sha256(data.pilot_record_path)},
            "aggregates_sha256": {name: regression.sha256(data.folder / name) for name in run.AGGREGATE_FILES
                                  if (data.folder / name).exists()},
            "environment": run.recorded_environment(run.PACKAGES)}


def build(data, check=None, allow_uncommitted=False):
    results = {"q1": q1(data), "q2": q2(data), "q3": q3(data)}
    results["q4"] = q4(data)
    results["predictions"] = predictions(data, results)
    summary = {
        "kind": "simulation_summary", "plan": "storm_join/simulation_plan.md",
        "rules": {"delta": DELTA, "flat_share": FLAT_SHARE, "bootstrap": {"resamples": RESAMPLES, "seed": SEED,
                  "unit": "replication", "interval": "percentile, widened by t_{R-1,0.975} / (1.96 sqrt((R-1)/R))"},
                  "p_values": {"resamples": P_VALUE_RESAMPLES, "seed": SEED, "holm_alpha": HOLM_ALPHA}},
        "coverage": coverage_counts(data), "excluded_rows": {" ".join(k): v for k, v in data.excluded.items()},
        "shrinkage": shrinkage(data),
        "policies": {f"{layout} {cell} {FLEET_NAMES[setting]}": policy_table(group)
                     for layout in data.blocks for cell, setting, group in cell_fleets(data, layout)},
        **results,
        "inference_check": inference_check(data), "failures": failures(data), "runtime": runtime_table(data),
        "pilot": pilot_summary(data), "fidelity_check": fidelity(data), "determinism": determinism(data),
        "real_storms": real_storms(data),
        "deviations": deviations(data),
        "checks_against_replication_files": check,
        "provenance": provenance(data, allow_uncommitted),
    }
    return summary


def pilot_summary(data):
    if not data.pilot:
        return None
    record = data.pilot
    keys = ("frozen_betas", "stop_rule", "arms_after_stop_rule", "prediction_7", "launch", "replications",
            "complete")
    out = {key: record.get(key) for key in keys if key in record}
    probe = record.get("probe") or {}
    out["probe"] = {key: probe.get(key) for key in ("zero_shares", "g2s_25pct") if key in probe}
    return out


def write_summary(summary, path):
    run.write_atomic(path, run.json_text(summary))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=SIMULATION_RESULTS)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--pilot-record", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None,
                        help="default: FOLDER/simulation_summary.json")
    parser.add_argument("--check-runs", action="store_true",
                        help="recompute the aggregate rows from the per-replication folders under FOLDER/runs")
    parser.add_argument("--allow-uncommitted", action="store_true", help="development runs only")
    args = parser.parse_args(argv)
    data = load(args.folder, args.calibration, args.pilot_record)
    check = check_runs(data) if args.check_runs else None
    if check is not None:
        print(f"checked {check['replications_checked']} replications ({check['rows_checked']} rows, "
              f"{check['inference_rows_checked']} inference rows), "
              f"{check['replications_missing']} without a local folder; max relative difference "
              f"{check['max_relative_difference']:.3g}; {len(check['mismatches'])} mismatches", flush=True)
    summary = build(data, check, args.allow_uncommitted)
    output = args.output or args.folder / "simulation_summary.json"
    write_summary(summary, output)
    print(f"wrote {output}", flush=True)
    for line in headline_lines(summary):
        print(line)


def headline_lines(summary):
    lines = ["Q1 ceiling and cvar_90 vs storm_scenarios:"]
    for item in summary["q1"]["headline"]:
        lines.append(f"  {item['cell']:>3} {item['fleet']:>4}: ceiling {item['ceiling']}; {item['verdict']}")
    lines.append("Q2:")
    for item in summary["q2"]["cells"]:
        lines.append(f"  {item['cell']:>3} {item['fleet']:>4}: {item['verdict']}")
    overall = summary["q3"].get("overall")
    if overall:
        lines.append(f"Q3: {overall['answer']}")
    lines.append("Predictions: " + ", ".join(f"{key} {value['outcome']}"
                                             for key, value in summary["predictions"].items()))
    return lines


if __name__ == "__main__":
    main()
