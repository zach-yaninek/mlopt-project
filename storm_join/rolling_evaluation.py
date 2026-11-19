"""Season-by-season evaluation of crew allocation policies on rolling origins.

Run from the project root with `python -m storm_join.rolling_evaluation`.
Each test season from 2018 through 2025 is scored once, with every model
fitted on all earlier seasons. Hyperparameters are chosen under the primary
setting on the season just before it, using models fitted on the seasons
before that. The protocol, settings, policies, and grids were fixed before any
results were seen.

Settings define the decision problem:
- primary: each storm's fleet is 25% of its decision-time demand forecast
  (Ridge on fractions out), with shortage cost 4, idle cost 1, and 1,000
  customers per crew;
- fleets of 10%, 50%, and 100% of the forecast;
- shortage-to-idle ratios of 2 and 9;
- the fixed 25-crew fleet at 500, 1,000, and 2,000 customers per crew. With a
  fleet scaled to the forecast, customers per crew only rescales every loss,
  so it is varied with the fixed fleet alone.

Policies:
- unconditional: every county gets the pooled storm-balanced distribution of
  excess demand, the P = 0 anchor;
- size_only: the pooled distribution of fractions out times customers served;
- practitioner: the fleet split by customers served times 34-knot overlap;
- ridge and quantile: the Ridge point forecast, or the linear quantile
  regression forecast at the critical fractile, scaled down in proportion
  when it exceeds the fleet;
- knn, tree, rf: expected-loss allocation over Lecture 10 neighbor weights;
- storm_scenarios: expected-loss allocation over joint scenarios built from
  every earlier storm, weighted by how closely its counties match;
- cvar_80, cvar_90, cvar_95: the minimum-CVaR allocation of the storm's total
  loss over the same joint scenarios;
- robust: the Bertsimas-Sim budgeted robust allocation around each county's
  scenario mean and 90th percentile;
- oracle: perfect foresight on scored counties.
When the fleet is scarce, the risk programs have many optimal plans; a risk
plan is replaced by the expected-loss plan whenever that plan is optimal for
the risk objective too, so ties never depend on roster order or solver pivots.
The primary setting also traces the mean-CVaR frontier at the 90% level and
solves integer-crew versions with their runtimes.

P is (U - L) / (U - O) for mean storm losses L, U (unconditional), and O
(oracle). The tail metric is the mean loss of the costliest 20% of test
storms, also computed for regret L - O, since much of a scarce fleet's tail
loss is shortage no plan can avoid. Intervals resample whole test storms,
paired across policies.
"""

# The text above is saved as the summary's protocol. A pre-registered forecast candidate (--candidate C1-C5,
# forecast_candidates_plan.json) changes the forecasts behind the policies, never the fleets, which always come
# from the 11-feature Ridge. C1-C3 append columns to the linear design (ridge and quantile) and the neighbor design
# (knn, tree, rf and the joint scenarios); C4-C5 change only the ridge slot, to a log1p Ridge. Every run also
# writes rolling_forecasts.csv and rolling_reference_crews.csv, the unconditional, size_only and practitioner crews
# of every setting, against which a candidate run checks those plans county by county. A candidate run, and a
# no-candidate run under results/candidates, records its provenance in the summary.
#
# By default a run uses the adopted design (regression.ADOPTED_CANDIDATE, C3): the ridge and quantile plans use its
# linear design and the neighbor plans and joint scenarios its neighbor design, exactly as the candidate's own run
# did, while fleets stay on the 11-feature base Ridge with selections[*]['ridge'], checked in every season;
# selections[*]['ridge_candidate'] is the adopted linear design's Ridge behind the ridge plan. Such a run records the
# design under 'design' and its provenance, and never reads results/candidates. --original runs the pre-adoption
# 11-feature design (the pre-registered evaluation's no-candidate baseline) and keeps that run's format; it writes
# outside storm_join/results or into results/candidates/baseline, never into a folder of the adopted outputs.
#
# Fleet-sizing variants (fleet_sizing_plan.md) change how the forecast-scaled fleets are sized and nothing else.
# --fleet-forecast adopted sizes them from Season.point_fraction, the adopted design's Ridge behind the ridge plan
# (candidate_fraction in rolling_forecasts.csv), instead of the base Ridge, and --fleet-scale multiplies every such
# fleet; the fixed-fleet settings are unchanged, and hyperparameters are chosen under the variant's own primary
# fleets. A variant runs on the adopted design only (--original and --candidate refuse it), writes inside
# results/fleet_sizing or outside storm_join/results, and records a 'fleet_sizing' block in its summary; the main
# pipeline never reads it, and no default run writes into results/fleet_sizing. The defaults (the base Ridge at scale
# 1) leave every output unchanged. `python -m storm_join.fleet_sizing` runs the plan's variants and compares them.

import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .allocation_backtest import (
    CUSTOMERS_PER_CREW, expected_loss_dispatch, forecast_design, group_rosters, ridge_fraction_forecast,
    scenario_distributions,
)
from .baselines import (
    capped_dispatch, fleet_budgets, practitioner_dispatch, quantile_fraction_forecast, select_quantile_alpha,
    storm_slices,
)
from .joint_scenarios import storm_scenarios
from .neighbor_prediction import GRIDS, feature_views, fit_weights, write_csv
from . import regression
from .regression import (
    FEATURE_NAMES, RESULTS, Design, Log1pRidge, capped_excess, exclusion_reason, exposure_array, modeling_arrays,
)
from .risk_allocation import (
    MIP_RELATIVE_GAP, MIP_TIME_LIMIT, budgeted_robust_allocation, cvar, integer_expected_loss_allocation,
    mean_cvar_allocation, scenario_losses,
)


TEST_SEASONS = range(2018, 2026)
SCENARIO_BANDWIDTHS = (None, 2.0, 1.0, 0.5)
RISK_TIE_TOLERANCE = 1e-7
ROBUST_GAMMAS = (1, 2, 4, 8)
CVAR_LEVELS = {"cvar_80": 0.8, "cvar_90": 0.9, "cvar_95": 0.95}
FRONTIER_LEVEL = 0.9
RISK_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
TAIL_LEVEL = 0.8
BOOTSTRAP_DRAWS = 2000
SEED = 0
POLICIES = ("unconditional", "size_only", "practitioner", "ridge", "quantile", *GRIDS, "storm_scenarios",
            *CVAR_LEVELS, "robust")
# A candidate run must reproduce these no-candidate quantities exactly (protocol item 1).
REFERENCE_POLICIES = ("unconditional", "size_only", "practitioner")
REFERENCE_CREW_COLUMNS = tuple(f"{name}_crews" for name in REFERENCE_POLICIES)
BASELINE_STORM_COLUMNS = ("roster_counties", "scored_counties", "fleet", "realized_demand", "oracle_loss",
                          *(f"{name}_{field}" for name in REFERENCE_POLICIES for field in ("loss", "unscored_share")))
BASELINE_COUNTY_COLUMNS = ("customers_served", "scored", "observed_excess_customers_out", *REFERENCE_CREW_COLUMNS)
# The reference plans' crews in every setting, keyed by setting, season, storm and county; rolling_counties.csv
# holds the primary setting only.
REFERENCE_CREWS_FILE = "rolling_reference_crews.csv"
REFERENCE_CREW_KEYS = ("setting", "season", "storm_id", "fips_code")
BASELINE_FILES = ("rolling_storms.csv", "rolling_counties.csv", REFERENCE_CREWS_FILE)
BASELINE_TOLERANCE = 1e-9
# The forecasts a fleet can be sized from: the 11-feature base Ridge (the problem definition) or the adopted design's
# Ridge behind the ridge plan, in a fleet-sizing variant of fleet_sizing_plan.md.
BASE_FLEETS, ADOPTED_FLEETS = "base", "adopted"
FLEET_FORECASTS = (BASE_FLEETS, ADOPTED_FLEETS)
FLEET_SIZING_PLAN = "storm_join/fleet_sizing_plan.md"
FLEET_SIZING_PLAN_FILE = Path(__file__).resolve().parent / "fleet_sizing_plan.md"


@dataclass(frozen=True)
class Setting:
    """One decision problem: how each storm's fleet is sized, and the loss parameters."""

    name: str
    fleet_fraction: float | None
    fixed_fleet: float | None
    shortage: float
    idle: float
    customers_per_crew: float

    @property
    def fractile(self):
        return self.shortage / (self.shortage + self.idle)


PRIMARY = Setting("primary", 0.25, None, 4.0, 1.0, 1000.0)


@dataclass(frozen=True)
class Fleets:
    """How the forecast-scaled fleets are sized: ``scale`` times the setting's fraction of a forecast of the storm's
    total demand, the 11-feature base Ridge ('base') or the adopted design's Ridge behind the ridge plan ('adopted').
    Anything but the base Ridge at scale 1 is a fleet-sizing variant."""

    forecast: str = BASE_FLEETS
    scale: float = 1.0

    def __post_init__(self):
        if self.forecast not in FLEET_FORECASTS:
            raise ValueError(f"Unknown fleet forecast {self.forecast!r}; choose from {list(FLEET_FORECASTS)}")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError(f"The fleet scale must be positive and finite, not {self.scale!r}")

    @property
    def variant(self):
        return self.forecast != BASE_FLEETS or self.scale != 1.0


def requested_fleets(fleet_forecast=BASE_FLEETS, fleet_scale=1.0, candidate=None, design=None):
    """The fleet sizing a run asks for. A variant is evaluated against the adopted design only, so it is refused
    with a candidate or the original design."""
    fleets = Fleets(fleet_forecast, float(fleet_scale))
    if fleets.variant and (regression.candidate_entry(candidate) is not None
                           or regression.resolve_design(design) != regression.ADOPTED):
        raise SystemExit("A fleet-sizing variant (--fleet-forecast adopted or a --fleet-scale other than 1) is "
                         "evaluated against the adopted design only; drop --original and --candidate")
    return fleets


def fleet_sizing_record(fleets):
    """The 'fleet_sizing' block of a variant run's summary."""
    forecast = ("the adopted design's Ridge behind the ridge plan with selections[*]['ridge_candidate'] "
                "(candidate_fraction in rolling_forecasts.csv)" if fleets.forecast == ADOPTED_FLEETS else
                "the 11-feature base Ridge with selections[*]['ridge'] (current_fraction in rolling_forecasts.csv)")
    return {
        "forecast": fleets.forecast, "scale": fleets.scale,
        "fleets": f"each forecast-scaled fleet is fleet_fraction x scale x the summed forecast of the storm's roster "
                  f"in crews, from {forecast}, checked in every season; the fixed-fleet settings are unchanged, and "
                  "hyperparameters are chosen under the variant's own primary fleets",
        "plan": FLEET_SIZING_PLAN, "plan_sha256": regression.sha256(FLEET_SIZING_PLAN_FILE),
        "note": "a fleet-sizing variant of the rolling evaluation; the main pipeline never reads this run, and its P "
                "values cannot be compared with the main run's, since the fleets define the decision problem",
    }


def all_settings():
    """The primary setting first, then one-at-a-time sensitivities around it."""
    return [
        PRIMARY,
        *(Setting(f"fleet_{round(100 * f)}pct", f, None, 4.0, 1.0, 1000.0) for f in (0.10, 0.50, 1.00)),
        *(Setting(f"ratio_{ratio:g}", 0.25, None, ratio, 1.0, 1000.0) for ratio in (2.0, 9.0)),
        *(Setting(f"fixed_25_cpc_{crew}", None, 25.0, 4.0, 1.0, float(crew)) for crew in (500, 1000, 2000)),
    ]


@dataclass(frozen=True)
class DesignArrays:
    """One feature design's fitting and query matrices; ``design`` carries the fitting rows' fills."""

    design: Design
    fit_x: np.ndarray
    query_x: np.ndarray

    def validation(self, rows):
        """Validation features, excess customers out and storm weights under this design and its fills."""
        return modeling_arrays(rows, self.design)


@dataclass
class Block:
    """Fitting rows and the full query rosters they forecast.

    ``fit_x`` and ``query_x`` are the 11-column base design, which sizes every fleet outside a fleet-sizing
    variant. ``linear`` feeds the ridge and quantile forecasts, ``neighbor`` the neighbor weights and joint
    scenarios, and ``point`` the model behind the ridge slot. ``entry`` is the registry entry whose extras they
    append: a candidate's, the adopted candidate's in a main run, or None for the original design, where all three
    are the base design.
    """

    rosters: dict
    rows: list
    sizes: list
    fit_storms: np.ndarray
    fit_x: np.ndarray
    fit_fraction: np.ndarray
    fit_prior: np.ndarray
    fit_crews: np.ndarray
    query_x: np.ndarray
    customers: np.ndarray
    overlap: np.ndarray
    observed: np.ndarray
    base: DesignArrays
    linear: DesignArrays
    neighbor: DesignArrays
    point: DesignArrays
    fit_excess: np.ndarray
    entry: regression.Candidate | None = None
    fills: dict | None = None

    @classmethod
    def build(cls, fit_rows, rosters, scored_rows, entry=None):
        entry = regression.candidate_entry(entry)
        (fit_x, fraction, prior, crews), (query_x, customers) = forecast_design(fit_rows, rosters)
        rows = [row for counties in rosters.values() for row in counties]
        observed = {(row["storm_id"], row["fips_code"]): float(capped_excess(row)) for row in scored_rows}
        base = DesignArrays(Design(), fit_x, query_x)
        wanted = {"linear": (), "neighbor": (), "point": ()} if entry is None else {
            "linear": entry.linear, "neighbor": entry.neighbor, "point": entry.point_design}
        designs, fills = {(): base}, {}
        for role, extras in wanted.items():
            if extras not in designs:
                (extra_fit_x, *_), (extra_query_x, _) = forecast_design(fit_rows, rosters, extras)
                designs[extras] = DesignArrays(Design.fit(fit_rows, extras), extra_fit_x, extra_query_x)
            if designs[extras].design.fills:
                fills[role] = regression.fill_report(designs[extras].design, fit_rows, {"query": rows})
        return cls(
            rosters=rosters, rows=rows, sizes=[len(counties) for counties in rosters.values()],
            fit_storms=np.array([row["storm_id"] for row in fit_rows]), fit_x=fit_x, fit_fraction=fraction,
            fit_prior=prior, fit_crews=crews, query_x=query_x, customers=customers,
            overlap=np.array([float(row["max_34kt_overlap_share"]) for row in rows]),
            observed=np.array([observed.get((row["storm_id"], row["fips_code"]), np.nan) for row in rows]),
            base=base, linear=designs[wanted["linear"]], neighbor=designs[wanted["neighbor"]],
            point=designs[wanted["point"]], fit_excess=np.asarray([capped_excess(row) for row in fit_rows], dtype=float),
            entry=entry, fills=fills,
        )


def per_storm(block, budgets, solve):
    """Concatenate one allocation per storm from ``solve(storm_index, rows, budget)``."""
    allocation = np.zeros(len(block.rows))
    for index, (rows, budget) in enumerate(zip(storm_slices(block.sizes), budgets, strict=True)):
        allocation[rows] = solve(index, rows, budget)
    return allocation


def expected_loss_plan(block, distributions, budgets, setting):
    """Exact expected-loss allocation storm by storm from per-county distributions."""
    distributions = list(distributions)
    return per_storm(block, budgets, lambda _, rows, budget: expected_loss_dispatch(
        distributions[rows], budget=budget, shortage=setting.shortage, idle=setting.idle))


def storm_losses(block, setting, budgets, plans):
    """Realized loss on scored counties, the oracle, and crews sent to unscored counties, per storm."""
    demand = block.observed / setting.customers_per_crew
    results = []
    for index, (rows, budget) in enumerate(zip(storm_slices(block.sizes), budgets, strict=True)):
        counties = block.rows[rows]
        mask = np.isfinite(demand[rows])
        realized = demand[rows][mask]
        result = {
            "storm_id": counties[0]["storm_id"], "storm_name": counties[0]["storm_name"],
            "season": int(counties[0]["season"]), "roster_counties": len(counties),
            "scored_counties": int(mask.sum()), "fleet": float(budget), "realized_demand": float(realized.sum()),
            "oracle_loss": float(setting.shortage * max(realized.sum() - budget, 0)) if mask.any() else None,
        }
        for name, plan in plans.items():
            crews = plan[rows]
            residual = realized - crews[mask]
            result[f"{name}_loss"] = (float(np.sum(setting.shortage * np.maximum(residual, 0)
                                                   + setting.idle * np.maximum(-residual, 0)))
                                      if mask.any() else None)
            result[f"{name}_unscored_share"] = float(crews[~mask].sum() / crews.sum()) if crews.sum() > 0 else 0.0
        results.append(result)
    return results


def mean_scored_loss(results, name):
    scored = [result[f"{name}_loss"] for result in results if result["scored_counties"]]
    return float(np.mean(scored)) if scored else np.inf


class Season:
    """Fitted models and cached forecasts for one fitting block.

    ``budget_fraction`` is the base 11-feature Ridge with choices['ridge']; it sizes every fleet, except in a
    fleet-sizing variant (``fleets``, adopted design only), whose forecast-scaled fleets come from ``sizing_fraction``
    times its scale. The ridge plan stocks ``point_fraction``: the same forecast in the original design, the Ridge on
    the linear design with choices['ridge_candidate'] (C1-C3 and the adopted C3), or the log1p Ridge (C4-C5).
    """

    def __init__(self, block, validation_rows=None, choices=None, fleets=Fleets()):
        if fleets.variant and block.entry is not regression.CANDIDATES[regression.ADOPTED_CANDIDATE]:
            raise ValueError("Fleet-sizing variants run on the adopted design only")
        self.block = block
        self.fleets = fleets
        self.choices = dict(choices or {})
        self.views = feature_views(block.neighbor.fit_x, block.neighbor.query_x)
        self._weights, self._scenarios, self._quantiles = {}, {}, {}
        self.budget_fraction, self.choices["ridge"] = ridge_fraction_forecast(
            block.fit_x, block.fit_fraction, block.fit_prior, validation_rows, block.query_x,
            self.choices.get("ridge"))
        self.point_fraction = self.budget_fraction
        entry = block.entry
        if entry is not None and entry.point == "ridge":
            self.point_fraction, self.choices["ridge_candidate"] = ridge_fraction_forecast(
                block.linear.fit_x, block.fit_fraction, block.fit_prior, validation_rows, block.linear.query_x,
                self.choices.get("ridge_candidate"), design=block.linear.design)
        elif entry is not None:
            self.point_fraction = Log1pRidge.fit(block.point.fit_x, block.fit_excess, block.fit_prior)\
                .predict_fraction(block.point.query_x, block.customers)

    @property
    def ridge_fraction(self):
        """The base Ridge forecast that sizes the fleets outside a fleet-sizing variant (the ridge plan's forecast in
        the original design)."""
        return self.budget_fraction

    @property
    def sizing_fraction(self):
        """The forecast behind the forecast-scaled fleets: the base Ridge, or the adopted design's Ridge behind the
        ridge plan in a variant with fleets from it."""
        return self.point_fraction if self.fleets.forecast == ADOPTED_FLEETS else self.budget_fraction

    def check_base_budgets(self):
        """Fleets must come from the 11-feature base Ridge with choices['ridge'], whatever the design.

        A fleet-sizing variant's fleets come instead from its forecast times its scale: point_fraction, the adopted
        design's Ridge with choices['ridge_candidate'], or the base Ridge. That forecast is refitted here, and every
        forecast-scaled fleet is recomputed from it, storm by storm.
        """
        block = self.block
        if self.fleets.forecast == BASE_FLEETS:
            expected, _ = ridge_fraction_forecast(block.base.fit_x, block.fit_fraction, block.fit_prior, None,
                                                  block.base.query_x, self.choices["ridge"])
            if (block.fit_x.shape[1] != len(FEATURE_NAMES) or block.base.fit_x is not block.fit_x
                    or not np.array_equal(expected, self.budget_fraction)):
                raise AssertionError("Fleets must come from the 11-feature base Ridge")
        else:
            expected, _ = ridge_fraction_forecast(block.linear.fit_x, block.fit_fraction, block.fit_prior, None,
                                                  block.linear.query_x, self.choices["ridge_candidate"],
                                                  design=block.linear.design)
            if (block.entry is not regression.CANDIDATES[regression.ADOPTED_CANDIDATE]
                    or not np.array_equal(expected, self.point_fraction)):
                raise AssertionError("Fleets from the adopted forecast must come from the adopted design's Ridge")
        if not self.fleets.variant:
            return
        customers_out = expected * block.customers
        for setting in all_settings():
            if setting.fixed_fleet is None:
                fleets = [setting.fleet_fraction * self.fleets.scale * customers_out[rows].sum()
                          / setting.customers_per_crew for rows in storm_slices(block.sizes)]
                if not np.allclose(self.budgets(setting), fleets, rtol=1e-12, atol=0):
                    raise AssertionError(f"The {setting.name} fleets must be fleet_fraction x {self.fleets.scale} x "
                                         "the variant's forecast")

    def weights(self, name, parameters):
        key = (name, json.dumps(parameters, sort_keys=True))
        if key not in self._weights:
            self._weights[key] = fit_weights(name, parameters, self.views, self.block.fit_fraction)
        return self._weights[key]

    def scenarios(self, index, rows, bandwidth, customers_per_crew):
        key = (index, bandwidth)
        if key not in self._scenarios:
            neighbor = self.block.neighbor
            self._scenarios[key] = storm_scenarios(self.block.fit_storms, neighbor.fit_x, self.block.fit_fraction,
                                                   neighbor.query_x[rows], self.block.customers[rows],
                                                   bandwidth=bandwidth)
        scenarios = self._scenarios[key]
        return replace(scenarios, demand=scenarios.demand * (CUSTOMERS_PER_CREW / customers_per_crew))

    def quantile_fraction(self, fractile):
        if fractile not in self._quantiles:
            linear = self.block.linear
            self._quantiles[fractile] = quantile_fraction_forecast(
                linear.fit_x, self.block.fit_fraction, self.block.fit_prior, linear.query_x, fractile,
                self.choices["quantile_alpha"])
        return self._quantiles[fractile]

    def rf_fraction(self):
        """The random forest's scenario-weight mean fraction with the chosen parameters, on the neighbor design."""
        return self.weights("rf", self.choices["rf"]) @ self.block.fit_fraction

    def budgets(self, setting):
        """Each storm's fleet. Multiplying by a scale of 1 is exact, so a default run's fleets are the base rule's."""
        if setting.fixed_fleet is not None:
            return np.full(len(self.block.sizes), setting.fixed_fleet)
        forecast = self.sizing_fraction * self.block.customers / setting.customers_per_crew * self.fleets.scale
        return fleet_budgets(forecast, self.block.sizes, setting.fleet_fraction)

    def scaled_customers(self, setting):
        return self.block.customers * (CUSTOMERS_PER_CREW / setting.customers_per_crew)

    def neighbor_plan(self, name, parameters, setting, budgets):
        weights = self.weights(name, parameters)
        return expected_loss_plan(self.block, scenario_distributions(
            self.block.fit_fraction, weights, self.scaled_customers(setting)), budgets, setting)

    def scenario_storm_plan(self, index, rows, bandwidth, setting, budget):
        return expected_loss_dispatch(
            list(self.scenarios(index, rows, bandwidth, setting.customers_per_crew).marginals()), budget=budget,
            shortage=setting.shortage, idle=setting.idle)

    def scenario_plan(self, bandwidth, setting, budgets):
        return per_storm(self.block, budgets, lambda index, rows, budget: self.scenario_storm_plan(
            index, rows, bandwidth, setting, budget))

    def cvar_plan(self, alpha, risk_weight, setting, budgets, integer=False, timings=None, ties=None,
                  statuses=None):
        def solve(index, rows, budget):
            scenarios = self.scenarios(index, rows, self.choices["bandwidth"], setting.customers_per_crew)
            result = mean_cvar_allocation(scenarios.demand, scenarios.probabilities, budget, alpha, risk_weight,
                                          setting.shortage, setting.idle, integer=integer)
            if timings is not None:
                timings.append(result.seconds)
            if statuses is not None:
                statuses.append(result.status)
            if integer:
                return result.crews
            reference = self.scenario_storm_plan(index, rows, self.choices["bandwidth"], setting, budget)
            losses = scenario_losses(reference, scenarios.demand, setting.shortage, setting.idle)
            value = ((1 - risk_weight) * float(scenarios.probabilities @ losses)
                     + risk_weight * cvar(losses, scenarios.probabilities, alpha))
            return tie_broken(result, reference, value, ties)
        return per_storm(self.block, budgets, solve)

    def robust_plan(self, gamma, setting, budgets, ties=None):
        def solve(index, rows, budget):
            scenarios = self.scenarios(index, rows, self.choices["bandwidth"], setting.customers_per_crew)
            mean = scenarios.mean()
            deviation = np.maximum(scenarios.quantile(0.9) - mean, 0)
            result = budgeted_robust_allocation(mean, deviation, budget, gamma, setting.shortage, setting.idle)
            reference = self.scenario_storm_plan(index, rows, self.choices["bandwidth"], setting, budget)
            value = robust_worst_case(reference, mean, deviation, gamma, setting.shortage, setting.idle)
            return tie_broken(result, reference, value, ties)
        return per_storm(self.block, budgets, solve)

    def plans(self, setting):
        """Every policy's allocation under one setting, with the fleet sizes used."""
        block = self.block
        budgets = self.budgets(setting)
        customers = self.scaled_customers(setting)
        everywhere = np.tile(block.fit_prior, (len(block.rows), 1))
        plans = {
            "unconditional": expected_loss_plan(block, scenario_distributions(
                block.fit_crews, everywhere, np.full(len(block.rows), CUSTOMERS_PER_CREW * CUSTOMERS_PER_CREW
                                                     / setting.customers_per_crew)), budgets, setting),
            "size_only": expected_loss_plan(block, scenario_distributions(block.fit_fraction, everywhere, customers),
                                            budgets, setting),
            "practitioner": practitioner_dispatch(block.customers, block.overlap, block.sizes, budgets),
            "ridge": capped_dispatch(self.point_fraction * block.customers / setting.customers_per_crew,
                                     block.sizes, budgets),
            "quantile": capped_dispatch(self.quantile_fraction(setting.fractile) * block.customers
                                        / setting.customers_per_crew, block.sizes, budgets),
        }
        for name in GRIDS:
            plans[name] = self.neighbor_plan(name, self.choices[name], setting, budgets)
        plans["storm_scenarios"] = self.scenario_plan(self.choices["bandwidth"], setting, budgets)
        self.ties = {}
        for name, alpha in CVAR_LEVELS.items():
            self.ties[name] = []
            plans[name] = self.cvar_plan(alpha, 1.0, setting, budgets, ties=self.ties[name])
        self.ties["robust"] = []
        plans["robust"] = self.robust_plan(self.choices["gamma"], setting, budgets, ties=self.ties["robust"])
        return budgets, plans


def tie_broken(result, reference, reference_value, ties=None):
    """Use the expected-loss plan when it is as good as the risk plan under the risk objective.

    Scarce fleets leave the risk programs with many optimal plans; the solver
    would return an arbitrary vertex, while the expected-loss plan splits ties
    proportionally and ignores roster order.
    """
    tied = reference_value <= result.objective + RISK_TIE_TOLERANCE * max(1.0, abs(result.objective))
    if ties is not None:
        ties.append(bool(tied))
    return reference if tied else result.crews


def robust_worst_case(crews, nominal, deviation, gamma, shortage, idle):
    """Worst-case loss of a plan when at most ``gamma`` counties reach their upper deviation."""
    base = shortage * np.maximum(nominal - crews, 0) + idle * np.maximum(crews - nominal, 0)
    high = nominal + deviation
    gains = np.sort(np.maximum(shortage * np.maximum(high - crews, 0) + idle * np.maximum(crews - high, 0) - base, 0))
    gains = gains[::-1]
    whole = int(np.floor(gamma))
    value = float(base.sum() + gains[:whole].sum())
    if whole < len(gains):
        value += (gamma - whole) * float(gains[whole])
    return value


def select(selection_block, validation_rows, fleets=Fleets()):
    """Choose every hyperparameter on the validation season under the primary setting.

    Fleets come from the base Ridge, or from a fleet-sizing variant's own rule (``fleets``); a candidate's or the
    adopted design's Ridge alpha, neighbor grids, bandwidth, gamma and quantile alpha are chosen on its own designs,
    whose validation rows take the fitting rows' fills.
    """
    season = Season(selection_block, validation_rows, fleets=fleets)
    if selection_block.entry is not None:
        season.check_base_budgets()
        for role, report in selection_block.fills.items():
            report["validation_rows_filled"] = getattr(selection_block, role).design.missing(validation_rows)
    budgets = season.budgets(PRIMARY)
    choices = {"ridge": season.choices["ridge"]}
    if "ridge_candidate" in season.choices:
        choices["ridge_candidate"] = season.choices["ridge_candidate"]

    def loss(plan):
        return mean_scored_loss(storm_losses(selection_block, PRIMARY, budgets, {"plan": plan}), "plan")

    for name, grid in GRIDS.items():
        candidates = [parameters for parameters in grid if parameters.get("k", 0) <= len(selection_block.fit_x)]
        scores = [(loss(season.neighbor_plan(name, parameters, PRIMARY, budgets)), position)
                  for position, parameters in enumerate(candidates)]
        choices[name] = candidates[min(scores)[1]]
    # Ties go to the earlier, smoother bandwidth; None weights every storm equally.
    scores = [(loss(season.scenario_plan(bandwidth, PRIMARY, budgets)), position)
              for position, bandwidth in enumerate(SCENARIO_BANDWIDTHS)]
    choices["bandwidth"] = SCENARIO_BANDWIDTHS[min(scores)[1]]
    season.choices["bandwidth"] = choices["bandwidth"]
    scores = [(loss(season.robust_plan(gamma, PRIMARY, budgets)), position)
              for position, gamma in enumerate(ROBUST_GAMMAS)]
    choices["gamma"] = ROBUST_GAMMAS[min(scores)[1]]
    val_x, val_out, val_weights = selection_block.linear.validation(validation_rows)
    choices["quantile_alpha"] = select_quantile_alpha(
        selection_block.linear.fit_x, selection_block.fit_fraction, selection_block.fit_prior,
        (val_x, val_out, exposure_array(validation_rows), val_weights), PRIMARY.fractile)
    return choices


def bootstrap_summary(results, policies, rng):
    """Mean loss, P, and tail loss per policy with storm-resampled intervals."""
    scored = [result for result in results if result["scored_counties"]]
    if not scored:
        return {"test_storms": 0, "policies": {}}
    losses = np.array([[result[f"{name}_loss"] for name in policies] for result in scored])
    oracle = np.array([result["oracle_loss"] for result in scored])
    anchor = policies.index("unconditional")

    def statistics(sample_losses, sample_oracle):
        means = sample_losses.mean(axis=0)
        gap = means[anchor] - sample_oracle.mean()
        prescriptiveness = (means[anchor] - means) / gap if gap > 1e-9 else np.full(len(policies), np.nan)
        weights = np.full(len(sample_losses), 1 / len(sample_losses))
        tails = np.array([cvar(sample_losses[:, column], weights, TAIL_LEVEL) for column in range(len(policies))])
        regret = sample_losses - sample_oracle[:, None]
        regret_tails = np.array([cvar(regret[:, column], weights, TAIL_LEVEL) for column in range(len(policies))])
        return means, prescriptiveness, tails, regret_tails

    means, prescriptiveness, tails, regret_tails = statistics(losses, oracle)
    draws = rng.integers(0, len(scored), size=(BOOTSTRAP_DRAWS, len(scored)))
    sampled = [statistics(losses[draw], oracle[draw]) for draw in draws]
    summary = {}
    for column, name in enumerate(policies):
        def interval(position):
            values = np.array([sample[position][column] for sample in sampled])
            values = values[np.isfinite(values)]
            return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else None
        def paired(position):
            values = np.array([sample[position][column] - sample[position][anchor] for sample in sampled])
            return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

        summary[name] = {
            "mean_storm_loss": float(means[column]),
            "prescriptiveness": None if np.isnan(prescriptiveness[column]) else float(prescriptiveness[column]),
            "prescriptiveness_95ci": interval(1),
            "loss_minus_unconditional_95ci": paired(0),
            "tail_loss_cvar80": float(tails[column]),
            "tail_loss_cvar80_95ci": interval(2),
            "tail_minus_unconditional_95ci": paired(2),
            "tail_regret_cvar80": float(regret_tails[column]),
            "tail_regret_minus_unconditional_95ci": paired(3),
        }
    fleets = np.array([result["fleet"] for result in scored])
    demand = np.array([result["realized_demand"] for result in scored])
    ratio = np.divide(demand, fleets, out=np.full(len(fleets), np.inf), where=fleets > 0)
    return {
        "test_storms": len(scored),
        "mean_oracle_loss": float(oracle.mean()),
        "unconditional_minus_oracle": float(means[anchor] - oracle.mean()),
        "gap_share_of_unconditional": float((means[anchor] - oracle.mean()) / means[anchor]) if means[anchor] else None,
        "median_realized_demand_to_fleet": float(np.median(ratio)),
        "storms_where_fleet_binds": int(np.sum(demand > fleets)),
        "policies": summary,
    }


def same_value(left, right, tolerance=BASELINE_TOLERANCE):
    """Equal values, or numbers within ``tolerance``; None and empty cells count as missing."""
    left, right = ("" if left is None else str(left)), ("" if right is None else str(right))
    if left == right:
        return True
    try:
        return abs(float(left) - float(right)) <= tolerance
    except ValueError:
        return False


def missing_baseline_files(baseline_dir):
    """The files a candidate run checks against that the no-candidate run in ``baseline_dir`` lacks."""
    return [name for name in BASELINE_FILES if not (Path(baseline_dir) / name).exists()]


def check_against_baseline(storm_rows, county_rows, reference_rows, baseline_dir):
    """Raise unless every storm's fleet, scored counties, realized demand, oracle loss and reference plans match the
    no-candidate run in ``baseline_dir``, per storm and setting.

    The unconditional, size_only and practitioner plans are compared county by county in every setting
    (rolling_reference_crews.csv), besides their per-storm losses and unscored shares; the counties' customers and
    labels come from rolling_counties.csv.
    """
    baseline_dir = Path(baseline_dir)
    missing = missing_baseline_files(baseline_dir)
    if missing:
        raise ValueError(f"The no-candidate run in {baseline_dir} lacks {', '.join(missing)}; rerun it with this code")
    problems = []
    for rows, name, key_fields, columns in (
            (storm_rows, "rolling_storms.csv", ("setting", "season", "storm_id"), BASELINE_STORM_COLUMNS),
            (county_rows, "rolling_counties.csv", ("season", "storm_id", "fips_code"), BASELINE_COUNTY_COLUMNS),
            (reference_rows, REFERENCE_CREWS_FILE, REFERENCE_CREW_KEYS, REFERENCE_CREW_COLUMNS)):
        with (baseline_dir / name).open(newline="") as stream:
            reference = {tuple(row[field] for field in key_fields): row for row in csv.DictReader(stream)}
        for row in rows:
            key = tuple(str(row[field]) for field in key_fields)
            if key not in reference:
                problems.append(f"{name} {key} is missing from the baseline run")
                continue
            problems += [f"{name} {key} {column}: {row[column]!r} here, {reference[key][column]!r} in the baseline"
                         for column in columns if not same_value(row[column], reference[key][column])]
    if problems:
        raise ValueError(f"The candidate run does not reproduce the no-candidate run in {baseline_dir} "
                         f"({len(problems)} differences): " + "; ".join(problems[:5]))
    return {"baseline_dir": str(baseline_dir), "storm_rows": len(storm_rows), "county_rows": len(county_rows),
            "reference_crew_rows": len(reference_rows),
            "reference_crew_settings": sorted({row["setting"] for row in reference_rows}),
            "tolerance": BASELINE_TOLERANCE}


def run(input_path, output_dir, seasons=TEST_SEASONS, setting_names=None, candidate=None, features_path=None,
        baseline_dir=None, design=None, fleet_forecast=BASE_FLEETS, fleet_scale=1.0):
    """Score every policy and setting on each test season after fitting on all earlier seasons.

    ``setting_names`` restricts the run to the named settings, such as ["primary"] for a sensitivity check. By
    default the forecasts use the adopted design (regression.ADOPTED_CANDIDATE), reading ``features_path`` (default
    results/candidate_features.csv), and the summary records the design and its provenance; ``design="original"``
    runs the pre-adoption 11-feature design. ``candidate`` (C1-C5) runs a pre-registered forecast candidate,
    relative to the original design. With ``baseline_dir``, a candidate run first checks that its fleets and
    reference plans equal that no-candidate run's and writes nothing otherwise. A candidate run, and a no-candidate
    run under results/candidates, records its provenance. Fleets come from the 11-feature base Ridge unless
    ``fleet_forecast`` ('adopted': the adopted design's Ridge behind the ridge plan) or ``fleet_scale`` (a positive
    multiplier) asks for a fleet-sizing variant, which runs on the adopted design only, writes inside
    results/fleet_sizing or outside storm_join/results, and records a 'fleet_sizing' block.
    """
    started = time.time()
    candidate = regression.candidate_entry(candidate)
    fleets = requested_fleets(fleet_forecast, fleet_scale, candidate, design)
    regression.guard_output_dir(output_dir, candidate, design, fleet_variant=fleets.variant)
    forecast = regression.forecast_entry(candidate, design)
    read_path = regression.candidate_features_path(forecast, features_path)
    rows = regression.read_table(input_path, read_path)
    reasons = [exclusion_reason(row) for row in rows]
    # Lower-bound (censored) labels leave the fitting sets under the sensitivity switch but are still scored.
    eligible = [row for row, reason in zip(rows, reasons) if reason is None]
    scored = [row for row, reason in zip(rows, reasons) if reason in (None, "censored_peak")]
    settings = [setting for setting in all_settings() if setting_names is None or setting.name in setting_names]
    if not settings:
        raise ValueError(f"No setting is named {setting_names}; choose from {[s.name for s in all_settings()]}")
    storm_rows, county_rows, frontier_rows, integer_rows, selections, skipped = [], [], [], [], {}, {}
    forecast_rows, reference_rows, fills = [], [], {}
    ties = {setting.name: {name: [] for name in (*CVAR_LEVELS, "robust")} for setting in settings}
    for season_year in seasons:
        validation_rows = [row for row in scored if int(row["season"]) == season_year - 1]
        selection_fit = [row for row in eligible if int(row["season"]) < season_year - 1]
        final_fit = [row for row in eligible if int(row["season"]) < season_year]
        test_rosters = group_rosters(rows, [season_year])
        reason = ("no storm triggered" if not test_rosters else
                  f"no scored rows in {season_year - 1} to choose settings" if not validation_rows else
                  f"no scored rows before {season_year - 1}" if not selection_fit else None)
        if reason:
            skipped[season_year] = {"reason": reason, "storms": sorted(test_rosters)}
            print(f"{season_year}: skipped, {reason}", flush=True)
            continue
        selection_block = Block.build(selection_fit, group_rosters(rows, [season_year - 1]), validation_rows,
                                      forecast)
        choices = select(selection_block, validation_rows, fleets)
        selections[season_year] = choices
        block = Block.build(final_fit, test_rosters,
                            [row for row in scored if int(row["season"]) == season_year], forecast)
        season = Season(block, choices=choices, fleets=fleets)
        if forecast is not None:
            season.check_base_budgets()
            fills[season_year] = {"selection": selection_block.fills, "test": block.fills}
        print(f"{season_year}: {len(test_rosters)} storms, {len(block.rows)} counties, choices {choices}", flush=True)
        diagnostics = scenario_diagnostics(season)
        for setting in settings:
            budgets, plans = season.plans(setting)
            for name, values in season.ties.items():
                ties[setting.name][name] += values
            for result, diagnostic in zip(storm_losses(block, setting, budgets, plans), diagnostics, strict=True):
                storm_rows.append({"setting": setting.name, **result, **diagnostic})
            reference_rows += [{"setting": setting.name, "season": season_year, "storm_id": row["storm_id"],
                                "fips_code": row["fips_code"],
                                **{f"{name}_crews": float(plans[name][index]) for name in REFERENCE_POLICIES}}
                               for index, row in enumerate(block.rows)]
            if setting is PRIMARY:
                for index, row in enumerate(block.rows):
                    county_rows.append({
                        "season": season_year, "storm_id": row["storm_id"], "fips_code": row["fips_code"],
                        "county": row["county"], "customers_served": row["customers_served"],
                        "scored": bool(np.isfinite(block.observed[index])),
                        "observed_excess_customers_out": (int(block.observed[index])
                                                          if np.isfinite(block.observed[index]) else ""),
                        **{f"{name}_crews": float(plan[index]) for name, plan in plans.items()},
                    })
                frontier_rows += frontier(season, budgets)
                integer_rows += integer_versions(season, budgets, plans)
        forecast_rows += season_forecasts(season, season_year)
    if not storm_rows:
        raise ValueError("No test season had a validation season and earlier fitting seasons")
    baseline_check = None
    if candidate is not None and baseline_dir is not None:
        baseline_check = check_against_baseline(storm_rows, county_rows, reference_rows, baseline_dir)

    rng = np.random.default_rng(SEED)
    summary = {
        "protocol": __doc__.split("\n\n", 1)[1].strip(),
        "test_seasons": sorted(selections), "settings": [vars(setting) for setting in settings],
        "eligibility": {
            "rows": len(rows), "fit_rows": len(eligible), "scored_rows": len(scored),
            "exclude_censored_from_fitting": regression.EXCLUDE_CENSORED,
            "excluded": dict(sorted(Counter(reason for reason in reasons if reason).items())),
        },
        "selections": {str(year): {key: value for key, value in choice.items()} for year, choice in selections.items()},
        "skipped_seasons": {str(year): value for year, value in skipped.items()},
        "risk_plans_tied_with_expected_loss": {
            name: {policy: float(np.mean(values)) if values else None for policy, values in by_policy.items()}
            for name, by_policy in ties.items()
        },
        "settings_results": {
            setting.name: bootstrap_summary([row for row in storm_rows if row["setting"] == setting.name],
                                            list(POLICIES), rng)
            for setting in settings
        },
        "frontier": frontier_summary(frontier_rows),
        "integer": integer_summary(integer_rows),
        "seconds": round(time.time() - started, 1),
    }
    if forecast is None and regression.records_baseline_provenance(output_dir):
        summary["provenance"] = regression.run_provenance(input_path, None, features_path)
    if candidate is None and forecast is not None:
        rolling_fleets = ("11-feature base Ridge with selections[*]['ridge'], checked in every season; "
                          "selections[*]['ridge_candidate'] is the adopted linear design's Ridge behind the ridge "
                          "plan; rolling_forecasts.csv holds both as current_fraction and candidate_fraction")
        overrides = {}
        if fleets.variant:
            # The adopted design's record says every fleet comes from the base Ridge; a variant's do not.
            rolling_fleets = ("sized as 'fleet_sizing' records, checked in every season; rolling_forecasts.csv holds "
                              "the 11-feature base Ridge (selections[*]['ridge']) as current_fraction and the adopted "
                              "linear design's Ridge (selections[*]['ridge_candidate']) as candidate_fraction")
            overrides["fleets"] = ("this run is a fleet-sizing variant (see 'fleet_sizing'); the main pipeline's "
                                   "fleets stay on the 11-feature base Ridge, the problem definition")
        summary["design"] = regression.adopted_design_record(
            feature_names={"base": list(FEATURE_NAMES), "linear": [*FEATURE_NAMES, *forecast.linear],
                           "neighbor": [*FEATURE_NAMES, *forecast.neighbor]},
            rolling_fleets=rolling_fleets, fills={str(year): value for year, value in fills.items()}, **overrides)
        summary["provenance"] = regression.run_provenance(input_path, forecast, features_path)
    if fleets.variant:
        summary["fleet_sizing"] = fleet_sizing_record(fleets)
    if candidate is not None:
        summary["candidate"] = {
            **candidate.describe(),
            "fleets": "11-feature base Ridge with selections[*]['ridge'], checked in every season",
            "provenance": regression.run_provenance(input_path, candidate, features_path),
            "baseline_check": baseline_check,
            "fills": {str(year): value for year, value in fills.items()},
        }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "rolling_storms.csv", storm_rows)
    write_csv(output_dir / "rolling_counties.csv", county_rows)
    write_csv(output_dir / "rolling_forecasts.csv", forecast_rows)
    write_csv(output_dir / REFERENCE_CREWS_FILE, reference_rows)
    if frontier_rows:
        write_csv(output_dir / "rolling_frontier.csv", frontier_rows)
    if integer_rows:
        write_csv(output_dir / "rolling_integer.csv", integer_rows)
    (output_dir / "rolling_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def season_forecasts(season, season_year):
    """One rolling_forecasts.csv row per roster county: the observed label and the forecasts behind the fleet,
    the ridge plan and the random forest."""
    block = season.block
    rf_fraction = season.rf_fraction()
    rows = []
    for index, row in enumerate(block.rows):
        scored = bool(np.isfinite(block.observed[index]))
        rows.append({
            "season": season_year, "storm_id": row["storm_id"], "fips_code": row["fips_code"], "scored": int(scored),
            "customers_served": row["customers_served"],
            "observed_excess_customers_out": int(block.observed[index]) if scored else "",
            "current_fraction": float(season.budget_fraction[index]),
            "candidate_fraction": float(season.point_fraction[index]),
            "rf_fraction": float(rf_fraction[index]),
        })
    return rows


def scenario_diagnostics(season):
    """How many storms effectively carry each test storm's joint scenarios, and the heaviest one's weight."""
    diagnostics = []
    for index, rows in enumerate(storm_slices(season.block.sizes)):
        scenarios = season.scenarios(index, rows, season.choices["bandwidth"], CUSTOMERS_PER_CREW)
        diagnostics.append({"effective_scenarios": scenarios.effective_scenarios(),
                            "largest_scenario_probability": float(scenarios.probabilities.max())})
    return diagnostics


def frontier(season, budgets):
    """Planned, predicted, and realized mean and CVaR of each test storm as the CVaR weight rises.

    Planned values cover the whole roster, as the program does. Predicted values
    cover the scored counties only, so they pair with the realized loss.
    """
    rows = []
    block = season.block
    for weight in RISK_WEIGHTS:
        plan = season.cvar_plan(FRONTIER_LEVEL, weight, PRIMARY, budgets)
        for result, (index, rows_slice) in zip(storm_losses(block, PRIMARY, budgets, {"plan": plan}),
                                               enumerate(storm_slices(block.sizes))):
            scenarios = season.scenarios(index, rows_slice, season.choices["bandwidth"], PRIMARY.customers_per_crew)
            planned = scenario_losses(plan[rows_slice], scenarios.demand, PRIMARY.shortage, PRIMARY.idle)
            scored = np.isfinite(block.observed[rows_slice])
            predicted = (scenario_losses(plan[rows_slice][scored], scenarios.demand[:, scored], PRIMARY.shortage,
                                         PRIMARY.idle) if scored.any() else np.zeros(len(scenarios.probabilities)))
            rows.append({
                "storm_id": result["storm_id"], "season": result["season"], "risk_weight": weight,
                "scored_counties": result["scored_counties"], "realized_loss": result["plan_loss"],
                "planned_mean_loss": float(scenarios.probabilities @ planned),
                "planned_cvar90_loss": float(cvar(planned, scenarios.probabilities, FRONTIER_LEVEL)),
                "predicted_scored_mean_loss": float(scenarios.probabilities @ predicted),
                "predicted_scored_cvar90_loss": float(cvar(predicted, scenarios.probabilities, FRONTIER_LEVEL)),
            })
    return rows


def frontier_summary(rows):
    """Average predicted and realized losses by CVaR weight, with the realized tail across storms."""
    summary = []
    for weight in RISK_WEIGHTS:
        scored = [row for row in rows if row["risk_weight"] == weight and row["scored_counties"]]
        if not scored:
            continue
        realized = np.array([row["realized_loss"] for row in scored])
        summary.append({
            "risk_weight": weight,
            "mean_predicted_loss": float(np.mean([row["planned_mean_loss"] for row in scored])),
            "mean_predicted_cvar90": float(np.mean([row["planned_cvar90_loss"] for row in scored])),
            "mean_predicted_scored_loss": float(np.mean([row["predicted_scored_mean_loss"] for row in scored])),
            "mean_realized_loss": float(realized.mean()),
            "realized_tail_cvar80": float(cvar(realized, np.full(len(realized), 1 / len(realized)), TAIL_LEVEL)),
        })
    return summary


def integer_versions(season, budgets, plans):
    """Whole-crew expected-loss and CVaR plans against continuous plans with the same whole fleet.

    Whole-crew programs get floor(fleet) crews, so they are compared with
    continuous plans solved at that fleet; the cost of rounding the fleet down
    is reported separately against the continuous plans at the full fleet.
    """
    block = season.block
    whole = np.floor(budgets)
    bandwidth = season.choices["bandwidth"]
    integer_expected = per_storm(block, whole, lambda index, rows, budget: integer_expected_loss_allocation(
        list(season.scenarios(index, rows, bandwidth, PRIMARY.customers_per_crew).marginals()),
        budget, PRIMARY.shortage, PRIMARY.idle))
    continuous_times, integer_times, integer_statuses = [], [], []
    continuous_cvar = season.cvar_plan(0.9, 1.0, PRIMARY, whole, timings=continuous_times)
    integer_cvar = season.cvar_plan(0.9, 1.0, PRIMARY, whole, integer=True, timings=integer_times,
                                    statuses=integer_statuses)
    results = storm_losses(block, PRIMARY, whole, {
        "storm_scenarios_full_fleet": plans["storm_scenarios"], "cvar_90_full_fleet": plans["cvar_90"],
        "storm_scenarios": season.scenario_plan(bandwidth, PRIMARY, whole),
        "integer_storm_scenarios": integer_expected,
        "cvar_90": continuous_cvar, "integer_cvar_90": integer_cvar,
    })
    return [{
        "storm_id": result["storm_id"], "season": result["season"], "roster_counties": result["roster_counties"],
        "scored_counties": result["scored_counties"], "fleet": float(budgets[index]), "whole_fleet": result["fleet"],
        **{key: result[key] for key in result if key.endswith("_loss") and key != "oracle_loss"},
        "cvar_90_seconds": continuous, "integer_cvar_90_seconds": integer,
        "integer_cvar_90_time_limited": "time limit" in status.lower(), "integer_cvar_90_status": status,
    } for index, (result, continuous, integer, status) in enumerate(zip(
        results, continuous_times, integer_times, integer_statuses, strict=True))]


def integer_summary(rows):
    """What rounding the fleet down and whole crews cost in loss, and the solver times."""
    scored = [row for row in rows if row["scored_counties"]]
    if not scored:
        return {}
    names = ("storm_scenarios_full_fleet", "storm_scenarios", "integer_storm_scenarios",
             "cvar_90_full_fleet", "cvar_90", "integer_cvar_90")
    return {
        "storms": len(scored),
        **{f"mean_{name}_loss": float(np.mean([row[f"{name}_loss"] for row in scored])) for name in names},
        "median_cvar_90_seconds": float(np.median([row["cvar_90_seconds"] for row in rows])),
        "median_integer_cvar_90_seconds": float(np.median([row["integer_cvar_90_seconds"] for row in rows])),
        "max_integer_cvar_90_seconds": float(np.max([row["integer_cvar_90_seconds"] for row in rows])),
        "integer_cvar_90_time_limited": int(sum(row["integer_cvar_90_time_limited"] for row in rows)),
        "integer_time_limit_seconds": MIP_TIME_LIMIT,
        "integer_relative_gap": MIP_RELATIVE_GAP,
    }


def positive_scale(text):
    """A --fleet-scale value: a positive, finite number."""
    try:
        value = float(text)
    except ValueError:
        value = np.nan
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"the fleet scale must be a positive number, not {text!r}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: storm_join/results, or storm_join/results/candidates/<ID> with --candidate")
    parser.add_argument("--settings", help="comma-separated setting names to run (default: all)")
    regression.add_design_arguments(parser)
    parser.add_argument("--baseline-dir", type=Path, default=regression.BASELINE_RESULTS,
                        help="the no-candidate run whose fleets and reference plans a candidate run must match")
    parser.add_argument("--fleet-forecast", choices=FLEET_FORECASTS, default=BASE_FLEETS,
                        help="forecast behind the forecast-scaled fleets: the 11-feature base Ridge (default) or, for "
                             "a fleet-sizing variant of fleet_sizing_plan.md, the adopted design's Ridge behind the "
                             "ridge plan")
    parser.add_argument("--fleet-scale", type=positive_scale, default=1.0,
                        help="multiplier of every forecast-scaled fleet (default 1); anything else is a fleet-sizing "
                             "variant, which needs an --output-dir inside storm_join/results/fleet_sizing or outside "
                             "storm_join/results")
    args = parser.parse_args()
    design = regression.requested_design(args)
    fleets = requested_fleets(args.fleet_forecast, args.fleet_scale, args.candidate, design)
    output_dir = args.output_dir or (RESULTS if args.candidate is None
                                     else regression.candidate_output_dir(args.candidate))
    regression.guard_output_dir(output_dir, args.candidate, design, fleet_variant=fleets.variant)
    if args.candidate is not None and missing_baseline_files(args.baseline_dir):
        raise SystemExit(f"Run the no-candidate baseline into {args.baseline_dir} first (it lacks "
                         f"{', '.join(missing_baseline_files(args.baseline_dir))}); every candidate run checks its "
                         "fleets and reference plans against it")
    summary = run(args.input, output_dir, setting_names=args.settings.split(",") if args.settings else None,
                  candidate=args.candidate, features_path=args.features,
                  baseline_dir=args.baseline_dir if args.candidate is not None else None, design=design,
                  fleet_forecast=fleets.forecast, fleet_scale=fleets.scale)
    primary = summary["settings_results"]["primary"]
    print(f"Primary setting, {primary['test_storms']} test storms: P [95% interval]")
    for name, values in primary["policies"].items():
        interval = values["prescriptiveness_95ci"]
        print(f"  {name}: {values['prescriptiveness']:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"
              if values["prescriptiveness"] is not None and interval else f"  {name}: n/a")


if __name__ == "__main__":
    main()
