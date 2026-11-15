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

import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .allocation_backtest import (
    CUSTOMERS_PER_CREW, expected_loss_dispatch, forecast_design, forecast_rosters, ridge_fraction_forecast,
    scenario_distributions,
)
from .baselines import (
    capped_dispatch, fleet_budgets, practitioner_dispatch, quantile_fraction_forecast, select_quantile_alpha,
    storm_slices,
)
from .joint_scenarios import storm_scenarios
from .neighbor_prediction import GRIDS, feature_views, fit_weights, write_csv
from . import regression
from .regression import RESULTS, capped_excess, exclusion_reason, exposure_array, modeling_arrays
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


def all_settings():
    """The primary setting first, then one-at-a-time sensitivities around it."""
    return [
        PRIMARY,
        *(Setting(f"fleet_{round(100 * f)}pct", f, None, 4.0, 1.0, 1000.0) for f in (0.10, 0.50, 1.00)),
        *(Setting(f"ratio_{ratio:g}", 0.25, None, ratio, 1.0, 1000.0) for ratio in (2.0, 9.0)),
        *(Setting(f"fixed_25_cpc_{crew}", None, 25.0, 4.0, 1.0, float(crew)) for crew in (500, 1000, 2000)),
    ]


@dataclass
class Block:
    """Fitting rows and the full query rosters they forecast."""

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

    @classmethod
    def build(cls, fit_rows, rosters, scored_rows):
        (fit_x, fraction, prior, crews), (query_x, customers) = forecast_design(fit_rows, rosters)
        rows = [row for counties in rosters.values() for row in counties]
        observed = {(row["storm_id"], row["fips_code"]): float(capped_excess(row)) for row in scored_rows}
        return cls(
            rosters=rosters, rows=rows, sizes=[len(counties) for counties in rosters.values()],
            fit_storms=np.array([row["storm_id"] for row in fit_rows]), fit_x=fit_x, fit_fraction=fraction,
            fit_prior=prior, fit_crews=crews, query_x=query_x, customers=customers,
            overlap=np.array([float(row["max_34kt_overlap_share"]) for row in rows]),
            observed=np.array([observed.get((row["storm_id"], row["fips_code"]), np.nan) for row in rows]),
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
    """Fitted models and cached forecasts for one fitting block."""

    def __init__(self, block, validation_rows=None, choices=None):
        self.block = block
        self.choices = dict(choices or {})
        self.views = feature_views(block.fit_x, block.query_x)
        self._weights, self._scenarios, self._quantiles = {}, {}, {}
        self.ridge_fraction, self.choices["ridge"] = ridge_fraction_forecast(
            block.fit_x, block.fit_fraction, block.fit_prior, validation_rows, block.query_x,
            self.choices.get("ridge"))

    def weights(self, name, parameters):
        key = (name, json.dumps(parameters, sort_keys=True))
        if key not in self._weights:
            self._weights[key] = fit_weights(name, parameters, self.views, self.block.fit_fraction)
        return self._weights[key]

    def scenarios(self, index, rows, bandwidth, customers_per_crew):
        key = (index, bandwidth)
        if key not in self._scenarios:
            self._scenarios[key] = storm_scenarios(self.block.fit_storms, self.block.fit_x, self.block.fit_fraction,
                                                   self.block.query_x[rows], self.block.customers[rows],
                                                   bandwidth=bandwidth)
        scenarios = self._scenarios[key]
        return replace(scenarios, demand=scenarios.demand * (CUSTOMERS_PER_CREW / customers_per_crew))

    def quantile_fraction(self, fractile):
        if fractile not in self._quantiles:
            self._quantiles[fractile] = quantile_fraction_forecast(
                self.block.fit_x, self.block.fit_fraction, self.block.fit_prior, self.block.query_x, fractile,
                self.choices["quantile_alpha"])
        return self._quantiles[fractile]

    def budgets(self, setting):
        if setting.fixed_fleet is not None:
            return np.full(len(self.block.sizes), setting.fixed_fleet)
        forecast = self.ridge_fraction * self.block.customers / setting.customers_per_crew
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
            "ridge": capped_dispatch(self.ridge_fraction * block.customers / setting.customers_per_crew,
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


def select(selection_block, validation_rows):
    """Choose every hyperparameter on the validation season under the primary setting."""
    season = Season(selection_block, validation_rows)
    budgets = season.budgets(PRIMARY)
    choices = {"ridge": season.choices["ridge"]}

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
    val_x, val_out, val_weights = modeling_arrays(validation_rows)
    choices["quantile_alpha"] = select_quantile_alpha(
        selection_block.fit_x, selection_block.fit_fraction, selection_block.fit_prior,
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


def run(input_path, output_dir, seasons=TEST_SEASONS, setting_names=None):
    """Score every policy and setting on each test season after fitting on all earlier seasons.

    ``setting_names`` restricts the run to the named settings, such as ["primary"] for a sensitivity check.
    """
    started = time.time()
    with Path(input_path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    reasons = [exclusion_reason(row) for row in rows]
    # Lower-bound (censored) labels leave the fitting sets under the sensitivity switch but are still scored.
    eligible = [row for row, reason in zip(rows, reasons) if reason is None]
    scored = [row for row, reason in zip(rows, reasons) if reason in (None, "censored_peak")]
    settings = [setting for setting in all_settings() if setting_names is None or setting.name in setting_names]
    if not settings:
        raise ValueError(f"No setting is named {setting_names}; choose from {[s.name for s in all_settings()]}")
    storm_rows, county_rows, frontier_rows, integer_rows, selections, skipped = [], [], [], [], {}, {}
    ties = {setting.name: {name: [] for name in (*CVAR_LEVELS, "robust")} for setting in settings}
    for season_year in seasons:
        validation_rows = [row for row in scored if int(row["season"]) == season_year - 1]
        selection_fit = [row for row in eligible if int(row["season"]) < season_year - 1]
        final_fit = [row for row in eligible if int(row["season"]) < season_year]
        test_rosters = forecast_rosters(input_path, [season_year])
        reason = ("no storm triggered" if not test_rosters else
                  f"no scored rows in {season_year - 1} to choose settings" if not validation_rows else
                  f"no scored rows before {season_year - 1}" if not selection_fit else None)
        if reason:
            skipped[season_year] = {"reason": reason, "storms": sorted(test_rosters)}
            print(f"{season_year}: skipped, {reason}", flush=True)
            continue
        selection_block = Block.build(selection_fit, forecast_rosters(input_path, [season_year - 1]), validation_rows)
        choices = select(selection_block, validation_rows)
        selections[season_year] = choices
        block = Block.build(final_fit, test_rosters,
                            [row for row in scored if int(row["season"]) == season_year])
        season = Season(block, choices=choices)
        print(f"{season_year}: {len(test_rosters)} storms, {len(block.rows)} counties, choices {choices}", flush=True)
        diagnostics = scenario_diagnostics(season)
        for setting in settings:
            budgets, plans = season.plans(setting)
            for name, values in season.ties.items():
                ties[setting.name][name] += values
            for result, diagnostic in zip(storm_losses(block, setting, budgets, plans), diagnostics, strict=True):
                storm_rows.append({"setting": setting.name, **result, **diagnostic})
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
    if not storm_rows:
        raise ValueError("No test season had a validation season and earlier fitting seasons")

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
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "rolling_storms.csv", storm_rows)
    write_csv(output_dir / "rolling_counties.csv", county_rows)
    if frontier_rows:
        write_csv(output_dir / "rolling_frontier.csv", frontier_rows)
    if integer_rows:
        write_csv(output_dir / "rolling_integer.csv", integer_rows)
    (output_dir / "rolling_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=RESULTS / "county_storm.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--settings", help="comma-separated setting names to run (default: all)")
    args = parser.parse_args()
    regression.guard_output_dir(args.output_dir)
    summary = run(args.input, args.output_dir, setting_names=args.settings.split(",") if args.settings else None)
    primary = summary["settings_results"]["primary"]
    print(f"Primary setting, {primary['test_storms']} test storms: P [95% interval]")
    for name, values in primary["policies"].items():
        interval = values["prescriptiveness_95ci"]
        print(f"  {name}: {values['prescriptiveness']:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"
              if values["prescriptiveness"] is not None and interval else f"  {name}: n/a")


if __name__ == "__main__":
    main()
