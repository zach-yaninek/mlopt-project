"""Tests of the simulation study's learned generators (storm_join/simulation_plan.md, "Tests", items 7-10, and an
end-to-end run of every fixed-layout arm on a tiny block)."""

import csv
import json
import math
import zlib

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import multivariate_normal

torch = pytest.importorskip("torch")  # the generator needs torch (run with --with torch==2.9.1)
sg = pytest.importorskip("storm_join.simulation_generator")

from conftest import FIELDS, synthetic_rows, write_candidate_features

from storm_join import regression, rolling_evaluation
from storm_join.allocation_backtest import expected_loss_dispatch, group_rosters
from storm_join.risk_allocation import cvar

SETTINGS = {setting.name: setting for setting in rolling_evaluation.all_settings()}


def batch_from(x, storm_ids, u):
    batch = sg.StormBatch(x, storm_ids)
    batch.u = torch.as_tensor(u, dtype=sg.DTYPE)
    return batch


def test_log_likelihood_matches_scipy():
    rng = np.random.default_rng(0)
    model = sg.CopulaGenerator(features=3)
    with torch.no_grad():
        model.mu.copy_(torch.tensor([0.1, 0.2, -0.1, 0.3], dtype=sg.DTYPE))
        model.log_sigma.copy_(torch.tensor([-0.2, 0.1, 0.05, -0.1], dtype=sg.DTYPE))
        model.r.fill_(0.4)
    for n in (1, 2, 7):
        x = rng.standard_normal((n, 3))
        u = rng.standard_normal(n)
        batch = batch_from(x, ["s"] * n, u)
        x1 = np.column_stack([np.ones(n), x])
        rho = 1 / (1 + math.exp(-0.4))
        sigma = np.exp(x1 @ model.log_sigma.detach().numpy())
        covariance = np.diag(sigma) @ ((1 - rho) * np.eye(n) + rho) @ np.diag(sigma)
        expected = multivariate_normal(x1 @ model.mu.detach().numpy(), covariance).logpdf(u)
        assert float(model.storm_log_density(batch)[0].detach()) == pytest.approx(expected, abs=1e-10)


def test_sample_correlation_is_rho():
    model = sg.CopulaGenerator(features=1)
    with torch.no_grad():
        model.mu.copy_(torch.tensor([-1.0, 0.0], dtype=sg.DTYPE))
        model.log_sigma.copy_(torch.tensor([-1.5, 0.0], dtype=sg.DTYPE))
        model.r.fill_(math.log(0.6 / 0.4))
    x1 = torch.as_tensor(np.column_stack([np.ones(4), np.zeros(4)]), dtype=sg.DTYPE)
    normals = sg.storm_normals(np.random.default_rng(1), 40000, 4)
    with torch.no_grad():
        f = model.sample_fractions(x1, torch.as_tensor(normals[0]), torch.as_tensor(normals[1])).numpy()
    u = np.log(f + sg.FLOOR)
    correlation = np.corrcoef(u.T)[np.triu_indices(4, 1)]
    assert np.allclose(correlation, 0.6, atol=0.02)


def test_mle_recovers_in_family_parameters():
    rng = np.random.default_rng(2)
    storms, counties = 400, 8
    x = rng.standard_normal((storms * counties, 2))
    truth = {"mu": np.array([-1.0, 0.5, -0.3]), "log_sigma": np.array([-0.7, 0.2, 0.0]), "rho": 0.5}
    x1 = np.column_stack([np.ones(len(x)), x])
    z = np.repeat(rng.standard_normal(storms), counties)
    e = rng.standard_normal(storms * counties)
    u = x1 @ truth["mu"] + np.exp(x1 @ truth["log_sigma"]) * (math.sqrt(0.5) * z + math.sqrt(0.5) * e)
    storm_ids = np.repeat([f"s{k}" for k in range(storms)], counties)
    model, info = sg.fit_mle(batch_from(x, list(storm_ids), u), sg.CopulaGenerator(features=2))
    assert np.allclose(model.mu.detach().numpy(), truth["mu"], atol=0.08)
    assert np.allclose(model.log_sigma.detach().numpy(), truth["log_sigma"], atol=0.08)
    assert float(model.rho) == pytest.approx(0.5, abs=0.06)
    assert info["iterations"] <= sg.MAX_ITERATIONS


# --- 8. Common-quantile layer ------------------------------------------------------------------------------------

def expected_loss(plan, demand, shortage=4.0, idle=1.0):
    gap = demand - plan
    return float((shortage * np.maximum(gap, 0) + idle * np.maximum(-gap, 0)).sum(axis=1).mean())


def test_common_quantile_plan_matches_the_dispatch():
    rng = np.random.default_rng(8)
    checked_below = checked_above = 0
    for _ in range(50):
        counties, size = int(rng.integers(1, 31)), int(rng.choice([50, 99, 100, 200]))
        scale = rng.lognormal(0.0, 1.0, counties)
        demand = np.exp(np.log(scale) + 0.8 * (0.6 * rng.normal(size=(size, 1)) + 0.8 * rng.normal(size=(size, counties))))
        demand[rng.random((size, counties)) < 0.2] = 0.0  # zero-outage draws
        ordered = np.sort(demand, axis=0)
        stop_sum = ordered[math.ceil(0.8 * size) - 1].sum()  # each county's ceil(0.8 S)-th smallest sample
        smallest = ordered[0].sum()
        for fleet in (0.5 * smallest, rng.uniform(smallest, stop_sum), rng.uniform(0.05, 1.0) * stop_sum,
                      stop_sum * rng.uniform(1.0, 1.5)):
            plan = sg.common_quantile_plan(torch.tensor(demand), fleet).detach().numpy()
            exact = np.asarray(expected_loss_dispatch([(demand[:, c], np.full(size, 1 / size))
                                                       for c in range(counties)], budget=fleet), dtype=float)
            ours, theirs = expected_loss(plan, demand), expected_loss(exact, demand)
            assert abs(ours - theirs) <= 1e-12 * max(theirs, 1e-12)
            assert np.all(plan >= 0) and plan.sum() <= fleet * (1 + 1e-12)
            if fleet < stop_sum:
                assert np.max(np.abs(plan - exact)) <= 1e-12 * max(1.0, fleet)
                checked_below += 1
            else:  # both optimal; this layer stops where the dispatch stops, so it gives the same plan
                assert np.max(np.abs(plan - exact)) <= 1e-12 * max(1.0, fleet)
                checked_above += 1
    assert checked_below >= 100 and checked_above >= 40
    assert sg.common_quantile_plan(torch.tensor(demand), 0.0).abs().sum() == 0  # the zero plan at fleet 0


def test_common_quantile_plan_below_the_sum_of_minima():
    """Zero-free samples: at fleets in (0, sum of minima] the layer returns expected_loss_dispatch's plan (in
    proportion to the minima) and never a negative crew (the Day-4 review's finding G-1)."""
    rng = np.random.default_rng(81)
    for _ in range(40):
        counties, size = int(rng.integers(1, 31)), int(rng.choice([50, 99, 100, 200]))
        demand = rng.lognormal(0.0, 1.0, (size, counties)) * rng.lognormal(0.0, 1.0, counties)
        smallest = np.sort(demand, axis=0)[0].sum()
        for fleet in (rng.uniform(0.01, 1.0) * smallest, smallest):
            plan = sg.common_quantile_plan(torch.tensor(demand), fleet).detach().numpy()
            exact = np.asarray(expected_loss_dispatch([(demand[:, c], np.full(size, 1 / size))
                                                       for c in range(counties)], budget=fleet), dtype=float)
            assert np.max(np.abs(plan - exact)) <= 1e-12 * max(1.0, fleet)
            assert np.all(plan >= 0)


def test_regret_holdout_pools_stay_at_their_step_zero_members(table):
    """G2-r's holdout surrogate averages over its pool, so its holdout pools stop growing after step 0 (the Day-4
    review's finding A-1); G2-s's keep growing, since its maximum does not depend on earlier plans."""
    fit_rows, scored = season_split(table, 2023)
    block = rolling_evaluation.Block.build(fit_rows, group_rosters(table, [2023]), scored,
                                           regression.forecast_entry(None, None))
    selections = {"ridge": {"alpha": 1.0}, "ridge_candidate": {"alpha": 1.0}, "bandwidth": None,
                  "quantile_alpha": 0.0}
    state = sg.block_state(tiny_context(table, block), block, selections)
    setting = SETTINGS["fleet_100pct"]
    training, holdout = state.problems("scenario", setting)
    model, _, _, batch = state.start()
    sizes = {}
    for form in ("regret", "contrastive"):
        sg.finetune_contrastive(model, training, holdout, batch, setting, 1.0, seed=7, form=form, steps=15)
        sizes[form] = [len(problem.pool) for problem in holdout if problem.fleet > 0]
    assert sizes["regret"] and max(sizes["regret"]) <= 3  # target, the proxy's expected-loss plan, the step-0 plan
    assert max(sizes["contrastive"]) > max(sizes["regret"])


def test_common_quantile_gradients_match_finite_differences():
    rng = np.random.default_rng(81)
    counties, size = 12, 200
    x1 = torch.tensor(np.column_stack([np.ones(counties), rng.normal(size=(counties, 2))]), dtype=sg.DTYPE)
    scale = torch.tensor(rng.lognormal(3.0, 0.7, counties), dtype=sg.DTYPE)
    normals = (torch.tensor(rng.normal(size=size), dtype=sg.DTYPE),
               torch.tensor(rng.normal(size=(size, counties)), dtype=sg.DTYPE))
    realized = torch.tensor(rng.lognormal(0.0, 1.0, counties), dtype=sg.DTYPE)
    model = sg.CopulaGenerator(features=2)
    with torch.no_grad():
        model.mu.copy_(torch.tensor([-3.0, 0.4, -0.2], dtype=sg.DTYPE))
        model.log_sigma.copy_(torch.tensor([-0.3, 0.1, 0.05], dtype=sg.DTYPE))
        model.r.fill_(0.2)
    with torch.no_grad():
        demand = model.sample_fractions(x1, *normals) * scale
    ordered = np.sort(demand.numpy(), axis=0)
    for fleet in (0.5 * ordered[0].sum(), 0.5 * ordered[159].sum(), 1.2 * ordered[159].sum()):
        def loss(fleet=fleet):
            plan = sg.common_quantile_plan(model.sample_fractions(x1, *normals) * scale, fleet)
            gap = realized - plan
            return (4 * torch.clamp(gap, min=0) + torch.clamp(-gap, min=0)).sum()

        model.zero_grad()
        loss().backward()
        analytic = torch.cat([p.grad.reshape(-1) for p in model.parameters()]).clone()
        numeric = []
        for parameter in model.parameters():
            flat = parameter.data.reshape(-1)
            for k in range(flat.numel()):
                saved = float(flat[k])
                flat[k] = saved + 1e-6
                with torch.no_grad():
                    up = float(loss())
                flat[k] = saved - 1e-6
                with torch.no_grad():
                    down = float(loss())
                flat[k] = saved
                numeric.append((up - down) / 2e-6)
        assert np.max(np.abs(analytic.numpy() - np.array(numeric))) <= 1e-6
        assert analytic.abs().sum() > 0


# --- 9. Contrastive losses, training-storm fleets and G1's zero fleets ---------------------------------------------

def equal_cvar(losses):
    return cvar(losses, np.full(len(losses), 1 / len(losses)), 0.9)


def test_contrastive_and_regret_losses_match_numpy():
    rng = np.random.default_rng(9)
    demand = rng.lognormal(0.0, 1.0, size=(200, 6))
    target = rng.dirichlet(np.ones(6)) * 5
    pool = np.vstack([target, rng.dirichlet(np.ones(6), size=4) * 5])

    def losses(plan):
        gap = demand - plan
        return (4 * np.maximum(gap, 0) + np.maximum(-gap, 0)).sum(axis=1)

    d = torch.tensor(demand)
    g2s = float(sg.contrastive_cvar_loss(torch.tensor(target), torch.tensor(pool), d))
    assert g2s == pytest.approx(max(equal_cvar(losses(target)) - equal_cvar(losses(plan)) for plan in pool), abs=1e-10)
    g2r = float(sg.regret_tail_loss(torch.tensor(target), torch.tensor(pool[1:]), d))
    assert g2r == pytest.approx(np.mean([equal_cvar(losses(target) - losses(plan)) for plan in pool[1:]]), abs=1e-10)
    # With the target the best pool plan the loss is zero (and never negative).
    best = min(pool, key=lambda plan: equal_cvar(losses(plan)))
    assert float(sg.contrastive_cvar_loss(torch.tensor(best), torch.tensor(pool), d)) == 0.0


def test_flat_tail_gives_g2s_an_exactly_zero_gradient_but_not_g2r():
    model = sg.CopulaGenerator(features=1)
    with torch.no_grad():
        model.mu.copy_(torch.tensor([-5.0, 0.6], dtype=sg.DTYPE))
        model.log_sigma.zero_()
        model.r.fill_(math.log(0.9 / 0.1))
    x1 = torch.tensor([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]], dtype=sg.DTYPE)
    z = torch.tensor(np.where(np.arange(200) < 20, 3.0, 0.0))  # 20 surge samples
    e = torch.tensor(np.random.default_rng(3).uniform(-1, 1, size=(200, 3)))
    demand = model.sample_fractions(x1, z, e) * 100.0
    target = torch.tensor([1.0, 1.0, 1.0], dtype=sg.DTYPE)  # every plan sends the whole fleet of 3
    pool = torch.tensor([[2.0, 0.5, 0.5], [0.5, 0.5, 2.0], [0.2, 1.6, 1.2]], dtype=sg.DTYPE)
    for plan in torch.vstack([target[None], pool]):  # no plan has idle crews in any of its tail samples
        tail = torch.topk(sg.plan_losses(plan[None], demand.detach())[0], 20).indices
        assert bool((demand.detach()[tail] > plan).all())
    parameters = list(model.parameters())
    g2s = torch.autograd.grad(sg.contrastive_cvar_loss(target, pool, demand), parameters, retain_graph=True)
    g2r = torch.autograd.grad(sg.regret_tail_loss(target, pool, demand), parameters)
    assert all(bool((grad == 0).all()) for grad in g2s)
    assert float(torch.cat([grad.reshape(-1) for grad in g2r]).norm()) > 0


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """The conftest synthetic table with candidate features, read as the pipeline reads a table."""
    folder = tmp_path_factory.mktemp("generator_table")
    path = folder / "county_storm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(synthetic_rows(seed=4, storms_per_season=2, counties_per_storm=5))
    with path.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    return regression.read_table(path, write_candidate_features(folder / "candidate_features.csv", written))


def season_split(rows, season):
    reasons = [regression.exclusion_reason(row) for row in rows]
    eligible = [row for row, reason in zip(rows, reasons) if reason is None]
    scored = [row for row, reason in zip(rows, reasons) if reason in (None, "censored_peak")]
    return ([row for row in eligible if int(row["season"]) < season],
            [row for row in scored if int(row["season"]) == season])


def test_out_of_season_fleets_exclude_the_season_and_match_the_pipeline(table):
    entry = regression.forecast_entry(None, None)
    selection_fit, validation_rows = season_split(table, 2022)
    block = rolling_evaluation.Block.build(selection_fit, group_rosters(table, [2022]), validation_rows, entry)
    season = rolling_evaluation.Season(block, validation_rows)  # select()'s own Season: it chooses the Ridge alpha
    fitting_seasons = range(2015, 2023)  # a 2023 test season's fitting seasons
    for name in sg.FIXED_FLEETS:
        setting = SETTINGS[name]
        fleets = sg.out_of_season_fleets(table, fitting_seasons, season.choices["ridge"], setting.fleet_fraction)
        ours = np.array([fleets[storm] for storm in block.rosters])
        assert np.allclose(ours, season.budgets(setting), rtol=1e-12, atol=1e-12)
    # Relabeling one season's storms leaves that season's fleets unchanged and moves every other season's.
    before = sg.out_of_season_fleets(table, fitting_seasons, {"alpha": 0.3}, 0.5)
    changed = [dict(row, peak_excess_customers_out=row["customers_served"]) if row["season"] == "2017" else row
               for row in table]
    after = sg.out_of_season_fleets(changed, fitting_seasons, {"alpha": 0.3}, 0.5)
    season_of = {row["storm_id"]: row["season"] for row in table}
    assert set(before) == {storm for storm, year in season_of.items() if 2015 <= int(year) <= 2022}
    assert all(before[storm] == after[storm] for storm in before if season_of[storm] == "2017")
    assert all(before[storm] != after[storm] for storm in before if season_of[storm] != "2017")


def test_task_loss_is_finite_with_zero_fleets_and_the_layer_never_goes_negative():
    rng = np.random.default_rng(92)
    model = sg.CopulaGenerator(features=2)
    with torch.no_grad():
        model.mu[0], model.log_sigma[0] = -3.0, -0.2

    def problem(counties, fleet, observed):
        x1 = torch.tensor(np.column_stack([np.ones(counties), rng.normal(size=(counties, 2))]), dtype=sg.DTYPE)
        scale = torch.tensor(rng.lognormal(3.0, 0.5, counties), dtype=sg.DTYPE)
        return sg.Problem("s", x1, scale, fleet, max(fleet, float(np.sum(observed))), observed=observed)

    training = [problem(4, 0.0, np.zeros(4)), problem(5, 3.0, rng.lognormal(0, 1, 5)), problem(3, 1.0, np.zeros(3))]
    holdout = [problem(2, 0.0, np.zeros(2)), problem(6, 2.0, rng.lognormal(0, 1, 6))]
    x = rng.normal(size=(40, 2))
    batch = sg.StormBatch(x, [f"b{k // 5}" for k in range(40)], rng.uniform(0, 0.3, 40))
    _, rows, info = sg.finetune_task_loss(model, training, holdout, batch, SETTINGS["primary"], 1.0, seed=3, steps=6)
    values = [row[key] for row in rows for key in ("training_loss", "holdout_loss", "nll", "gradient_norm")
              if row.get(key) is not None]
    assert values and np.all(np.isfinite(values))
    assert info["zero_fleet_training"] == 1 and info["zero_fleet_holdout"] == 1 and info["updates"] == 6
    # Only zero-fleet storms: the decision term is empty and the objective is the NLL alone.
    _, rows, info = sg.finetune_task_loss(model, training[:1], holdout[:1], batch, SETTINGS["primary"], 1.0, 3, 2)
    assert all(np.isfinite(row["nll"]) and row["training_loss"] == 0.0 for row in rows if "nll" in row)
    samples = torch.tensor(np.where(rng.random((200, 7)) < 0.4, 0.0, rng.lognormal(0, 1.5, (200, 7))))
    ordered = np.sort(samples.numpy(), axis=0)
    for fleet in (0.0, 1e-9, 0.5 * ordered[0].sum(), *np.linspace(0.0, 1.5 * ordered[159].sum(), 40)):
        plan = sg.common_quantile_plan(samples, fleet).detach().numpy()
        assert np.all(plan >= 0) and plan.sum() <= fleet + 1e-9


# --- 10. quantile_fleet --------------------------------------------------------------------------------------------

def test_quantile_fleet_uses_the_whole_binding_fleet_and_keeps_the_slack_plan():
    rng = np.random.default_rng(10)
    for _ in range(50):
        counties = int(rng.integers(1, 12))
        levels = np.sort(rng.lognormal(0.0, 1.0, size=(len(sg.QUANTILE_LEVELS), counties)), axis=0)
        totals = levels.sum(axis=1)
        for budget in (0.3 * totals[0], rng.uniform(totals[0], totals[-1]), totals[3], totals[-1] * 1.4):
            plan = sg.quantile_fleet_allocation(levels, budget)
            assert np.all(plan >= 0)
            if budget < totals[-1]:
                assert plan.sum() == pytest.approx(budget, rel=1e-12)
                assert np.all(plan <= levels[-1] + 1e-12)
            else:
                assert np.array_equal(plan, levels[-1])
        level = int(rng.integers(0, len(sg.QUANTILE_LEVELS)))  # the fleet exactly at a grid level's plan
        assert np.allclose(sg.quantile_fleet_allocation(levels, totals[level]), levels[level], rtol=1e-12)


def test_customer_weighted_quantile_fit_is_erm_in_crews():
    rng = np.random.default_rng(101)
    rows, storms = 120, 15
    x = rng.normal(size=(rows, 3))
    customers = rng.lognormal(9.0, 1.0, rows)
    fraction = np.clip(0.3 + 0.08 * x @ np.array([1.0, -0.5, 0.3]) + 0.05 * rng.normal(size=rows), 0.01, 0.99)
    storm_ids = [f"s{k % storms}" for k in range(rows)]
    prior = regression.storm_weights(storm_ids)
    query = rng.normal(size=(30, 3)) * 0.5
    for level in (0.2, 0.8):
        ours = sg.customer_weighted_quantiles(x, fraction, prior, customers, query, (level,), 0.0)[0]
        # ERM in crews: min over (b0, b) of sum_i w_i pinball(d_i - c_i (b0 + x_i b)), d = N f / 1000, c = N / 1000.
        crews_per_fraction = customers / 1000
        design = np.column_stack([np.ones(rows), x]) * crews_per_fraction[:, None]
        k = design.shape[1]
        cost = np.concatenate([np.zeros(k), level * prior, (1 - level) * prior])
        equality = np.hstack([design, np.eye(rows), -np.eye(rows)])
        bounds = [(None, None)] * k + [(0, None)] * (2 * rows)
        solved = linprog(cost, A_eq=equality, b_eq=fraction * crews_per_fraction, bounds=bounds, method="highs")
        assert solved.status == 0
        crews_erm = np.column_stack([np.ones(len(query)), query]) @ solved.x[:k]
        assert np.allclose(ours, np.clip(crews_erm, 0, 1), atol=1e-6)


# --- End to end: every fixed-layout arm once on a tiny block ---------------------------------------------------------

def tiny_context(rows, block, **overrides):
    fitting = sg.fitting_data(rows, block)
    customers = {storm: fitting.customers[fitting.index[storm]] for storm in fitting.storms}

    def storm_rng(stream, storm_id):
        return np.random.default_rng([stream, zlib.crc32(storm_id.encode())])

    def true_sampler(storm_id, size):
        rng = np.random.default_rng([99, zlib.crc32(storm_id.encode())])
        served = customers[storm_id]
        level = rng.uniform(0.01, 0.3)
        draws = level * np.exp(0.8 * rng.normal(size=(size, 1)) + 0.5 * rng.normal(size=(size, len(served))))
        return np.minimum(np.rint(np.clip(draws, 0, 1) * served), served)

    values = {"s_gen": 60, "contrastive_steps": 10, "task_steps": 10, "true_fit_draws": 20, "true_target_draws": 100,
              **overrides}
    return sg.ArmContext(rows=rows, split_rng=np.random.default_rng(5), torch_seed=11, storm_rng=storm_rng,
                         true_sampler=true_sampler, **values)


def test_every_fixed_layout_arm_runs_on_a_tiny_block(table):
    fit_rows, scored = season_split(table, 2023)
    block = rolling_evaluation.Block.build(fit_rows, group_rosters(table, [2023]), scored,
                                           regression.forecast_entry(None, None))
    selections = {"ridge": {"alpha": 1.0}, "ridge_candidate": {"alpha": 1.0}, "bandwidth": None,
                  "quantile_alpha": 0.0}
    season = rolling_evaluation.Season(block, choices=selections)
    betas = {"g2s": 1.0, "g2r": 1.0, "g1": 1.0}
    context = tiny_context(table, block)
    setting = SETTINGS["fleet_100pct"]
    fleets = season.budgets(setting)
    out = sg.fixed_layout_arms(context, block, setting, fleets, selections, list(sg.ARM_RUNNERS), betas)
    for arm, names in sg.ARM_PLANS.items():
        result = out[arm]
        assert "error" not in result, result.get("traceback")
        assert set(result["plans"]) == set(names) and result["seconds"] >= 0
        for plan in result["plans"].values():
            assert plan.shape == (len(block.rows),) and np.all(np.isfinite(plan)) and np.all(plan >= -1e-9)
            for rows, budget in zip(sg.storm_slices(block.sizes), fleets):
                assert plan[rows].sum() <= budget * (1 + 1e-9) + 1e-9
    for arm in ("g2s", "g2r", "g1", "g2p"):
        fit = out[arm]["fits"][0]
        steps = [row for row in out[arm]["training"] if row.get("training_loss") is not None]
        assert steps and fit["updates"] == len(steps) and fit["start_holdout"] is not None
        assert fit["best_holdout"] <= fit["start_holdout"]
        assert all(row["fit"] == arm and row["season"] == 2023 for row in out[arm]["training"])
    assert len(out["g0_80"]["training"]) == 1 and len(out["g0q"]["training"]) == 1
    assert out["quantile_fleet"]["fits"][0]["alpha"] in sg.QUANTILE_ALPHAS
    # A second setting reuses the block's split and maximum-likelihood fits; G2-s skips the 25% fleet by default.
    state = context.states[id(block)]
    split = (list(state.training), list(state.holdout))
    primary = sg.fixed_layout_arms(context, block, SETTINGS["primary"], season.budgets(SETTINGS["primary"]),
                                   selections, ["g0_80", "g2s"], betas)
    assert primary["g2s"]["skipped"] and primary["g0_80"]["training"] == []
    assert (state.training, state.holdout) == split and len(split[1]) == 3
    # A failing arm is recorded without stopping the others.
    broken = sg.fixed_layout_arms(context, block, setting, fleets, selections, ["g2r", "g1"], {"g1": 1.0})
    assert "KeyError" in broken["g2r"]["error"] and "plans" in broken["g1"]
    # The same seeds give the same plans.
    again = sg.fixed_layout_arms(tiny_context(table, block), block, setting, fleets, selections, ["g2s"], betas)
    assert all(np.array_equal(again["g2s"]["plans"][name], out["g2s"]["plans"][name]) for name in sg.ARM_PLANS["g2s"])
    probe = sg.gradient_probe(context, block, setting, selections)
    assert len(probe["rows"]) == len(state.training) and probe["summary"]["storms"] == len(state.training)
    for name in ("g2s", "g2r", "g2s_alpha_1"):
        assert 0 <= probe["summary"][name]["zero_share"] <= 1


# --- The fixed-layout harness: every arm wired through run_replication --------------------------------------------

@pytest.fixture(scope="module")
def fixed_source(tmp_path_factory):
    """A synthetic table whose 65 rosters fill the fixed layout's slots (6 storms per season, 5 in 2025: 36 training
    storms in 2015-2020, 14 validation and 15 test storms), read as the real table is."""
    from storm_join import simulation_run as run

    first = synthetic_rows(seed=5, storms_per_season=3, counties_per_storm=3)
    second = synthetic_rows(seed=6, storms_per_season=3, counties_per_storm=3)
    for row in second:  # storms AL04-AL06 of each season
        number = int(row["storm_id"][2:4]) + 3
        row.update(storm_id=f"AL{number:02d}{row['season']}", storm_name=f"S{number}")
    rows = [row for row in first + second if row["storm_id"] != "AL062025"]
    folder = tmp_path_factory.mktemp("fixed_layout")
    table = folder / "county_storm.csv"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with table.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    return run.load_source(table, write_candidate_features(folder / "candidate_features.csv", written))


def test_harness_constants_mirror_the_generator():
    from storm_join import simulation_pilot as pilot, simulation_run as run

    assert run.FIXED_ARMS == tuple(sg.ARM_RUNNERS) and set(run.FIXED_ARMS) == set(sg.ARM_PLANS)
    assert pilot.ARM_ORDER == run.ARMS["fixed"] and pilot.FINETUNED_ARMS == run.FINETUNED
    assert run.PLAN_NAMES["g0"] == run.G0_PLANS and not set(run.G0_PLANS) & {
        name for names in sg.ARM_PLANS.values() for name in names}


def test_fixed_layout_harness_scores_every_arm_at_its_fleets(fixed_source, tmp_path):
    """One shortened fixed-layout replication with every arm (G2-s at the 25% fleet included): each arm's plans are
    scored exactly at its fleets, the training log holds every fit, runtime.json the per-fit and per-storm timing
    records, replication.json no wall-clock value, and the aggregates follow the per-setting policies."""
    from storm_join import simulation_mechanism as sm, simulation_run as run

    mechanism = sm.Mechanism(beta0=2.0, lam=1.0, tau=1.5, rho=0.6, gamma0=-1.5, slopes=(0.13, 1.9, 0.005, 1.1, -0.43))
    cell = run.Cell("B0", "fixed", mechanism, run.FIXED_FLEETS, 1)
    arms = {arm: fleets["B0"] for arm, fleets in run.arm_fleets([cell], run.ARMS["fixed"], g2s_25=True).items()}
    draws = run.Draws(planning=300, validation=300, scoring=200, s_ref_small=100, s_ref_large=100, s_ref_limit=6,
                      pseudo=50, inference=200)
    shorten = {"training_samples": 40, "contrastive_steps": 2, "task_steps": 2, "true_fit_draws": 10,
               "true_target_draws": 50}
    betas = {"g1": 1.0, "g2s": 1.0, "g2r": 10.0, "g2p": 1.0}
    record = run.run_replication(cell, 0, 11, tmp_path, "hash", fixed_source, draws=draws, arms=arms, betas=betas,
                                 s_gen=40, arm_settings=shorten)
    assert record["arms"]["failed"] == {} and record["arms"]["run"] == list(run.ARMS["fixed"])
    assert len(record["scored_storms"]) == 15
    for setting in run.FIXED_FLEETS:
        extra = [name for arm in run.ARMS["fixed"] if setting in arms[arm] for name in run.plan_names(arm)]
        assert record["policies"][setting] == [*rolling_evaluation.POLICIES, *extra, "EL*", "CV*", "oracle"]
    assert "gendfl_scen_cvar_90" in record["policies"]["primary"]  # G2-s at 25% with --g2s-25
    assert "gendfl_true_cvar_90" not in record["policies"]["primary"]  # the perfect-proxy pair at 50% and 100% only
    folder = run.replication_folder(tmp_path, cell, 0)
    storms = run.read_gzip_csv(folder / "storms.csv.gz")
    assert len(storms) == 15 * sum(len(policies) for policies in record["policies"].values())

    training = run.read_gzip_csv(folder / "training.csv.gz")
    fitted = {(row["arm"], row["setting"]) for row in training if row["training_loss"]}
    assert fitted == {(arm, setting) for arm in ("g2s", "g2r", "g1", "g2p") for setting in arms[arm]}
    assert sorted(row["arm"] for row in training if not row["training_loss"] and not row["holdout_loss"]) == \
        ["g0", "g0_80", "g0q"]  # one maximum-likelihood row each
    assert not any("seconds" in name for name in training[0])
    assert "seconds" not in (folder / "replication.json").read_text()
    fits = {(fit["arm"], fit["setting"]): fit for fit in record["arms"]["fits"]}
    assert all(fits[(arm, setting)]["beta"] == betas[arm] and fits[(arm, setting)]["start_holdout"] is not None
               for arm in ("g2s", "g2r", "g1", "g2p") for setting in arms[arm])

    runtime = json.loads((folder / "runtime.json").read_text())
    timing = runtime["arm_timing"]
    plans = [entry for entry in timing if entry["kind"] == "plan"]
    assert {entry["scenarios"] for entry in plans} == {40}
    assert sorted((entry["arm"], entry["setting"]) for entry in plans) == sorted(
        (arm, setting) for arm in run.ARMS["fixed"] if arm != "quantile_fleet" for setting in arms[arm]
        for _ in range(15))
    finetunes = [entry for entry in timing if entry["kind"] == "finetune"]
    assert sorted((entry["arm"], entry["setting"]) for entry in finetunes) == sorted(
        (arm, setting) for arm in ("g2s", "g2r", "g1", "g2p") for setting in arms[arm])
    assert all(entry["scenarios"] == 40 and entry["seconds"] >= 0 for entry in finetunes)
    assert {"plan", "fit", "finetune", "forecasts", "proxy", "true_draws", "problems", "call"} <= \
        {entry["kind"] for entry in timing}
    assert {entry["fit"] for entry in timing if entry["kind"] == "fit"} == {"g0", "g0_80", "g0q", "quantile_fleet"}
    assert set(runtime["arms_seconds"]) == set(run.ARMS["fixed"]) and runtime["arm_failures"] == []

    run.aggregate(tmp_path)
    rows = run.read_gzip_csv(tmp_path / "replications.csv.gz")
    assert {(row["setting"], row["policy"]) for row in rows} == {
        (setting, policy) for setting in run.FIXED_FLEETS for policy in record["policies"][setting]}
    assert len(run.read_gzip_csv(tmp_path / "gendfl_training.csv.gz")) == len(training)

    # Test 12 for the fine-tuned arms: the same replication again gives byte-identical outputs.
    run.run_replication(cell, 0, 11, tmp_path / "again", "hash", fixed_source, draws=draws, arms=arms, betas=betas,
                        s_gen=40, arm_settings=shorten)
    again = run.replication_folder(tmp_path / "again", cell, 0)
    for name in ("storms.csv.gz", "replication.json", "training.csv.gz"):
        assert (folder / name).read_bytes() == (again / name).read_bytes(), name
