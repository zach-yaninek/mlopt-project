"""Tests of the simulation study's learned generators (storm_join/simulation_plan.md, "Tests", item 7)."""

import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal

torch = pytest.importorskip("torch")  # the generator needs torch (run with --with torch==2.9.1)
sg = pytest.importorskip("storm_join.simulation_generator")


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
