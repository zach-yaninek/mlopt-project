"""The simulation study's run harness (storm_join/simulation_plan.md, "Implementation plan", item 6).

A replication of a cell simulates one table on the real rosters (simulation_mechanism), runs the existing pipeline on
it unchanged except for its runtime, and scores every captured plan against its storm's true conditional law
(simulation_references). The module holds:

- ``apply_patches``: the runtime patches, applied inside each simulation worker and nowhere else: the vectorized
  expected-loss dispatch, reduced neighbor, scenario and robust grids, 200 bootstrap draws, and the frontier and
  whole-crew analyses stubbed out. None of them changes fleets, realized demand or the Ridge forecasts, and no
  existing module changes behavior outside the context manager.
- ``capture``: a wrapper on rolling_evaluation.storm_losses that records (setting, block, fleets, plans) whenever the
  plans hold every pipeline policy, that is once per test season and setting; ``select``'s calls carry only
  {"plan": ...} and are skipped.
- ``Cell`` and ``CELLS``, the plan's cells, built from calibration.json.
- ``run_replication``: the layout (stream 0, with N-'s halving sub-stream or N+'s twins), the labels (stream 1), the
  simulated table, features file and truth sidecar, the patched pipeline, then for every scored test storm EL* and
  CV* (streams 2 and 3) and the population scores of every plan on shared scoring draws (stream 4), all keyed by the
  storm's real roster and copy and drawn once per storm for every setting. It writes storms.csv.gz, replication.json,
  training.csv.gz and runtime.json into runs/<layout>/<cell>/<replication>/; only runtime.json holds wall-clock
  values, and the simulated table and the raw rolling outputs are kept for replication 0 only.
- ``extra_arms``: the hook for the generator arms: G0 (``g0_arm``) in both layouts and, in the fixed layout, the
  Gen-DFL and Ban-Rudin arms of simulation_generator.fixed_layout_arms, each run only at the (cell, setting) pairs
  its harness block plans for it. An arm that errs, or lacks one of its plans in any season block of a setting where
  it is planned, is recorded in replication.json and dropped from the replication; the policies are stored per
  setting, so an arm planned at some fleets only is scored only there. Each arm call returns timing records (per fit
  and per storm), which go to runtime.json unsummed.
- ``main``: one chunk of a harness, with its block in config.json, the configuration hash, resumption and the
  110-minute dispatch rule; ``aggregate`` rebuilds the committed aggregates; ``fidelity_check`` runs the patched
  pipeline once on the real table against the saved main run.

A harness's configuration hash is the SHA-256 of its config.json block (canonical JSON: sorted keys, no spaces), a
newline, and the bytes of calibration.json, so adding another harness's block leaves it unchanged. The block is
written before the harness's first chunk and records the commit it runs; each chunk runs from a git worktree checked
out at that commit (``git worktree add <folder> <commit>``) and refuses to start when any storm_join/*.py file there
differs from it.

usage:
  python -m storm_join.simulation_run --layout rolling [--cells B0,F-,...|all] [--replications R] [--workers 4]
         [--output-dir DIR] [--pilot] [--resume] [--slowest SECONDS] [--allow-uncommitted]
  python -m storm_join.simulation_run --layout fixed --betas g1=B,g2s=B,g2r=B [--arms g0,g0_80,...] [--g2s-25]
         [--pilot-record FILE] [the options above]
  python -m storm_join.simulation_run --aggregate [--output-dir DIR]
  python -m storm_join.simulation_run --fidelity-check --output-dir DIR

The fixed-layout block records the arms (default: every fixed-layout arm), the frozen betas (G2-p takes G2-s's),
whether G2-s runs at the 25% fleet, the cells and fleets each arm runs at, S_gen (250 under shrinkage step 4) and,
with --pilot-record, the Gen-DFL pilot's decision record (path, SHA-256 and its decisions); all are covered by the
configuration hash.

The default output directory is storm_join/results/simulation; any other must lie outside storm_join/results, and a
pilot (--pilot, seed root 20261120) never writes inside storm_join/results. Without --resume a chunk refuses to start
when any of its replications already has outputs; with it, replications whose outputs (or committed aggregate rows)
carry the same configuration hash are skipped and a different hash is reported, never overwritten. Every chunk
stops dispatching once the elapsed time plus the slowest replication time (seen so far, or --slowest) exceeds 110
minutes, and rebuilds the aggregates when its workers finish.
"""

import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
import platform
import queue
import shutil
import subprocess
import time
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from . import regression, rolling_evaluation, simulation_mechanism as sm, simulation_references as sr
from .baselines import storm_slices
from .candidate_report import multiplicities
from .regression import CANDIDATE_FEATURES, RESULTS
from .risk_allocation import cvar
from .simulation_calibrate import SIMULATION_RESULTS, within
from .simulation_dispatch import fast_expected_loss_dispatch

REDUCED_GRIDS = {
    "knn": [{"k": k} for k in (10, 25, 60)],
    "tree": [{"max_depth": depth, "min_samples_leaf": leaf} for depth, leaf in ((2, 5), (3, 10), (None, 10))],
    "rf": [{"max_depth": depth, "min_samples_leaf": 8, "max_features": 0.5, "n_estimators": 100}
           for depth in (3, None)],
}
REDUCED_BANDWIDTHS = (None, 1.0)
REDUCED_GAMMAS = (1, 4)
REDUCED_BOOTSTRAP = 200

PACKAGE = Path(__file__).resolve().parent
REPOSITORY = PACKAGE.parent
PLAN = PACKAGE / "simulation_plan.md"
CALIBRATION = SIMULATION_RESULTS / "calibration.json"
CONFIG = "config.json"
REAL_SUMMARY = RESULTS / "rolling_summary.json"
LAYOUTS = ("rolling", "fixed")
ROLLING_SEASONS = sm.TEST_SEASONS
FIXED_SEASONS = (sm.FIXED_TEST,)
SHIFT_SEASONS = tuple(range(2021, 2026))
CELL_ORDER = {"rolling": ("B0", "F-", "F+", "T0", "TC", "TS", "R-", "R+", "N-", "N+", "S"),
              "fixed": ("B0", "TC", "F+", "I0")}
B0_FLEETS = ("primary", "fleet_10pct", "fleet_50pct", "fleet_100pct")
CELL_FLEETS = ("primary", "fleet_100pct")
FIXED_FLEETS = ("primary", "fleet_50pct", "fleet_100pct")
MAIN, SEASONS_2021_2025, N_MINUS_KEPT = "main", "seasons_2021_2025", "n_minus_kept"
ANALYSIS_SETS = (MAIN, SEASONS_2021_2025, N_MINUS_KEPT)
REFERENCES = ("EL*", "CV*")
ORACLE = "oracle"
STORM_TAIL_LEVELS = (0.8, 0.9)
REALIZED_TAIL_LEVELS = (rolling_evaluation.TAIL_LEVEL, 0.9)
GAP_TOLERANCE = 1e-9
INFERENCE_DRAWS = 2000  # the real run's storm-bootstrap draws
PSEUDO_REALIZATIONS = 200
INFERENCE_PAIR = ("quantile", "storm_scenarios")
S_GEN = 500  # generator draws per query roster (recorded in the configuration block)
S_GEN_STEP_4 = 250  # shrinkage step 4
STEP_2_S_REF = 1000  # shrinkage step 2: S_ref for every roster
G0_PLANS = ("gen_mle_el", "gen_mle_cvar_90")
FIXED_ARMS = ("g0_80", "g2s", "g2r", "g1", "g0q", "g2p", "quantile_fleet")  # simulation_generator.ARM_RUNNERS
ARMS = {"rolling": ("g0",), "fixed": ("g0", *FIXED_ARMS)}  # every extra arm of each layout, in run order
FINETUNED = ("g1", "g2s", "g2r", "g2p")  # the arms with a frozen beta (G2-p takes G2-s's)
BETA_GRID = (0.1, 1.0, 10.0)
PERFECT_PROXY, PERFECT_PROXY_CELLS = ("g0q", "g2p"), ("B0", "TC", "F+")
LAYOUT_STEPS = {"rolling": (1, 2, 3, 4, 5), "fixed": (2, 4, 6)}  # the shrinkage steps each harness's pilot can trigger
PLAN_NAMES = {"g0": G0_PLANS}  # an extra arm's plans (the fixed-layout arms' are simulation_generator.ARM_PLANS)
CHUNK_MINUTES = 110
REALIZED_TOLERANCE = 1e-9
KEEP_MARGIN = 8
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS")
PACKAGES = ("numpy", "scipy", "scikit-learn", "torch")


# ---------------------------------------------------------------------------------------------------------------
# Runtime patches and the capture
# ---------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def apply_patches():
    """Patch rolling_evaluation (and rolling_paired) for the simulation's runtime, restoring everything on exit."""
    from . import rolling_paired

    saved = {
        (rolling_evaluation, "expected_loss_dispatch"): rolling_evaluation.expected_loss_dispatch,
        (rolling_evaluation, "SCENARIO_BANDWIDTHS"): rolling_evaluation.SCENARIO_BANDWIDTHS,
        (rolling_evaluation, "ROBUST_GAMMAS"): rolling_evaluation.ROBUST_GAMMAS,
        (rolling_evaluation, "BOOTSTRAP_DRAWS"): rolling_evaluation.BOOTSTRAP_DRAWS,
        (rolling_evaluation, "frontier"): rolling_evaluation.frontier,
        (rolling_evaluation, "integer_versions"): rolling_evaluation.integer_versions,
        (rolling_paired, "BOOTSTRAP_DRAWS"): rolling_paired.BOOTSTRAP_DRAWS,
    }
    grids = {name: list(grid) for name, grid in rolling_evaluation.GRIDS.items()}
    try:
        rolling_evaluation.expected_loss_dispatch = fast_expected_loss_dispatch
        rolling_evaluation.SCENARIO_BANDWIDTHS = REDUCED_BANDWIDTHS
        rolling_evaluation.ROBUST_GAMMAS = REDUCED_GAMMAS
        rolling_evaluation.BOOTSTRAP_DRAWS = REDUCED_BOOTSTRAP
        rolling_paired.BOOTSTRAP_DRAWS = REDUCED_BOOTSTRAP
        rolling_evaluation.frontier = lambda season, budgets: []
        rolling_evaluation.integer_versions = lambda season, budgets, plans: []
        for name, grid in REDUCED_GRIDS.items():  # the shared dict keeps its keys, so POLICIES is unchanged
            rolling_evaluation.GRIDS[name] = grid
        yield
    finally:
        for (module, name), value in saved.items():
            setattr(module, name, value)
        for name, grid in grids.items():
            rolling_evaluation.GRIDS[name] = grid


@contextlib.contextmanager
def patched(module, name, value):
    """Set one module attribute for the duration of the block."""
    saved = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, saved)


@dataclass
class Capture:
    """One test season block under one setting, as rolling_evaluation.run scored it."""

    setting: rolling_evaluation.Setting
    block: rolling_evaluation.Block
    budgets: np.ndarray
    plans: dict
    results: list  # storm_losses' own rows, one per storm in block order


@contextlib.contextmanager
def capture():
    """Record (setting, block, fleets, plans) of every storm_losses call whose plans hold every pipeline policy.

    ``run`` makes one such call per test season and setting; ``select`` scores one candidate plan at a time
    ({"plan": ...}) and is skipped. The original function is restored on exit.
    """
    original = rolling_evaluation.storm_losses
    captured = []

    def recording(block, setting, budgets, plans):
        results = original(block, setting, budgets, plans)
        if all(name in plans for name in rolling_evaluation.POLICIES):
            captured.append(Capture(setting, block, np.array(budgets, dtype=float),
                                    {name: np.array(plan, dtype=float) for name, plan in plans.items()}, results))
        return results

    rolling_evaluation.storm_losses = recording
    try:
        yield captured
    finally:
        rolling_evaluation.storm_losses = original


# ---------------------------------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cell:
    """One cell of the design: its layout, mechanism, fleets (pipeline setting names) and replication count.

    ``mechanism`` draws every storm outside ``shift_seasons``, whose storms ``shifted`` draws (cell S). ``halving``
    keeps half of each season's storms (N-) and ``twins`` adds a twin per storm (N+).
    """

    name: str
    layout: str
    mechanism: object
    fleets: tuple
    replications: int
    halving: bool = False
    twins: bool = False
    shifted: object = None
    shift_seasons: tuple = ()

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {self.layout!r}")
        names = [setting.name for setting in rolling_evaluation.all_settings()]
        if any(name not in names for name in self.fleets):
            raise ValueError(f"Unknown pipeline settings {self.fleets}")

    def mechanism_of(self, season):
        return self.shifted if self.shifted is not None and season in self.shift_seasons else self.mechanism

    def to_dict(self):
        return {"name": self.name, "layout": self.layout, "fleets": list(self.fleets),
                "replications": self.replications,
                "family": "in_family" if isinstance(self.mechanism, sm.InFamily) else "declared",
                "mechanism": self.mechanism.to_dict(), "halving": self.halving, "twins": self.twins,
                "shifted": None if self.shifted is None else self.shifted.to_dict(),
                "shift_seasons": list(self.shift_seasons)}


def build_cells(calibration):
    """The plan's cells from calibration.json, by layout, in the plan's order.

    Rolling: B0 (30 replications, 10/25/50/100% fleets); F-, F+, T0, TC, TS, R-, R+ (when rho_levels says it runs),
    N-, N+ and S (20 each, 25% and 100%). Fixed: B0 (30) and TC, F+ and I0 (20 each), at 25/50/100%. N- and N+ use B0's
    mechanism with halving or twins; S uses B0's before 2021 and S_shifted in 2021-2025; I0 the in-family law.
    """
    mechanisms = calibration["cells"]

    def declared(name):
        return sm.Mechanism.from_dict(mechanisms[name])

    base = declared("B0")
    rolling = [Cell("B0", "rolling", base, B0_FLEETS, 30)]
    rolling += [Cell(name, "rolling", declared(name), CELL_FLEETS, 20) for name in ("F-", "F+", "T0", "TC", "TS", "R-")]
    if calibration["rho_levels"]["r_plus_runs"]:
        rolling.append(Cell("R+", "rolling", declared("R+"), CELL_FLEETS, 20))
    rolling += [Cell("N-", "rolling", base, CELL_FLEETS, 20, halving=True),
                Cell("N+", "rolling", base, CELL_FLEETS, 20, twins=True),
                Cell("S", "rolling", base, CELL_FLEETS, 20, shifted=declared("S_shifted"), shift_seasons=SHIFT_SEASONS)]
    fixed = [Cell("B0", "fixed", base, FIXED_FLEETS, 30)]
    fixed += [Cell(name, "fixed", declared(name), FIXED_FLEETS, 20) for name in ("TC", "F+")]
    fixed.append(Cell("I0", "fixed", sm.InFamily.from_dict(calibration["in_family"]), FIXED_FLEETS, 20))
    return {"rolling": {cell.name: cell for cell in rolling}, "fixed": {cell.name: cell for cell in fixed}}


@cache
def cells(path=CALIBRATION):
    return build_cells(json.loads(Path(path).read_text()))


def __getattr__(name):
    """``CELLS`` is built from calibration.json on first use, so importing this module never needs the file."""
    if name == "CELLS":
        return cells()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------------------------------------------
# The simulated table
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    """The real table behind every replication: rows with the candidate features, the C3 linear design and its
    storm-weighted standardization (fitted on the real eligible rows, as the calibration fitted them), and the
    table's own header."""

    rows: list
    design: regression.Design
    standardization: tuple
    fields: list
    table: Path
    features: Path


def load_source(table=RESULTS / "county_storm.csv", features=CANDIDATE_FEATURES):
    rows = regression.read_table(table, features)
    design, standardization = sm.linear_design(rows)
    return Source(rows, design, standardization, sm.table_fields(table), Path(table), Path(features))


def check_source(source, calibration):
    """Refuse a real table, features file or linear design other than the ones calibration.json was fitted on."""
    problems = []
    inputs = calibration["inputs"]
    if regression.sha256(source.table) != inputs["table_sha256"]:
        problems.append(f"{source.table} is not the calibrated table")
    if regression.sha256(source.features) != inputs["features_sha256"]:
        problems.append(f"{source.features} is not the calibrated features file")
    recorded = calibration["linear_design"]
    fills = [list(fill) for fill in source.design.fills]
    if (list(source.design.extras) != recorded["extras"] or len(fills) != len(recorded["fills"])
            or any(a[0] != b[0] or abs(a[1] - b[1]) > 1e-12 for a, b in zip(fills, recorded["fills"]))
            or not np.allclose(source.standardization[0], recorded["mean"], rtol=0, atol=1e-12)
            or not np.allclose(source.standardization[1], recorded["scale"], rtol=0, atol=1e-12)):
        problems.append("the C3 linear design differs from calibration.json's")
    if problems:
        raise SystemExit("The replication inputs differ from the calibration's: " + "; ".join(problems))


@dataclass(frozen=True)
class Simulated:
    """One replication's layout, the simulated table's rows (layout order), their drivers and labels."""

    layout: tuple
    rows: list
    drivers: sm.Drivers
    labels: np.ndarray


def cell_layout(rows, cell, root, replication):
    """The cell's layout from stream 0, with N-'s halving sub-stream or N+'s twins."""
    halving = sm.stream_rng(root, replication, sm.LAYOUT, sm.HALVING) if cell.halving else None
    return sm.make_layout(rows, cell.layout, sm.stream_rng(root, replication, sm.LAYOUT), halving_rng=halving,
                          twins=cell.twins)


def n_minus_kept(rows, root, replication):
    """The real roster indices N- keeps in this replication: its halving sub-stream replayed on the base layout."""
    layout = sm.make_layout(rows, "rolling", sm.stream_rng(root, replication, sm.LAYOUT),
                            halving_rng=sm.stream_rng(root, replication, sm.LAYOUT, sm.HALVING))
    return {entry.roster for entry in layout}


def simulate(cell, source, root, replication):
    """The layout and one label per row: each storm's draw from stream 1, keyed by its real roster index and copy
    index, from that storm's mechanism (per season in cell S)."""
    layout = cell_layout(source.rows, cell, root, replication)
    count = len(sm.layout_rows(source.rows, layout)[0])
    placeholder = sm.simulated_rows(source.rows, layout, np.zeros(count, dtype=np.int64))
    drivers = sm.Drivers.from_rows(placeholder, source.design, source.standardization)
    labels = np.empty(count, dtype=np.int64)
    for position, entry in enumerate(layout):
        index = drivers.rows_of(position)
        rng = sm.storm_rng(root, replication, sm.LABELS, entry.roster, entry.copy)
        fractions = sm.sample_storm(cell.mechanism_of(entry.season), drivers, position, 1, rng)[0]
        labels[index] = sm.labels_from_fractions(fractions, drivers.customers[index])
    return Simulated(layout, sm.simulated_rows(source.rows, layout, labels), drivers, labels)


def seeds_record(cell, root, replication):
    return {"root": root, "replication": replication,
            "streams": {"layout": sm.LAYOUT, "labels": sm.LABELS, "reference": sm.REFERENCE,
                        "validation": sm.VALIDATION, "scoring": sm.SCORING, "training": sm.TRAINING,
                        "generator": sm.GENERATOR},
            "halving_substream": sm.HALVING if cell.halving else None,
            "keys": "SeedSequence(root, spawn_key=(replication, stream)) for the layout, with the halving sub-stream "
                    "appended; (replication, stream, real roster index, copy index) for per-storm draws"}


def write_inputs(folder, source, simulated, cell, seeds):
    """The simulated table (the real header), the features file (no sidecar) and the truth sidecar."""
    inputs = folder / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    sm.write_table(inputs / "county_storm.csv", simulated.rows, source.fields)
    sm.write_features(inputs / "features.csv", simulated.rows)
    sm.write_truth(folder / "truth.json", source.rows, simulated.layout, cell.to_dict(), seeds, cell.mechanism)
    return inputs / "county_storm.csv", inputs / "features.csv"


# ---------------------------------------------------------------------------------------------------------------
# Analysis sets, storm tails and the inference check
# ---------------------------------------------------------------------------------------------------------------

def analysis_sets(cell):
    """main for every cell; rolling B0 adds seasons_2021_2025 and n_minus_kept, and N+ adds n_minus_kept (the storms
    the S and N- contrasts share)."""
    if cell.layout == "rolling" and cell.name == "B0":
        return ANALYSIS_SETS
    if cell.layout == "rolling" and cell.twins:
        return (MAIN, N_MINUS_KEPT)
    return (MAIN,)


def membership(cell, entry, kept):
    """The analysis sets of one test storm. main holds every test storm, except that N+ keeps its originals, N- has
    only its kept storms anyway, and S keeps seasons 2021-2025."""
    original = entry.copy == 0
    sets = {MAIN: original and (entry.season in cell.shift_seasons if cell.shift_seasons else True)}
    names = analysis_sets(cell)
    if SEASONS_2021_2025 in names:
        sets[SEASONS_2021_2025] = entry.season in SHIFT_SEASONS
    if N_MINUS_KEPT in names:
        sets[N_MINUS_KEPT] = original and entry.roster in kept
    return sets


class PooledTail:
    """The storm tails of one (setting, analysis set, policy), kept exactly from the only draws that can reach them.

    The storm tail at level a is the CVaR of the losses pooled over the set's ``storms`` storms (equal storm weights)
    and their ``draws`` draws each, with the effective number of storms in its tail, as
    simulation_references.storm_tail computes them from every loss. Every pooled draw has the same weight, so the
    tail at the lowest level lies within the largest ceil((1 - a) storms draws) losses. Only those are kept (with
    their storms, in arrival order, so ties resolve as in storm_tail's stable sort), and the rest of each storm's
    per-draw losses is dropped as soon as the storm has been added.
    """

    def __init__(self, storms, draws, levels=STORM_TAIL_LEVELS):
        self.storms, self.draws, self.levels = storms, draws, tuple(levels)
        total = storms * draws
        self.keep = min(total, math.ceil((1 - min(self.levels)) * total) + KEEP_MARGIN)
        self.values, self.owners, self.size, self.added = [], [], 0, 0
        self.floor = None

    def add(self, storm, losses):
        """Add the next storm (its position in the set, in arrival order) and its loss on each draw."""
        losses = np.asarray(losses, dtype=float)
        if self.added >= self.storms or losses.shape != (self.draws,):
            raise ValueError(f"Expected {self.storms} storms of {self.draws} draws each")
        self.added += 1
        if self.floor is not None:
            losses = losses[losses > self.floor]  # at least ``keep`` earlier losses rank above these
        if len(losses):
            self.values.append(losses)
            self.owners.append(np.full(len(losses), storm, dtype=np.int16))
            self.size += len(losses)
        if self.size > self.keep + max(self.keep // 2, 4 * self.draws):
            self._prune()

    def _prune(self):
        values, owners = np.concatenate(self.values), np.concatenate(self.owners)
        if len(values) > self.keep:
            threshold = float(np.partition(values, len(values) - self.keep)[len(values) - self.keep])
            take = values > threshold
            take[np.flatnonzero(values == threshold)[:self.keep - int(take.sum())]] = True
            values, owners, self.floor = values[take], owners[take], threshold
        self.values, self.owners, self.size = [values], [owners], len(values)

    def tails(self):
        """{level: (CVaR, effective storm count)}, computed as risk_allocation.cvar and storm_tail compute them."""
        if self.added != self.storms:
            raise ValueError(f"{self.added} of {self.storms} storms were added")
        self._prune()
        values, owners = self.values[0], self.owners[0]
        total = self.storms * self.draws
        weight = 1.0 / total
        normalized = weight / np.full(total, weight).sum()  # cvar normalizes the weights by their sum
        order = np.argsort(-values, kind="stable")
        ordered, owner = values[order], owners[order]
        out = {}
        for level in self.levels:
            tail_mass = np.cumsum(np.full(len(ordered), normalized))
            var = float(ordered[min(int(np.searchsorted(tail_mass, 1 - level)), len(ordered) - 1)])
            value = var + normalized * float(np.maximum(ordered - var, 0).sum()) / (1 - level)
            cumulative = np.cumsum(np.full(len(ordered), weight))
            take = np.minimum(weight, np.maximum((1 - level) - (cumulative - weight), 0.0))
            share = np.bincount(owner, weights=take, minlength=self.storms) / (1 - level)
            out[level] = (float(value), float(1.0 / np.sum(share ** 2)))
        return out


def prescriptiveness(means, oracle_means, anchor):
    """P per policy (last axis) from mean losses; NaN everywhere where the covariate-free gap is at most 1e-9."""
    means, oracle_means = np.asarray(means, dtype=float), np.asarray(oracle_means, dtype=float)
    gap = means[..., anchor] - oracle_means
    valid = gap > GAP_TOLERANCE
    return np.where(valid[..., None], (means[..., anchor, None] - means) / np.where(valid, gap, 1.0)[..., None],
                    np.nan)


def inference(results, population, pseudo_losses, pseudo_oracle, draws=INFERENCE_DRAWS, pair=INFERENCE_PAIR):
    """The secondary check of the real-data inference for one B0 replication (primary setting, main set).

    ``results`` are the pipeline's storm rows (run order), ``population`` maps every policy and 'oracle' to its
    per-storm true expected losses, and ``pseudo_losses`` (storms, K, policies) and ``pseudo_oracle`` (storms, K)
    hold K pseudo-realizations: one scoring draw per test storm, with the plans held fixed. The realized-label P and
    its interval come from rolling_evaluation.bootstrap_summary at ``draws`` storm resamples (the real run's 2,000);
    the same resamples, drawn as it draws them, give the pseudo-realizations' intervals and the paired intervals of
    ``pair``, vectorized. Targets: the same-storm P_PF of these plans and its paired difference.
    """
    policies = list(rolling_evaluation.POLICIES)
    anchor, first, second = (policies.index(name) for name in ("unconditional", *pair))
    n = len(results)
    with patched(rolling_evaluation, "BOOTSTRAP_DRAWS", draws):
        summary = rolling_evaluation.bootstrap_summary(results, policies,
                                                       np.random.default_rng(rolling_evaluation.SEED))
    counts = multiplicities(np.random.default_rng(rolling_evaluation.SEED).integers(0, n, size=(draws, n)), n)
    realized = np.array([[row[f"{name}_loss"] for name in policies] for row in results])
    oracle = np.array([row["oracle_loss"] for row in results])
    losses = np.concatenate([realized[:, None, :], pseudo_losses], axis=1)
    oracles = np.concatenate([oracle[:, None], pseudo_oracle], axis=1)
    samples = losses.shape[1]
    resampled = prescriptiveness((counts @ losses.reshape(n, -1)).reshape(draws, samples, len(policies)) / n,
                                 counts @ oracles / n, anchor)
    point = prescriptiveness(losses.mean(axis=0), oracles.mean(axis=0), anchor)
    difference = resampled[:, :, first] - resampled[:, :, second]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanpercentile(resampled, [2.5, 97.5], axis=0)
        difference_low, difference_high = np.nanpercentile(difference, [2.5, 97.5], axis=0)
    means = np.array([np.mean(population[name]) for name in policies])
    target = prescriptiveness(means, float(np.mean(population[ORACLE])), anchor)
    for column, name in enumerate(policies):  # the vectorized resamples reproduce bootstrap_summary's interval
        saved = summary["policies"][name]["prescriptiveness_95ci"]
        regenerated = [low[0, column], high[0, column]]
        if (saved is None) != (not np.isfinite(regenerated).all()) or (
                saved is not None and np.max(np.abs(np.subtract(saved, regenerated))) > 1e-9):
            raise AssertionError(f"The vectorized resamples do not reproduce {name}'s interval: {saved} {regenerated}")

    def counted(lows, highs, value):
        """How many pseudo-realizations have an interval, cover the target, and exclude zero."""
        defined = np.isfinite(lows) & np.isfinite(highs)
        covered = (defined & (lows <= value) & (value <= highs)) if np.isfinite(value) else np.zeros_like(defined)
        return {"pseudo_realizations": len(lows), "pseudo_defined": int(defined.sum()),
                "pseudo_covered": int(covered.sum()),
                "pseudo_excludes_zero": int((defined & ((lows > 0) | (highs < 0))).sum())}

    rows = []
    for column, name in enumerate(policies):
        values = summary["policies"][name]
        interval = values["prescriptiveness_95ci"] or [None, None]
        rows.append({"statistic": "P", "policy": name, "storms": n, "realized": values["prescriptiveness"],
                     "realized_lo": interval[0], "realized_hi": interval[1], "population": target[column],
                     **counted(low[1:, column], high[1:, column], target[column])})
    population_difference = target[first] - target[second]
    rows.append({"statistic": "P_difference", "policy": f"{pair[0]}-{pair[1]}", "storms": n,
                 "realized": point[0, first] - point[0, second], "realized_lo": difference_low[0],
                 "realized_hi": difference_high[0], "population": population_difference,
                 **counted(difference_low[1:], difference_high[1:], population_difference)})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# One replication
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Draws:
    """True draws per storm: EL*'s planning draws (CV* takes the first s_ref of them), validation and scoring draws,
    and the inference check's pseudo-realizations and storm resamples. The plan's values by default."""

    planning: int = sr.S_REF_EL
    validation: int = sr.VALIDATION_DRAWS
    scoring: int = sr.SCORING_DRAWS
    s_ref_small: int = sr.S_REF_SMALL
    s_ref_large: int = sr.S_REF_LARGE
    s_ref_limit: int = sr.S_REF_LIMIT
    pseudo: int = PSEUDO_REALIZATIONS
    inference: int = INFERENCE_DRAWS

    def s_ref(self, counties):
        return sr.s_ref(counties, self.s_ref_small, self.s_ref_large, self.s_ref_limit)


DRAWS = Draws()


@dataclass
class ArmInputs:
    """What the extra arms read besides the captured block: ``storm_rng(stream, storm_id)``, a storm's per-storm
    generator (keyed by its real roster and copy; stream 6 gives the planning draws every arm shares), the S_gen
    draws per query roster, and in the fixed layout the replication's simulation_generator.ArmContext and the frozen
    betas ({"g1", "g2s", "g2r", "g2p"})."""

    storm_rng: Callable
    s_gen: int = S_GEN
    context: object = None
    betas: dict | None = None


def plan_names(arm):
    """The plans an extra arm returns: G0's here, the fixed-layout arms' in simulation_generator.ARM_PLANS."""
    if arm in PLAN_NAMES:
        return tuple(PLAN_NAMES[arm])
    from . import simulation_generator as sg

    if arm not in sg.ARM_PLANS:
        raise ValueError(f"Unknown extra arm {arm!r}")
    return tuple(sg.ARM_PLANS[arm])


def extra_arms(block, setting, fleets, selections, arms, inputs):
    """The extra arms' plans for one captured season block and setting: the generator-arm hook.

    ``fleets`` are the block's captured fleets under ``setting``, ``selections`` the run's choices for that season,
    ``arms`` the arms planned at this (cell, setting) and ``inputs`` an ArmInputs. Each arm runs in its own
    try/except, so a failure never discards the other arms. Returns {arm: result}: "plans" ({plan name: crews aligned
    with block.rows}), "training" (training-log rows), "fits" (per-fit summaries) and "cvar_ties"; or "error" with
    its "traceback"; or "skipped" for an arm that does not run at this setting. Every result also carries "seconds",
    the call's wall time, and "timing", its timing records (``timing_records``); neither reaches replication.json.
    """
    season = int(block.rows[0]["season"])
    samples = getattr(inputs.context, "training_samples", None)
    out = {}
    for arm in arms:
        events = []
        began = time.perf_counter()
        try:
            with instrumented(events):
                result = dict(run_arm(arm, block, setting, fleets, selections, inputs))
        except Exception as error:  # noqa: BLE001 - recorded, and the other arms keep running
            result = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(limit=5)}
        seconds = time.perf_counter() - began
        result.update(seconds=seconds,
                      timing=timing_records(arm, season, setting.name, result, events, seconds, samples))
        out[arm] = result
    return out


def run_arm(arm, block, setting, fleets, selections, inputs):
    """One arm at one (block, setting): G0 (and test stand-ins) through ARM_FUNCTIONS, every other arm through
    simulation_generator.fixed_layout_arms with the replication's ArmContext and the frozen betas."""
    if arm in ARM_FUNCTIONS:
        return ARM_FUNCTIONS[arm](block, setting, fleets, selections, inputs)
    if inputs.context is None:
        raise ValueError(f"{arm} needs the fixed layout's ArmContext")
    from . import simulation_generator as sg

    return sg.fixed_layout_arms(inputs.context, block, setting, fleets, selections, [arm], inputs.betas or {})[arm]


_FITTED = {}  # per process: G0's fit of the block it saw last, shared by that block's settings


def g0_arm(block, setting, fleets, selections, inputs):
    """G0, the maximum-likelihood generator: fitted once per season block on all its fitting storms, then planned
    at every setting's fleets from the stream-6 base normals that every arm shares (plans gen_mle_el and
    gen_mle_cvar_90)."""
    import torch

    from . import simulation_generator as sg

    torch.set_num_threads(1)
    season = int(block.rows[0]["season"])
    training, fits = [], []
    if _FITTED.get("g0", (None,))[0] is not block:
        began = time.perf_counter()
        model, standardization, info = sg.fit_g0(block)
        _FITTED["g0"] = (block, model, standardization, info)
        training = [{"fit": "g0", "season": season, "step": info["iterations"], "nll": info["nll"]}]
        fits = [{"fit": "g0", "season": season, "iterations": info["iterations"], "nll": info["nll"],
                 "seconds": time.perf_counter() - began}]
    _, model, standardization, _ = _FITTED["g0"]
    expected, risky, details = sg.generator_plans(
        model, standardization, block, fleets, setting,
        lambda storm_id, counties: sg.storm_normals(inputs.storm_rng(sm.GENERATOR, storm_id), inputs.s_gen, counties))
    return {"plans": {"gen_mle_el": expected, "gen_mle_cvar_90": risky}, "training": training, "fits": fits,
            "cvar_ties": float(np.mean([d.get("tied", False) for d in details])) if details else 0.0}


ARM_FUNCTIONS = {"g0": g0_arm}


def scenario_count(head, value):
    """The scenario count of a cached proxy (its scenarios) or true-law draw set (its rows), else None."""
    try:
        if head == "proxy":
            return int(len(value.probabilities))
        if head == "true":
            return int(np.shape(value)[0])
    except (AttributeError, TypeError, IndexError):
        pass
    return None


@contextlib.contextmanager
def instrumented(events):
    """Record the generator arms' timing without changing what they compute, by wrapping three functions of
    simulation_generator for the duration of the block: ``generator_plans`` with ``storm_plans`` (a "plan" event per
    query storm: the wall seconds of its expected-loss and CVaR90 plans, the CVaR LP's own seconds, and the scenario
    and county counts; the pool plans solved while fine-tuning are not events) and ``BlockState.cached`` (a "shared"
    event per piece a block builds: its exclusive seconds, nested builds subtracted, its inclusive seconds and its
    nesting depth). Without torch it records nothing."""
    try:
        from . import simulation_generator as sg
    except ImportError:
        yield
        return
    saved_plans, saved_storm, saved_cached = sg.generator_plans, sg.storm_plans, sg.BlockState.cached
    planning, stack = [], []

    def storm_plans(demand, budget, setting, cvar_plan=True):
        began = time.perf_counter()
        result = saved_storm(demand, budget, setting, cvar_plan)
        if planning:
            info = result[2] or {}
            planning[-1].append({"scenarios": int(np.shape(demand)[0]), "counties": int(np.shape(demand)[1]),
                                 "seconds": time.perf_counter() - began,
                                 "lp_seconds": float(info.get("seconds", 0.0))})
        return result

    def generator_plans(*args, **kwargs):
        planning.append([])
        try:
            expected, risky, details = saved_plans(*args, **kwargs)
        finally:
            storms = planning.pop()
        events.extend({"kind": "plan", "storm": detail.get("storm_id"), **timing}
                      for detail, timing in zip(details, storms))
        return expected, risky, details

    def cached(state, key, build):
        if key in state.memo:
            return state.memo[key]
        frame = [0.0]
        stack.append(frame)
        began = time.perf_counter()
        try:
            value = saved_cached(state, key, build)
        finally:
            elapsed = time.perf_counter() - began
            stack.pop()
            if stack:
                stack[-1][0] += elapsed
        head = key if isinstance(key, str) else key[0]
        events.append({"kind": "shared", "key": key, "seconds": elapsed - frame[0], "inclusive": elapsed,
                       "depth": len(stack), "scenarios": scenario_count(head, value)})
        return value

    sg.generator_plans, sg.storm_plans, sg.BlockState.cached = generator_plans, storm_plans, cached
    try:
        yield
    finally:
        sg.generator_plans, sg.storm_plans, sg.BlockState.cached = saved_plans, saved_storm, saved_cached


SHARED_FITS = {"start": "g0_80", "mleq": "g0q", "quantile_fleet": "quantile_fleet"}


def timing_records(arm, season, setting, result, events, seconds, samples=None):
    """One arm call's timing records for runtime.json, appended there unsummed, each with the arm, season and setting:

    - "plan", per query storm (``storm``): the wall seconds of its generator plans, with the scenario count (S_gen),
      the county count and the CVaR LP's own seconds;
    - per piece the season block built during the call, its exclusive seconds: the maximum-likelihood fits of G0-80
      and G0q and quantile_fleet's quantile regressions ("fit"), the out-of-season Ridge forecasts ("forecasts"),
      each storm's scenario proxy ("proxy", with its scenario count) and true-law draws ("true_draws", with theirs),
      and each setting's decision problems ("problems": fit "scenario", "true" or "task");
    - "finetune", per fine-tuning: its seconds without the decision problems built inside it, with its training
      samples per storm as the scenario count, its pool LPs' seconds and count and its updates;
    - "fit" for G0's own maximum-likelihood fit, and "call", the call's wall time and outcome.
    """
    base = {"arm": arm, "season": season, "setting": setting}
    records, inside = [], 0.0
    for event in events:
        if event["kind"] == "plan":
            records.append({**base, "storm": event["storm"], "kind": "plan", "scenarios": event["scenarios"],
                            "counties": event["counties"], "seconds": event["seconds"],
                            "lp_seconds": event["lp_seconds"]})
            continue
        key = event["key"]
        head = key if isinstance(key, str) else key[0]
        record = {**base, "seconds": event["seconds"]}
        if head in SHARED_FITS:
            record.update(kind="fit", fit=SHARED_FITS[head])
        elif head == "forecasts":
            record.update(kind="forecasts", fit="out_of_season_ridge")
        elif head in ("proxy", "true"):
            record.update(kind="proxy" if head == "proxy" else "true_draws", storm=key[1],
                          scenarios=event["scenarios"])
        elif head == "problems":
            record.update(kind="problems", fit=key[1], setting=key[2])
            if event["depth"] == 0:  # built inside the fine-tuning's own timer
                inside += event["inclusive"]
        else:
            parts = key if isinstance(key, tuple) else (key,)
            record.update(kind="shared", fit=":".join(str(part) for part in parts))
        records.append(record)
    for fit in result.get("fits", ()):
        if fit.get("seconds") is None:
            continue
        if "updates" in fit:
            records.append({**base, "fit": fit.get("fit", arm), "kind": "finetune", "scenarios": samples,
                            "seconds": max(float(fit["seconds"]) - inside, 0.0), "lp_seconds": fit.get("lp_seconds"),
                            "lp_solves": fit.get("lp_solves"), "updates": fit.get("updates")})
        else:
            records.append({**base, "fit": fit.get("fit", arm), "kind": "fit", "seconds": float(fit["seconds"])})
    outcome = "error" if "error" in result else "skipped" if "skipped" in result else "plans"
    records.append({**base, "kind": "call", "outcome": outcome, "seconds": seconds})
    return records


def valid_plan(plan, rows):
    """A plan the scoring can use: finite crews for each of the block's ``rows`` rows."""
    try:
        values = np.asarray(plan, dtype=float)
    except (TypeError, ValueError):
        return False
    return values.shape == (rows,) and bool(np.isfinite(values).all())


def settle_arms(plan, groups, results):
    """Which planned arms are scored, and at which settings.

    ``plan`` maps each extra arm planned in the cell to the settings it runs at, ``groups`` are the captured season
    blocks and ``results[(arm, season, setting)]`` the hook's results. A "skipped" result is not a failure: an arm
    skipped in every season block of a setting is not scored there. An arm that errs at a setting where it is
    planned, lacks one of its plans in any season block of such a setting (or returns one that is not a finite plan
    of the block's rows), or is skipped in only some of that setting's blocks, is recorded in "failed" with the
    season, the setting and the error or missing plan, and is dropped from the replication. The scored arms' plans
    are added to the captures. Returns the arms record of replication.json (no wall-clock values), the extra plan
    names scored per setting, the training-log rows of the scored arms, every call's timing records, the seconds per
    arm and the failures' tracebacks (the last three for runtime.json).
    """
    seasons = [(int(block.rows[0]["season"]), block, items) for block, items in groups]
    setting_names = [item.setting.name for item in seasons[0][2]] if seasons else []
    failed, skipped, scored = {}, {}, {}
    for arm, settings in plan.items():
        names = plan_names(arm)
        for name in settings:
            found = [(season, block, results.get((arm, season, name))) for season, block, _ in seasons]
            if found and all(result is not None and "skipped" in result and "error" not in result
                             for _, _, result in found):
                skipped.setdefault(arm, []).extend({"season": season, "setting": name, "reason": result["skipped"]}
                                                   for season, _, result in found)
                continue
            problems = []
            for season, block, result in found:
                where = {"season": season, "setting": name}
                if result is None or "error" in result:
                    problems.append({**where, "error": "not run" if result is None else result["error"]})
                    continue
                plans = result.get("plans") or {}
                for plan_name in names:
                    if plan_name not in plans:
                        problems.append({**where, "missing_plan": plan_name,
                                         **({"skipped": result["skipped"]} if "skipped" in result else {})})
                    elif not valid_plan(plans[plan_name], len(block.rows)):
                        problems.append({**where, "invalid_plan": plan_name})
            if problems:
                failed.setdefault(arm, []).extend(problems)
            else:
                scored.setdefault(arm, []).append(name)
    scored = {arm: settings for arm, settings in scored.items() if arm not in failed}
    extra_names = {name: () for name in setting_names}
    for season, _, items in seasons:
        for item in items:
            names = []
            for arm in plan:
                if item.setting.name in scored.get(arm, ()):
                    result = results[(arm, season, item.setting.name)]
                    for plan_name in plan_names(arm):
                        item.plans[plan_name] = np.asarray(result["plans"][plan_name], dtype=float)
                    names.extend(plan_names(arm))
            extra_names[item.setting.name] = tuple(names)
    training, timing, seconds, fits, ties, tracebacks = [], [], {}, [], [], []
    for (arm, season, name), result in results.items():
        timing.extend(result.get("timing", ()))
        seconds[arm] = seconds.get(arm, 0.0) + float(result.get("seconds", 0.0))
        if "traceback" in result:
            tracebacks.append({"arm": arm, "season": season, "setting": name, "traceback": result["traceback"]})
        if name not in scored.get(arm, ()):
            continue
        training.extend({"arm": arm, "setting": name, **row} for row in result.get("training", ()))
        fits.extend({"arm": arm, "setting": name, **{key: value for key, value in fit.items() if "seconds" not in key}}
                    for fit in result.get("fits", ()))
        if "cvar_ties" in result:
            ties.append({"arm": arm, "season": season, "setting": name, "share": result["cvar_ties"]})
    record = {"planned": {name: [arm for arm in plan if name in plan[arm]] for name in setting_names},
              "scored": {name: [arm for arm in plan if name in scored.get(arm, ())] for name in setting_names},
              "run": [arm for arm in plan if arm in scored], "failed": failed, "skipped": skipped, "fits": fits,
              "cvar_ties": ties}
    return record, extra_names, training, timing, seconds, tracebacks


class Stopwatch:
    """Wall-clock seconds by stage, for runtime.json only."""

    def __init__(self):
        self.seconds, self.started = {}, time.perf_counter()

    @contextlib.contextmanager
    def stage(self, name):
        began = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - began


@dataclass
class Storm:
    """A scored test storm: its season block's captures, slice and position, layout entry and analysis sets."""

    captures: list
    index: int
    rows: slice
    entry: sm.LayoutStorm
    position: int
    sets: dict


STORM_FIELDS = (
    "setting", "storm_id", "roster", "copy", "season", "counties", "fleet", *ANALYSIS_SETS, "effective_scenarios",
    "largest_scenario_probability", "s_ref", "cv_tied", "cv_replaced_by_el", "lp_status", "realized_demand",
    "expected_demand", "p_demand_above_fleet", "expected_demand_over_fleet", "policy", "mean", "cvar_80", "cvar_90",
    "cvar_95", "shortage", "share_short", "any_short", "idle", "held_back", "regret_cvar_90", "relative_regret_10",
    "relative_regret_100", "realized_loss",
)
METRICS = ("mean", "cvar_80", "cvar_90", "cvar_95", "shortage", "share_short", "any_short", "idle", "held_back",
           "regret_cvar_90", "relative_regret_10", "relative_regret_100", "realized_loss")
TRAINING_FIELDS = ("arm", "setting", "season", "fit", "step", "training_loss", "holdout_loss", "nll", "gradient_norm",
                   "pool_size")


def replication_folder(output_dir, cell, replication):
    return Path(output_dir) / "runs" / cell.layout / cell.name / str(replication)


def group_captures(captures):
    """Captures grouped by season block, in run order (one block per test season, scored under every setting)."""
    groups = []
    for item in captures:
        if groups and groups[-1][0] is item.block:
            groups[-1][1].append(item)
        else:
            groups.append((item.block, [item]))
    return groups


def storm_draws(mechanism, drivers, storm, root, replication, stream, size, order, customers):
    """Whole customers out on each true draw of one storm (as its label is drawn), from its per-storm stream keyed
    by its real roster and copy, with the counties re-ordered from the drivers' row order to the block's."""
    rng = sm.storm_rng(root, replication, stream, storm.entry.roster, storm.entry.copy)
    fractions = sm.sample_storm(mechanism, drivers, storm.position, size, rng)
    return sm.labels_from_fractions(fractions[:, order], customers)


def scenario_diagnostics(raw):
    """The pipeline's effective scenario counts per (setting, storm), from its raw storm file."""
    with (raw / "rolling_storms.csv").open(newline="") as stream:
        return {(row["setting"], row["storm_id"]): (float(row["effective_scenarios"]),
                                                    float(row["largest_scenario_probability"]))
                for row in csv.DictReader(stream)}


@dataclass
class Prepared:
    """A replication up to its extra arms (``prepare_replication``)."""

    simulated: Simulated
    table: Path
    features: Path
    raw: Path
    seeds: dict
    summary: dict
    groups: list
    settings: list


def prepare_replication(cell, replication, root, folder, source, seasons=None, watch=None):
    """A replication's layout and labels, its simulated table, features file and truth sidecar, and the patched
    pipeline with the capture, all in ``folder`` (stale inputs and raw outputs are removed first). run_replication
    and the Gen-DFL pilot both start here, so the pilot's replications are built exactly as the harness builds them.
    ``seasons`` overrides the test seasons (rolling: 2018-2025; fixed: 2023), for tests only."""
    watch = watch or Stopwatch()
    folder = Path(folder)
    for stale in (folder / "inputs", folder / "rolling"):
        if stale.exists():
            shutil.rmtree(stale)
    folder.mkdir(parents=True, exist_ok=True)
    seeds = seeds_record(cell, root, replication)
    with watch.stage("layout_and_labels"):
        simulated = simulate(cell, source, root, replication)
        table, features = write_inputs(folder, source, simulated, cell, seeds)
    seasons = tuple(seasons or (ROLLING_SEASONS if cell.layout == "rolling" else FIXED_SEASONS))
    raw = folder / "rolling"
    raw.mkdir()
    with (watch.stage("pipeline"), (raw / "run.log").open("w") as log, contextlib.redirect_stdout(log),
          apply_patches(), capture() as found):
        summary = rolling_evaluation.run(table, raw, seasons=seasons, setting_names=list(cell.fleets),
                                         features_path=features)
    groups = group_captures(found)
    expected = [setting.name for setting in rolling_evaluation.all_settings() if setting.name in cell.fleets]
    if ([int(block.rows[0]["season"]) for block, _ in groups] != summary["test_seasons"]
            or any([item.setting.name for item in items] != expected for _, items in groups)):
        raise AssertionError("The capture must hold every policy for every test season and setting")
    return Prepared(simulated, table, features, raw, seeds, summary, groups, [item.setting for item in groups[0][1]])


def storm_generators(simulated, root, replication):
    """``storm_rng(stream, storm_id)``: a storm's generator for a per-storm stream, keyed by its real roster and copy
    (stream 6 gives the planning draws every generator arm shares)."""
    position_of = {entry.storm_id: position for position, entry in enumerate(simulated.layout)}

    def storm_rng(stream, storm_id):
        entry = simulated.layout[position_of[storm_id]]
        return sm.storm_rng(root, replication, stream, entry.roster, entry.copy)

    return storm_rng


def arm_context(cell, simulated, table, features, root, replication, arm_fleets, s_gen=S_GEN, **overrides):
    """The fixed-layout arms' simulation_generator.ArmContext for one replication, built once per replication.

    rows: the simulated table as the pipeline read it (``regression.read_table(table, features)``); stream 5's
    generator (keyed by the replication only), whose first draw is the torch seed every fit derives its generators
    from and which then draws the 80/20 split; the per-storm generators (``storm_generators``); in cells B0, TC and F+
    the true-law sampler of the perfect-proxy pair (None elsewhere), which draws whole customers out of a fitting
    storm from stream 2 keyed by its real roster and copy, with the columns in the storm's table-row order; the
    fleets each arm runs at; and S_gen. ``overrides`` shorten the arms for tests."""
    from . import simulation_generator as sg

    rows = regression.read_table(table, features)
    training = sm.stream_rng(root, replication, sm.TRAINING)
    torch_seed = int(training.integers(2**63 - 1))
    true_sampler = None
    if cell.name in PERFECT_PROXY_CELLS:
        position_of = {entry.storm_id: position for position, entry in enumerate(simulated.layout)}
        fips = [row["fips_code"] for row in simulated.rows]
        table_rows = {}
        for row in rows:  # each storm's counties in the table's row order (every simulated row is eligible)
            table_rows.setdefault(row["storm_id"], []).append(row["fips_code"])

        def true_sampler(storm_id, size):
            position = position_of[storm_id]
            entry = simulated.layout[position]
            local = simulated.drivers.rows_of(position)
            column = {fips[row]: k for k, row in enumerate(local)}
            order = np.array([column[code] for code in table_rows[storm_id]])
            rng = sm.storm_rng(root, replication, sm.REFERENCE, entry.roster, entry.copy)
            fractions = sm.sample_storm(cell.mechanism_of(entry.season), simulated.drivers, position, size, rng)
            return sm.labels_from_fractions(fractions[:, order], simulated.drivers.customers[local][order])

    return sg.ArmContext(rows=rows, split_rng=training, torch_seed=torch_seed,
                         storm_rng=storm_generators(simulated, root, replication), true_sampler=true_sampler,
                         arm_fleets={arm: tuple(fleets) for arm, fleets in arm_fleets.items()}, s_gen=s_gen,
                         **overrides)


def cell_plan(cell, arms=None):
    """{arm: settings}: the extra arms planned in a cell and the settings each runs at, in the cell's fleet order
    (default: G0 at every fleet). Arms with no setting in the cell are left out."""
    plan = {}
    for arm, fleets in (arms if arms is not None else {"g0": cell.fleets}).items():
        unknown = [name for name in fleets if name not in cell.fleets]
        if unknown:
            raise ValueError(f"{arm} is planned at {unknown}, which cell {cell.name} does not score")
        if arm not in ARM_FUNCTIONS and cell.layout != "fixed":
            raise ValueError(f"{arm} runs in the fixed layout only")
        chosen = tuple(name for name in cell.fleets if name in fleets)
        if chosen:
            plan[arm] = chosen
    return plan


def run_replication(cell, replication, root, output_dir, config_hash="", source=None, seasons=None, draws=DRAWS,
                    arms=None, betas=None, s_gen=S_GEN, arm_settings=None):
    """Simulate, run the patched pipeline, compute the extra arms, references and scores, and write the outputs.

    ``arms`` maps each extra arm planned in this cell to the settings it runs at (the harness block's arm_fleets for
    the cell; by default G0 at every fleet), ``betas`` holds the fine-tuned arms' frozen betas and ``s_gen`` the
    generator draws per query roster. ``seasons`` overrides the test seasons (rolling: 2018-2025; fixed: 2023), and
    ``draws`` the draw counts and ``arm_settings`` (ArmContext fields) shorten a run; all three are for tests only.
    Returns the replication record (replication.json).
    """
    if regression.EXCLUDE_CENSORED:
        raise SystemExit("Simulation replications run with STORM_JOIN_EXCLUDE_CENSORED unset")
    watch = Stopwatch()
    source = source or load_source()
    folder = replication_folder(output_dir, cell, replication)
    plan = cell_plan(cell, arms)
    prepared = prepare_replication(cell, replication, root, folder, source, seasons, watch)
    simulated, summary, groups, settings = prepared.simulated, prepared.summary, prepared.groups, prepared.settings
    raw, seeds = prepared.raw, prepared.seeds
    diagnostics = scenario_diagnostics(raw)
    position_of = {entry.storm_id: position for position, entry in enumerate(simulated.layout)}

    context = None
    if any(arm not in ARM_FUNCTIONS for arm in plan):
        context = arm_context(cell, simulated, prepared.table, prepared.features, root, replication,
                              {arm: fleets for arm, fleets in plan.items() if arm not in ARM_FUNCTIONS}, s_gen,
                              **(arm_settings or {}))
    inputs = ArmInputs(storm_generators(simulated, root, replication), s_gen, context, betas)
    results = {}
    with watch.stage("extra_arms"):
        _FITTED.clear()
        for block, items in groups:
            season = int(block.rows[0]["season"])
            selections = summary["selections"][str(season)]
            for item in items:
                chosen = [arm for arm in plan if item.setting.name in plan[arm]]
                if chosen:
                    for arm, result in extra_arms(block, item.setting, item.budgets, selections, chosen,
                                                  inputs).items():
                        results[(arm, season, item.setting.name)] = result
    _FITTED.clear()
    arms_record, extra_names, training, arm_timing, arm_seconds, arm_failures = settle_arms(plan, groups, results)
    results.clear()
    planned_of = {setting.name: (*rolling_evaluation.POLICIES, *extra_names[setting.name]) for setting in settings}
    names_of = {name: (*policies, *REFERENCES, ORACLE) for name, policies in planned_of.items()}

    kept = n_minus_kept(source.rows, root, replication) if N_MINUS_KEPT in analysis_sets(cell) else set()
    storms = []
    for block, items in groups:
        for index, rows in enumerate(storm_slices(block.sizes)):
            position = position_of[block.rows[rows.start]["storm_id"]]
            entry = simulated.layout[position]
            if cell.twins and entry.copy:
                continue  # N+ is scored on its originals only
            storms.append(Storm(items, index, rows, entry, position, membership(cell, entry, kept)))
    set_names = analysis_sets(cell)
    sizes = {name: sum(storm.sets[name] for storm in storms) for name in set_names}
    tails = {(setting.name, set_name, name): PooledTail(sizes[set_name], draws.scoring)
             for setting in settings for set_name in set_names if sizes[set_name] for name in names_of[setting.name]}
    realized_by = {(setting.name, set_name, name): []
                   for setting in settings for set_name in set_names for name in names_of[setting.name]}
    owner = dict.fromkeys(set_names, 0)
    inference_cell = cell.layout == "rolling" and cell.name == "B0"
    gathered = {"results": [], "population": {name: [] for name in (*rolling_evaluation.POLICIES, ORACLE)},
                "losses": [], "oracle": []}
    storm_rows, flags, planning_seconds, realized_gap = [], {}, [], 0.0
    fips = [row["fips_code"] for row in simulated.rows]

    for number, storm in enumerate(storms):
        block = storm.captures[0].block
        local = simulated.drivers.rows_of(storm.position)
        column = {fips[row]: k for k, row in enumerate(local)}
        order = np.array([column[row["fips_code"]] for row in block.rows[storm.rows]])
        customers = simulated.drivers.customers[local][order]
        if not (np.array_equal(customers, block.customers[storm.rows])
                and np.array_equal(simulated.labels[local][order], block.observed[storm.rows])):
            raise AssertionError(f"The draws of {storm.entry.storm_id} do not align with its block rows")
        mechanism = cell.mechanism_of(storm.entry.season)
        with watch.stage("sampling"):
            planning, validation, scoring = (
                storm_draws(mechanism, simulated.drivers, storm, root, replication, stream, size, order, customers)
                for stream, size in ((sm.REFERENCE, draws.planning), (sm.VALIDATION, draws.validation),
                                     (sm.SCORING, draws.scoring)))
        for item in storm.captures:
            setting, budget = item.setting, float(item.budgets[storm.index])
            crews = setting.customers_per_crew
            with watch.stage("references"):
                began = time.perf_counter()
                references = sr.reference_plans(planning / crews, validation / crews, budget, setting,
                                                draws.s_ref(len(order)))
                planning_seconds.append({"setting": setting.name, "storm_id": storm.entry.storm_id,
                                         "counties": len(order), "s_ref": references["s_ref"],
                                         "s_ref_el": draws.planning, "cvar_lp": references["lp_seconds"],
                                         "references": time.perf_counter() - began})
            plans = {name: item.plans[name][storm.rows] for name in planned_of[setting.name]}
            plans.update({name: references[name] for name in REFERENCES})
            realized = block.observed[storm.rows] / crews
            with watch.stage("scoring"):
                scores = sr.score(plans, scoring / crews, budget, setting, realized, keep_losses=True)
            pipeline, storm_level = item.results[storm.index], scores["__storm__"]
            pairs = [(scores[name]["realized_loss"], pipeline[f"{name}_loss"]) for name in rolling_evaluation.POLICIES]
            for mine, theirs in [*pairs, (storm_level["realized_oracle_loss"], pipeline["oracle_loss"])]:
                realized_gap = max(realized_gap, abs(mine - theirs) / max(1.0, abs(theirs)))
            if realized_gap > REALIZED_TOLERANCE:  # the realized loss on the table's own label is the pipeline's
                raise AssertionError(f"Realized losses of {storm.entry.storm_id} differ from the pipeline's")
            scores[ORACLE] = {"mean": storm_level["oracle_mean"], "cvar_80": storm_level["oracle_cvar_80"],
                              "cvar_90": storm_level["oracle_cvar_90"], "cvar_95": storm_level["oracle_cvar_95"],
                              "realized_loss": storm_level["realized_oracle_loss"]}
            flag = {"s_ref": references["s_ref"], "cv_tied": references["cv_tied"],
                    "cv_replaced_by_el": references["cv_replaced_by_el"], "lp_status": references["lp_status"]}
            flags.setdefault(setting.name, {})[storm.entry.storm_id] = flag
            effective, largest = diagnostics[(setting.name, storm.entry.storm_id)]
            common = {"setting": setting.name, "storm_id": storm.entry.storm_id, "roster": storm.entry.roster,
                      "copy": storm.entry.copy, "season": storm.entry.season, "counties": len(order), "fleet": budget,
                      **{name: (int(storm.sets[name]) if name in storm.sets else None) for name in ANALYSIS_SETS},
                      "effective_scenarios": effective, "largest_scenario_probability": largest, **flag,
                      **{key: storm_level[key] for key in ("realized_demand", "expected_demand",
                                                           "p_demand_above_fleet", "expected_demand_over_fleet")}}
            setting_rank = [s.name for s in settings].index(setting.name)
            for rank, name in enumerate(names_of[setting.name]):
                storm_rows.append(((setting_rank, number, rank),
                                   {**common, "policy": name, **{key: scores[name].get(key) for key in METRICS}}))
            with watch.stage("storm_tails"):
                for set_name in set_names:
                    if storm.sets[set_name]:
                        for name in names_of[setting.name]:
                            tails[(setting.name, set_name, name)].add(owner[set_name], scores["__losses__"][name])
                            realized_by[(setting.name, set_name, name)].append(scores[name]["realized_loss"])
            if inference_cell and setting.name == rolling_evaluation.PRIMARY.name and storm.sets[MAIN]:
                gathered["results"].append(pipeline)
                for name in gathered["population"]:
                    gathered["population"][name].append(scores[name]["mean"])
                gathered["losses"].append(np.stack([scores["__losses__"][name][:draws.pseudo]
                                                    for name in rolling_evaluation.POLICIES], axis=1))
                gathered["oracle"].append(scores["__losses__"][ORACLE][:draws.pseudo])
        for set_name in set_names:
            owner[set_name] += int(storm.sets[set_name])

    with watch.stage("storm_tails"):
        storm_tails, realized_tails = {}, {}
        for (setting_name, set_name, name), accumulator in tails.items():
            values = accumulator.tails()
            storm_tails.setdefault(setting_name, {}).setdefault(set_name, {})[name] = {
                **{f"cvar_{round(100 * level)}": values[level][0] for level in STORM_TAIL_LEVELS},
                **{f"cvar_{round(100 * level)}_effective_storms": values[level][1] for level in STORM_TAIL_LEVELS}}
        for (setting_name, set_name, name), values in realized_by.items():
            if values:
                weights = np.full(len(values), 1 / len(values))
                realized_tails.setdefault(setting_name, {}).setdefault(set_name, {})[name] = {
                    f"cvar_{round(100 * level)}": cvar(np.array(values), weights, level)
                    for level in REALIZED_TAIL_LEVELS}
    tails.clear()
    inference_rows = []
    if inference_cell:
        with watch.stage("inference"):
            inference_rows = inference(gathered["results"], gathered["population"], np.stack(gathered["losses"]),
                                       np.stack(gathered["oracle"]), draws.inference)

    record = {
        "layout": cell.layout, "cell": cell.name, "replication": replication, "config_hash": config_hash,
        "pilot": root == sm.PILOT_SEED, "seeds": seeds, "cell_parameters": cell.to_dict(), "fleets": list(cell.fleets),
        "test_seasons": summary["test_seasons"], "skipped_seasons": summary["skipped_seasons"],
        "draws": {"planning": draws.planning, "validation": draws.validation, "scoring": draws.scoring,
                  "s_ref": {"small": draws.s_ref_small, "large": draws.s_ref_large, "limit": draws.s_ref_limit},
                  "pseudo_realizations": draws.pseudo if inference_cell else None,
                  "inference_resamples": draws.inference if inference_cell else None},
        "layout_map": [{"storm_id": e.storm_id, "roster": e.roster, "copy": e.copy, "season": e.season}
                       for e in simulated.layout],
        "analysis_set_names": list(set_names),
        "policies": {name: list(policies) for name, policies in names_of.items()},  # per setting
        "analysis_sets": {name: [storm.entry.storm_id for storm in storms if storm.sets[name]] for name in set_names},
        "scored_storms": [storm.entry.storm_id for storm in storms],
        "selections": summary["selections"],
        "risk_plans_tied_with_expected_loss": summary["risk_plans_tied_with_expected_loss"],
        "reference_flags": flags, "storm_tails": storm_tails, "realized_storm_tails": realized_tails,
        "inference": inference_rows, "arms": arms_record,
        "checks": {"realized_loss_max_relative_difference_from_pipeline": realized_gap},
    }
    with watch.stage("write"):
        write_gzip_csv(folder / "storms.csv.gz", STORM_FIELDS,
                       [row for _, row in sorted(storm_rows, key=lambda item: item[0])])
        write_gzip_csv(folder / "training.csv.gz", TRAINING_FIELDS, training)
        if replication != 0:  # the simulated table and the raw rolling outputs are kept for replication 0 only
            shutil.rmtree(folder / "inputs")
            shutil.rmtree(raw)
    runtime = {
        "layout": cell.layout, "cell": cell.name, "replication": replication, "config_hash": config_hash,
        "seconds": {**watch.seconds, "total": time.perf_counter() - watch.started},
        "pipeline_summary_seconds": summary["seconds"],
        "lp_seconds": {"total": float(sum(item["cvar_lp"] for item in planning_seconds)),
                       "count": len(planning_seconds),
                       "max": float(max((item["cvar_lp"] for item in planning_seconds), default=0.0))},
        "planning": planning_seconds, "arms_seconds": arm_seconds, "arm_timing": arm_timing,
        "arm_failures": arm_failures, "environment": recorded_environment(PACKAGES),
    }
    write_atomic(folder / "runtime.json", json_text(runtime))
    write_atomic(folder / "replication.json", json_text(record))  # last: its presence marks a finished replication
    (folder / "failure.json").unlink(missing_ok=True)
    return record


# ---------------------------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------------------------

def plain(value):
    """JSON-ready values: Python numbers, lists and dicts, with NaN and infinities as None."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def json_text(value):
    return json.dumps(plain(value), indent=2) + "\n"


def cell_text(value):
    """One CSV cell: empty for None and NaN, 'inf' for infinities, repr for other floats."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return "" if math.isnan(value) else repr(value)
    if isinstance(value, np.integer):
        return str(int(value))
    return str(value)


def gzip_bytes(data):
    """Gzip with neither the time nor a file name in the header."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as stream:
        stream.write(data)
    return buffer.getvalue()


def write_atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(temporary, path)


def csv_text(fields, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(fields)
    writer.writerows([cell_text(row.get(name)) for name in fields] for row in rows)
    return buffer.getvalue()


def write_gzip_csv(path, fields, rows):
    write_atomic(path, gzip_bytes(csv_text(fields, rows).encode()))


def read_gzip_csv(path):
    with gzip.open(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def write_gzip_jsonl(path, records):
    write_atomic(path, gzip_bytes("".join(json.dumps(plain(record), sort_keys=True, separators=(",", ":")) + "\n"
                                          for record in records).encode()))


def read_gzip_jsonl(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def recorded_environment(packages):
    """Record the interpreter, platform, and package versions behind a run; missing packages are None."""
    versions = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), **versions}


# ---------------------------------------------------------------------------------------------------------------
# Configuration blocks, hashes and the code check
# ---------------------------------------------------------------------------------------------------------------

def git(*arguments):
    return subprocess.run(["git", "--no-optional-locks", *arguments], cwd=REPOSITORY, capture_output=True, text=True,
                          check=True, timeout=60).stdout


def code_sha256():
    """SHA-256 over every storm_join/*.py file's name and contents, in name order."""
    digest = hashlib.sha256()
    for path in sorted(PACKAGE.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def changed_code(commit):
    """The storm_join/*.py files that differ from ``commit``: modified or deleted since it, or untracked."""
    tracked = git("diff", "--name-only", commit, "--", "storm_join/*.py").split()
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "storm_join/*.py").split()
    return sorted(set(tracked) | set(untracked))


def harness_name(layout, pilot):
    return f"pilot_{layout}" if pilot else layout


def cell_arm_fleets(arm, cell, g2s_25=False):
    """The fleets (pipeline setting names, in the cell's order) at which an extra arm runs in a cell. G0 runs at every
    fleet of every cell, in both layouts. In the fixed layout the other arms follow simulation_generator.ARM_FLEETS:
    G0-80, G2-r, G1 and quantile_fleet at every fixed fleet; G2-s at 50% and 100%, plus 25% when the pilot's probe
    passed (``g2s_25``); G0q and G2-p at 50% and 100%, in cells B0, TC and F+ only."""
    if arm == "g0":
        return tuple(cell.fleets)
    if cell.layout != "fixed" or arm not in FIXED_ARMS:
        raise ValueError(f"{arm!r} is not an extra arm of the {cell.layout} layout")
    if arm in PERFECT_PROXY and cell.name not in PERFECT_PROXY_CELLS:
        return ()
    from . import simulation_generator as sg

    fleets = set(sg.ARM_FLEETS[arm]) | ({rolling_evaluation.PRIMARY.name} if arm == "g2s" and g2s_25 else set())
    return tuple(name for name in cell.fleets if name in fleets)


def arm_fleets(chosen, arms, g2s_25=False):
    """The block's "arm_fleets": {arm: {cell: [fleets]}} over the chosen cells, without the cells where an arm does
    not run."""
    out = {}
    for arm in arms:
        out[arm] = {}
        for cell in chosen:
            fleets = cell_arm_fleets(arm, cell, g2s_25)
            if fleets:
                out[arm][cell.name] = list(fleets)
    return out


def harness_block(layout, chosen, replications, root, pilot, calibration_path, draws=DRAWS, arms=None, betas=None,
                  g2s_25=False, s_gen=S_GEN, pilot_record=None):
    """A harness's config.json block, without its code fields (commit, uncommitted files, code hash). It records the
    extra arms (in run order) and, for each, the cells and fleets it runs at ("arm_fleets"). A fixed-layout block adds
    the frozen betas ({"g1", "g2s", "g2r", "g2p"}, G2-p's being G2-s's), whether G2-s runs at the 25% fleet and the
    Gen-DFL pilot's decision record (``pilot_record_entry``)."""
    arms = list(arms or ARMS[layout])
    block = {
        "harness": harness_name(layout, pilot), "layout": layout, "pilot": pilot, "seed_root": root,
        "cells": {cell.name: {**cell.to_dict(), "replications": replications[cell.name]} for cell in chosen},
        "test_seasons": list(ROLLING_SEASONS if layout == "rolling" else FIXED_SEASONS),
        "draws": {"s_ref_el": draws.planning, "validation": draws.validation, "scoring": draws.scoring,
                  "s_ref": {"small": draws.s_ref_small, "large": draws.s_ref_large, "limit": draws.s_ref_limit},
                  "pseudo_realizations": draws.pseudo, "inference_resamples": draws.inference},
        "s_gen": s_gen, "alpha": sr.ALPHA, "tail_levels": list(sr.TAIL_LEVELS),
        "storm_tail_levels": list(STORM_TAIL_LEVELS), "realized_tail_levels": list(REALIZED_TAIL_LEVELS),
        "patches": {"grids": REDUCED_GRIDS, "scenario_bandwidths": list(REDUCED_BANDWIDTHS),
                    "robust_gammas": list(REDUCED_GAMMAS), "bootstrap_draws": REDUCED_BOOTSTRAP,
                    "dispatch": "simulation_dispatch.fast_expected_loss_dispatch",
                    "stubbed": ["frontier", "integer_versions"]},
        "arms": arms, "arm_fleets": arm_fleets(chosen, arms, g2s_25), "chunk_minutes": CHUNK_MINUTES,
        "plan_sha256": regression.sha256(PLAN), "calibration_sha256": regression.sha256(calibration_path),
    }
    if layout == "fixed":
        block.update({"betas": dict(betas) if betas else dict.fromkeys(FINETUNED), "g2s_25pct": bool(g2s_25),
                      "pilot_record": pilot_record})
    return block


def parse_arms(layout, text):
    """A harness's extra arms in run order: every arm of the layout by default, else the comma-separated list, which
    must include G0."""
    if not text:
        return list(ARMS[layout])
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in ARMS[layout]]
    if unknown:
        raise SystemExit(f"Unknown {layout}-layout arms {unknown}; choose from {list(ARMS[layout])}")
    if len(set(names)) != len(names):
        raise SystemExit(f"--arms names an arm twice: {names}")
    if "g0" not in names:
        raise SystemExit("G0 runs in every harness: --arms must include g0")
    return [arm for arm in ARMS[layout] if arm in names]


def parse_betas(text, arms, pilot=False):
    """The block's frozen betas from --betas (for example g1=1,g2s=1,g2r=10): {"g1", "g2s", "g2r", "g2p"}, None for
    an arm not given, G2-p taking G2-s's. Every fine-tuned arm among ``arms`` needs its beta (G2-p needs G2-s's), and
    outside pilots each beta comes from the plan's grid {0.1, 1, 10}."""
    given = {}
    for part in (piece.strip() for piece in text.split(",")):
        if not part:
            continue
        name, separator, value = (piece.strip() for piece in part.partition("="))
        if not separator or name not in FINETUNED:
            raise SystemExit(f"--betas takes arm=beta pairs for {list(FINETUNED)}, got {part!r}")
        if name in given:
            raise SystemExit(f"--betas gives {name} twice")
        try:
            beta = float(value)
        except ValueError:
            raise SystemExit(f"--betas: {value!r} is not a number") from None
        if not math.isfinite(beta) or beta <= 0:
            raise SystemExit(f"--betas: {name}'s beta must be positive, got {value}")
        given[name] = beta
    if "g2p" in given and given["g2p"] != given.get("g2s"):
        raise SystemExit("G2-p takes G2-s's beta: leave g2p out of --betas or give it G2-s's value")
    missing = sorted({"g2s" if arm == "g2p" else arm for arm in arms if arm in FINETUNED} - set(given))
    if missing:
        raise SystemExit(f"--betas needs the frozen beta of {missing}")
    off_grid = {name: beta for name, beta in given.items() if beta not in BETA_GRID}
    if off_grid and not pilot:
        raise SystemExit(f"The plan's betas come from {list(BETA_GRID)}, got {off_grid}")
    return {"g1": given.get("g1"), "g2s": given.get("g2s"), "g2r": given.get("g2r"), "g2p": given.get("g2s")}


def parse_steps(text, layout):
    """The shrinkage steps a harness's pilot triggered (recorded in its block): steps 1, 3 and 5 and steps 2 and 4
    touch the rolling layout, steps 2, 4 and 6 the fixed layout (the plan's per-harness rule)."""
    try:
        steps = [int(step) for step in text.split(",") if step.strip()]
    except ValueError:
        raise SystemExit(f"--shrinkage-steps takes comma-separated step numbers, got {text!r}") from None
    outside = [step for step in steps if step not in LAYOUT_STEPS[layout]]
    if outside or len(set(steps)) != len(steps):
        raise SystemExit(f"The {layout} harness's pilot can trigger shrinkage steps {list(LAYOUT_STEPS[layout])} only, "
                         f"each once; got {steps}")
    return steps


def display_path(path):
    """A path relative to the checkout of the repository that holds it (absolute outside every checkout)."""
    path = Path(path).resolve()
    for root in sorted(checkout_roots()[2], key=lambda folder: len(folder.parts), reverse=True):
        if within(path, root):
            return str(path.relative_to(root))
    return str(path)


def pilot_record_entry(path, arms, betas, g2s_25, launch=None):
    """The block's "pilot_record": the Gen-DFL pilot's decision record (simulation_pilot gendfl), its path (relative to
    its checkout) and SHA-256, and from the record the frozen betas, the decision on G2-s at the 25% fleet, the
    probe's zero-gradient shares per loss and fleet and each arm's stop-rule outcome. Every difference between those
    decisions and this launch is listed and printed as a warning: it is a deviation to report. ``launch`` ({"cells":
    {cell: replications}, "s_ref": {"small", "large"}, "s_gen"}) is also compared with the state the pilot's projection
    ends in (after its shrinkage), when the record holds one."""
    path = Path(path).resolve()
    if not path.is_file():
        raise SystemExit(f"--pilot-record {path} is not a file")
    try:
        record = json.loads(path.read_text())
    except ValueError:
        record = None
    if not isinstance(record, dict) or record.get("kind") != "gendfl_pilot":
        raise SystemExit(f"{path} is not a Gen-DFL pilot record (python -m storm_join.simulation_pilot gendfl)")
    frozen = record.get("frozen_betas") or {}
    fitted = bool(record.get("probe", {}).get("g2s_25pct", {}).get("fitted"))
    proceeds = {arm: outcome.get("proceeds") for arm, outcome in (record.get("stop_rule") or {}).items()}
    final = (record.get("launch") or {}).get("final")
    differences = [f"{name}'s beta is {betas[name]}, the pilot froze {frozen.get(name)}" for name in FINETUNED
                   if betas and betas.get(name) is not None and frozen.get(name) != betas[name]]
    expected_25 = final["g2s_25"] if final else fitted
    if "g2s" in arms and g2s_25 != expected_25:
        differences.append(f"G2-s {'runs' if g2s_25 else 'does not run'} at the 25% fleet; the pilot "
                           f"{'fits' if expected_25 else 'does not fit'} it there")
    differences += [f"{arm} runs although it failed the pilot's stop rule" for arm in arms
                    if proceeds.get(arm) is False]
    if final:
        if list(arms) != [arm for arm in ARMS["fixed"] if arm in final["arms"]]:
            differences.append(f"the arms {list(arms)} differ from the pilot's projected arms {final['arms']}")
        for key, label in (("cells", "cells and replications"), ("s_ref", "S_ref"), ("s_gen", "S_gen")):
            if launch and key in launch and plain(launch[key]) != final.get(key):
                differences.append(f"the {label} {launch[key]} differ from the pilot's projected {final.get(key)}")
    if not record.get("complete", False):
        differences.append("the pilot record is incomplete (not every pilot replication finished)")
    for difference in differences:
        print(f"warning: {difference}", flush=True)
    return {"path": display_path(path), "sha256": regression.sha256(path), "replications": record.get("replications"),
            "frozen_betas": frozen, "g2s_25pct_fitted": fitted,
            "probe_zero_shares": record.get("probe", {}).get("zero_shares"), "stop_rule": proceeds,
            "differences": differences}


def code_fields(allow_uncommitted):
    """The commit a new block records, the files that differ from it, and the code hash; refuses a dirty checkout
    unless ``allow_uncommitted`` (smoke runs and development only)."""
    try:
        commit = git("rev-parse", "HEAD").strip()
        changed = changed_code(commit)
    except (OSError, subprocess.SubprocessError) as error:
        if not allow_uncommitted:
            raise SystemExit(f"git is needed to record the harness's commit ({error})")
        commit, changed = None, ["(git unavailable)"]
    if changed and not allow_uncommitted:
        raise SystemExit(f"storm_join/*.py differs from {commit}: {', '.join(changed)}. Commit first (a harness runs "
                         "from a worktree at its commit), or pass --allow-uncommitted for a smoke run")
    return {"commit": commit, "uncommitted": changed, "code_sha256": code_sha256()}


def check_code(block):
    """Refuse to start when any storm_join/*.py file differs from the block's commit (or, for a block written from
    an uncommitted checkout, from the code it recorded)."""
    if block["uncommitted"]:
        if code_sha256() != block["code_sha256"]:
            raise SystemExit("storm_join/*.py differs from the code this harness's block recorded")
        return
    try:
        changed = changed_code(block["commit"])
    except (OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Cannot compare storm_join/*.py with the harness's commit {block['commit']}: {error}")
    if changed:
        raise SystemExit(f"storm_join/*.py differs from the harness's commit {block['commit']}: {', '.join(changed)}; "
                         "run the chunk from a worktree checked out at that commit")


def configuration_hash(block, calibration_path):
    """SHA-256 of the block (canonical JSON), a newline, and calibration.json's bytes."""
    digest = hashlib.sha256(json.dumps(plain(block), sort_keys=True, separators=(",", ":")).encode())
    digest.update(b"\n")
    digest.update(Path(calibration_path).read_bytes())
    return digest.hexdigest()


def settle_block(output, block, allow_uncommitted):
    """The harness's stored block: written now when config.json lacks it, otherwise checked against this run's."""
    path = output / CONFIG
    config = json.loads(path.read_text()) if path.exists() else {}
    stored = config.get(block["harness"])
    if stored is None:
        stored = {**block, **code_fields(allow_uncommitted)}
        config[block["harness"]] = stored
        write_atomic(path, json.dumps(plain(config), indent=2, sort_keys=True) + "\n")
        print(f"wrote the {block['harness']} block to {path}", flush=True)
    else:
        differences = sorted(key for key in {*block, *stored} - {"commit", "uncommitted", "code_sha256"}
                             if plain(block.get(key)) != stored.get(key))
        if differences:
            raise SystemExit(f"This run's configuration differs from the {block['harness']} block in {path} "
                             f"({', '.join(differences)}); a harness keeps its block")
    check_code(stored)
    return stored


# ---------------------------------------------------------------------------------------------------------------
# Chunks
# ---------------------------------------------------------------------------------------------------------------

def committed_hashes(output):
    """(layout, cell, replication) -> configuration hashes of the replications in the committed log."""
    path = output / "replication_log.jsonl.gz"
    found = {}
    for record in (read_gzip_jsonl(path) if path.exists() else ()):
        found.setdefault((record["layout"], record["cell"], record["replication"]), set()).add(record["config_hash"])
    return found


def replication_status(output, cell, replication, config_hash, committed):
    """'done' when the replication's outputs or its committed rows carry this hash, 'mismatch' when they carry only
    another (reported, never overwritten), and 'pending' when there are none."""
    path = replication_folder(output, cell, replication) / "replication.json"
    hashes = set(committed.get((cell.layout, cell.name, replication), ()))
    if path.exists():
        hashes.add(json.loads(path.read_text())["config_hash"])
    if config_hash in hashes:
        return "done"
    return "mismatch" if hashes else "pending"


def initialize_worker():
    """Each worker process: one BLAS and OpenMP thread (torch reads OMP_NUM_THREADS) and no censored-label switch."""
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"
    os.environ.pop("STORM_JOIN_EXCLUDE_CENSORED", None)


def run_job(job):
    """One replication in a worker process; failures are written to failure.json and returned, never raised."""
    began = time.perf_counter()
    cell = cells(job["calibration"])[job["layout"]][job["cell"]]
    try:
        source = load_source()
        check_source(source, json.loads(Path(job["calibration"]).read_text()))
        draws = replace(DRAWS, s_ref_small=job.get("s_ref_small", DRAWS.s_ref_small),
                        s_ref_large=job.get("s_ref_large", DRAWS.s_ref_large))
        run_replication(cell, job["replication"], job["root"], job["output_dir"], job["config_hash"], source,
                        draws=draws, arms=job.get("arms"), betas=job.get("betas"), s_gen=job.get("s_gen", S_GEN))
        return {**job, "status": "done", "seconds": time.perf_counter() - began}
    except (Exception, SystemExit) as error:  # noqa: BLE001 - the parent records every failure and carries on
        folder = replication_folder(job["output_dir"], cell, job["replication"])
        folder.mkdir(parents=True, exist_ok=True)
        message = "".join(traceback.format_exception(error))
        write_atomic(folder / "failure.json", json_text({**job, "error": message}))
        return {**job, "status": "failed", "error": message, "seconds": time.perf_counter() - began}


def _dispatch_child(worker, job, results):
    results.put((job["cell"], job["replication"], worker(job)))


def dispatch(jobs, workers, slowest, started=None, limit_seconds=CHUNK_MINUTES * 60, worker=run_job):
    """Run jobs in spawned processes, one per replication and at most ``workers`` at a time, dispatching a new job
    only while the chunk's elapsed time (since ``started``) plus the slowest replication time (seen so far, or the
    given estimate) stays within the limit. A process that dies without reporting (a segfault or a kill) is recorded
    as a failure of its own job, with its exit code. Returns the finished jobs' results and the jobs never
    dispatched."""
    from multiprocessing.connection import wait

    started = time.time() if started is None else started
    finished, pending, running, received = [], list(jobs), {}, {}
    context = multiprocessing.get_context("spawn")
    results = context.Queue()

    def fill():
        while pending and len(running) < workers and time.time() - started + slowest <= limit_seconds:
            job = pending.pop(0)
            process = context.Process(target=_dispatch_child, args=(worker, job, results))
            process.start()
            running[process.sentinel] = (process, job, time.time())

    def drain(timeout=0.0):
        deadline = time.time() + timeout
        while True:
            try:
                cell, replication, result = results.get(timeout=max(deadline - time.time(), 0.0)) if timeout \
                    else results.get_nowait()
            except queue.Empty:
                return
            received[(cell, replication)] = result
            if timeout:
                return

    fill()
    while running:
        ready = wait(list(running), timeout=5.0)
        drain()
        for sentinel in ready:
            process, job, submitted = running.pop(sentinel)
            process.join()
            seconds = time.time() - submitted
            key = (job["cell"], job["replication"])
            waited = 0.0
            while key not in received and process.exitcode == 0 and waited < 10.0:  # the result may trail the exit
                drain(timeout=0.5)
                waited += 0.5
            result = received.pop(key, None)
            if result is None:
                message = f"the worker process exited with code {process.exitcode} before reporting"
                result = {**job, "status": "failed", "error": message, "seconds": seconds}
                try:
                    cell = cells(job["calibration"])[job["layout"]][job["cell"]]
                    folder = replication_folder(job["output_dir"], cell, job["replication"])
                    folder.mkdir(parents=True, exist_ok=True)
                    write_atomic(folder / "failure.json", json_text({**job, "error": message}))
                except Exception:  # noqa: BLE001 - a stand-in job in a test may carry no calibration
                    pass
            slowest = max(slowest, seconds)
            finished.append(result)
            print(f"{result['layout']} {result['cell']} {result['replication']}: {result['status']} in {seconds:.0f} s"
                  + (f"\n{result['error']}" if result["status"] != "done" else ""), flush=True)
        fill()
    results.close()
    return finished, pending


def checkout_roots():
    """(this checkout, the primary checkout, every checkout of the repository): this checkout differs from the
    primary one when the harness runs from a linked git worktree, as the plan's harnesses do."""
    def git(*args):
        result = subprocess.run(["git", "-C", str(REPOSITORY), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else ""

    top = Path(git("rev-parse", "--show-toplevel") or REPOSITORY).resolve()
    common = git("rev-parse", "--path-format=absolute", "--git-common-dir")
    primary = Path(common).resolve().parent if common else top
    listed = {Path(line.split(" ", 1)[1]).resolve() for line in git("worktree", "list", "--porcelain").splitlines()
              if line.startswith("worktree ")}
    return top, primary, {top, primary, *listed}


def default_output():
    """The primary checkout's storm_join/results/simulation: a harness running from its worktree writes, resumes and
    merges there (pull the primary checkout to the branch tip first)."""
    return checkout_roots()[1] / "storm_join" / "results" / "simulation"


def guard_output(output, pilot):
    """Results go only to the primary checkout's storm_join/results/simulation (or outside every checkout);
    pilot outputs, which are never results, only outside every checkout."""
    _, primary, roots = checkout_roots()
    allowed = (primary / "storm_join" / "results" / "simulation").resolve()
    inside = any(within(output, root) for root in roots)
    if pilot and inside:
        raise SystemExit("Pilot outputs are never results: pass an --output-dir outside every checkout")
    if inside and output != allowed:
        raise SystemExit(f"Simulation runs write to {allowed} or outside every checkout of the repository")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layout", choices=LAYOUTS, default="rolling")
    parser.add_argument("--cells", default="all", help="comma-separated cells of the layout, or all (default)")
    parser.add_argument("--replications", type=int, default=None,
                        help="replications 0..R-1 of every chosen cell (default: each cell's planned count)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: the primary checkout's storm_join/results/simulation (required for pilots)")
    parser.add_argument("--pilot", action="store_true", help="use the pilot seed root 20261120")
    parser.add_argument("--resume", action="store_true",
                        help="skip replications already finished under this configuration hash")
    parser.add_argument("--slowest", type=float, default=0.0,
                        help="the slowest replication's seconds (from the pilot), for the 110-minute dispatch rule")
    parser.add_argument("--allow-uncommitted", action="store_true",
                        help="let a new block record an uncommitted checkout (smoke runs and development only)")
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--s-ref-small", type=int, default=DRAWS.s_ref_small,
                        help="CV*'s planning draws for rosters of at most 40 counties (fixed by the pilot's SAA check)")
    parser.add_argument("--s-ref-large", type=int, default=DRAWS.s_ref_large,
                        help="CV*'s planning draws for rosters above 40 counties (fixed by the pilot's SAA check)")
    parser.add_argument("--nonbase-replications", type=int, default=None,
                        help="replications of every cell except B0 (shrinkage step 1 or 6); B0 keeps its count")
    parser.add_argument("--shrinkage-steps", default="",
                        help="comma-separated shrinkage steps the pilot triggered, recorded in the block (step 2 needs "
                             "--s-ref-small 1000 --s-ref-large 1000; step 4 sets S_gen to 250)")
    parser.add_argument("--arms", default="",
                        help="fixed layout: comma-separated extra arms (default: every fixed-layout arm, "
                             + ", ".join(ARMS["fixed"]) + "); g0 is required")
    parser.add_argument("--betas", default="",
                        help="fixed layout: the pilot's frozen betas, e.g. g1=1,g2s=1,g2r=10 (G2-p takes G2-s's)")
    parser.add_argument("--g2s-25", action="store_true",
                        help="fixed layout: G2-s also runs at the 25%% fleet (the pilot's probe passed)")
    parser.add_argument("--pilot-record", type=Path, default=None,
                        help="fixed layout: the Gen-DFL pilot's decision record (simulation_pilot gendfl); its path, "
                             "SHA-256 and decisions go into the block")
    parser.add_argument("--aggregate", action="store_true", help="only rebuild the aggregates from finished runs")
    parser.add_argument("--fidelity-check", action="store_true",
                        help="run the patched pipeline once on the real table (primary setting) and compare P")
    args = parser.parse_args(argv)
    started = time.time()
    if args.output_dir is None and (args.pilot or args.fidelity_check):
        raise SystemExit("Pilots and the fidelity check need an --output-dir outside every checkout")
    output = (args.output_dir or default_output()).resolve()
    if args.fidelity_check:
        fidelity_check(output)
        return
    guard_output(output, args.pilot)
    if not args.pilot and not args.aggregate and args.slowest <= 0:
        raise SystemExit("Pass --slowest: the pilot's slowest replication seconds, for the 110-minute dispatch rule")
    if args.allow_uncommitted and not args.pilot:
        raise SystemExit("--allow-uncommitted is for pilot and smoke runs only; results run from committed code")
    output.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate(output)
        return
    calibration = args.calibration.resolve()
    available = cells(calibration)[args.layout]
    names = list(available) if args.cells == "all" else args.cells.split(",")
    unknown = [name for name in names if name not in available]
    if unknown:
        raise SystemExit(f"Unknown {args.layout} cells {unknown}; choose from {list(available)}")
    chosen = [available[name] for name in names]
    replications = {cell.name: (args.nonbase_replications if args.nonbase_replications and cell.name != "B0"
                                else args.replications or cell.replications) for cell in chosen}
    root = sm.PILOT_SEED if args.pilot else sm.ROOT_SEED
    check_source(load_source(), json.loads(calibration.read_text()))
    draws = replace(DRAWS, s_ref_small=args.s_ref_small, s_ref_large=args.s_ref_large)
    fixed_only = {"--arms": args.arms, "--betas": args.betas, "--g2s-25": args.g2s_25,
                  "--pilot-record": args.pilot_record}
    if args.layout != "fixed" and any(fixed_only.values()):
        raise SystemExit(f"{[name for name, value in fixed_only.items() if value]} belong to the fixed-layout harness")
    arms = parse_arms(args.layout, args.arms)
    betas = parse_betas(args.betas, arms, args.pilot) if args.layout == "fixed" else None
    if args.g2s_25 and "g2s" not in arms:
        raise SystemExit("--g2s-25 needs G2-s among the arms")
    steps = parse_steps(args.shrinkage_steps, args.layout)
    if 2 in steps and (draws.s_ref_small, draws.s_ref_large) != (STEP_2_S_REF, STEP_2_S_REF):
        raise SystemExit(f"Shrinkage step 2 sets S_ref = {STEP_2_S_REF} for every roster: pass --s-ref-small "
                         f"{STEP_2_S_REF} --s-ref-large {STEP_2_S_REF}")
    s_gen = S_GEN_STEP_4 if 4 in steps else S_GEN
    launch = {"cells": replications, "s_ref": {"small": draws.s_ref_small, "large": draws.s_ref_large},
              "s_gen": s_gen}
    record = pilot_record_entry(args.pilot_record, arms, betas, args.g2s_25, launch) if args.pilot_record else None
    block = harness_block(args.layout, chosen, replications, root, args.pilot, calibration, draws, arms=arms,
                          betas=betas, g2s_25=args.g2s_25, s_gen=s_gen, pilot_record=record)
    block["shrinkage_steps"] = steps
    block = settle_block(output, block, args.allow_uncommitted)
    config_hash = configuration_hash(block, calibration)
    committed = committed_hashes(output)
    status = {(cell.name, r): replication_status(output, cell, r, config_hash, committed)
              for cell in chosen for r in range(replications[cell.name])}
    existing = [key for key, value in status.items() if value != "pending"]
    if existing and not args.resume:
        raise SystemExit(f"{len(existing)} replications already have outputs (e.g. {existing[:3]}); pass --resume")
    mismatches = [key for key, value in status.items() if value == "mismatch"]
    for name, replication in mismatches:
        print(f"{args.layout} {name} {replication}: stored under another configuration hash; not overwritten",
              flush=True)
    jobs = [{"layout": args.layout, "cell": name, "replication": replication, "root": root,
             "output_dir": str(output), "config_hash": config_hash, "calibration": str(calibration),
             "s_ref_small": draws.s_ref_small, "s_ref_large": draws.s_ref_large,
             "arms": {arm: block["arm_fleets"][arm][name] for arm in block["arms"]
                      if name in block["arm_fleets"].get(arm, {})},
             "betas": block.get("betas"), "s_gen": block["s_gen"]}
            for (name, replication), value in status.items() if value == "pending"]
    print(f"{block['harness']}: hash {config_hash[:12]}, {len(jobs)} replications to run, "
          f"{sum(value == 'done' for value in status.values())} done, {len(mismatches)} mismatched", flush=True)
    for name in THREAD_VARIABLES:  # spawned workers inherit these before numpy loads
        os.environ[name] = "1"
    os.environ.pop("STORM_JOIN_EXCLUDE_CENSORED", None)
    finished, remaining = dispatch(jobs, args.workers, args.slowest, started)
    aggregate(output)
    failed = [result for result in finished if result["status"] != "done"]
    print(f"chunk finished: {len(finished) - len(failed)} done, {len(failed)} failed, {len(remaining)} not dispatched "
          f"(remaining), {len(mismatches)} mismatched", flush=True)
    if failed or mismatches:
        raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------------------------------------------

KEY_FIELDS = ("layout", "cell", "replication", "config_hash", "pilot")
SET_FIELDS = ("binding_storms", "sum_p_demand_above_fleet", "median_expected_demand_over_fleet", "top3_gap_share",
              "sum_fleet", "sum_expected_demand", "sum_realized_demand", "sum_effective_scenarios",
              "min_effective_scenarios", "max_largest_scenario_probability")
REPLICATION_FIELDS = (
    *KEY_FIELDS, "setting", "analysis_set", "policy", "storms", "sum_mean", "sum_cvar_80", "sum_cvar_90",
    "sum_cvar_95", "sum_weighted_mean", "sum_shortage", "sum_share_short", "sum_any_short", "sum_idle",
    "sum_held_back", "sum_realized_loss", "storm_tail_80", "storm_tail_80_effective_storms", "storm_tail_90",
    "storm_tail_90_effective_storms", "realized_tail_80", "realized_tail_90", "sum_regret_cvar_90",
    "sum_relative_regret_10", "storms_relative_regret_10", "sum_relative_regret_100", "storms_relative_regret_100",
    *(f"relative_regret_{alpha}_largest_{k}" for alpha in (10, 100) for k in (1, 2, 3)), *SET_FIELDS,
)
# storms_b0.csv.gz keeps, for every policy, the storm-level values the figures and diagnostics need (ceilings by roster
# size and by E[D]/B, and idle and held-back crews); every replication folder's storms.csv.gz holds all of them.
STORMS_B0_FIELDS = (*KEY_FIELDS, *(name for name in STORM_FIELDS if name not in (
    "effective_scenarios", "largest_scenario_probability", "lp_status", "shortage", "share_short", "any_short",
    "regret_cvar_90", "relative_regret_10", "relative_regret_100")))
# Policies kept in storms_b0.csv.gz (the committed aggregates stay near the plan's 10 MB): the references, perfect
# foresight, the covariate-free anchor, the Q1-Q2 representatives and every extra (generator or Ban-Rudin) arm.
STORMS_B0_POLICIES = ("EL*", "CV*", ORACLE, "unconditional", "ridge", "quantile", "rf", "storm_scenarios", "cvar_90")
INFERENCE_FIELDS = (*KEY_FIELDS, "setting", "analysis_set", "statistic", "policy", "storms", "realized",
                    "realized_lo", "realized_hi", "population", "pseudo_realizations", "pseudo_defined",
                    "pseudo_covered", "pseudo_excludes_zero")
AGGREGATE_FILES = ("replications.csv.gz", "inference_b0.csv.gz", "storms_b0.csv.gz", "gendfl_training.csv.gz",
                   "replication_log.jsonl.gz", "runtime.jsonl.gz")


def number(text):
    return float(text) if text not in ("", None) else None


SUMMED = tuple(field for field in METRICS if not field.startswith("relative_regret"))


def summed(rows, field):
    """The sum of one storm metric over rows, or None when any storm lacks it (perfect foresight's plan metrics)."""
    values = [number(row[field]) for row in rows]
    return None if any(value is None for value in values) else float(sum(values))


def storm_weight(row):
    """The storm-normalized weight w = 1 / max(B_s, E[D_s]) (0 when both vanish, where every loss is 0)."""
    scale = max(number(row["fleet"]), number(row["expected_demand"]))
    return 1 / scale if scale > 0 else 0.0


def set_values(storm_level, unconditional):
    """Per (setting, analysis set): the realized binding count, the summed P(D > B), the median E[D]/B, the share of
    the realized covariate-free-to-perfect-foresight gap held by the three storms contributing most, and totals."""
    fleets = np.array([number(row["fleet"]) for row in storm_level])
    expected = np.array([number(row["expected_demand"]) for row in storm_level])
    realized = np.array([number(row["realized_demand"]) for row in storm_level])
    ratios = [number(row["expected_demand_over_fleet"]) for row in storm_level]
    scenarios = [v for v in (number(row.get("effective_scenarios")) for row in storm_level) if v is not None]
    largest = [v for v in (number(row.get("largest_scenario_probability")) for row in storm_level) if v is not None]
    gaps = np.sort([number(a["realized_loss"]) - number(b["realized_loss"])
                    for a, b in zip(unconditional, storm_level, strict=True)])[::-1]
    return {
        "binding_storms": int(np.sum(realized > fleets)),
        "sum_p_demand_above_fleet": summed(storm_level, "p_demand_above_fleet"),
        "median_expected_demand_over_fleet": float(np.median(ratios)) if ratios else None,
        "top3_gap_share": float(gaps[:3].sum() / gaps.sum()) if gaps.sum() > GAP_TOLERANCE else None,
        "sum_fleet": float(fleets.sum()), "sum_expected_demand": float(expected.sum()),
        "sum_realized_demand": float(realized.sum()),
        # The pipeline's effective scenario counts for its scenario plans (the plan's disclosure of effective tail
        # sizes); they do not vary with the policy, so the set's storm-level values give them.
        "sum_effective_scenarios": float(sum(scenarios)) if scenarios else None,
        "min_effective_scenarios": min(scenarios, default=None),
        "max_largest_scenario_probability": max(largest, default=None),
    }


def policies_at(record, setting):
    """The policies a replication scored at one setting: replication.json stores them per setting; records written
    before the Gen-DFL arms (the main rolling grid's) hold one list for every setting."""
    policies = record["policies"]
    return list(policies[setting] if isinstance(policies, dict) else policies)


def replication_rows(record, storms):
    """replications.csv.gz rows of one replication: per (setting, analysis set, policy scored at that setting), sums
    over the set's storms, the storm tails, the realized storm tails and the relative regrets (sums over the storms
    where they are defined, their counts and the three largest values); per (setting, analysis set), the values of
    ``set_values``. A policy is listed only at the settings where it was scored, and one that lacks a storm row
    there is an error, so no policy ever gets sums over missing storms."""
    key = {"layout": record["layout"], "cell": record["cell"], "replication": record["replication"],
           "config_hash": record["config_hash"], "pilot": int(record["pilot"])}
    rows = []
    for setting in record["fleets"]:
        policies = policies_at(record, setting)
        for set_name in record["analysis_set_names"]:
            members = [row for row in storms if row["setting"] == setting and row[set_name] == "1"]
            by_policy = {name: [row for row in members if row["policy"] == name] for name in policies}
            storm_level = by_policy[ORACLE]  # one row per storm, carrying the storm-level columns
            incomplete = [name for name, chosen in by_policy.items() if len(chosen) != len(storm_level)]
            if incomplete:
                where = f"{record['layout']} {record['cell']} {record['replication']}"
                raise ValueError(f"{where}: {incomplete} lack storm rows at {setting} ({set_name})")
            weight = {row["storm_id"]: storm_weight(row) for row in storm_level}
            shared = set_values(storm_level, by_policy["unconditional"])
            tails = record["storm_tails"].get(setting, {}).get(set_name, {})
            realized_tails = record["realized_storm_tails"].get(setting, {}).get(set_name, {})
            for name in policies:
                chosen, tail = by_policy[name], tails.get(name, {})
                row = {**key, "setting": setting, "analysis_set": set_name, "policy": name, "storms": len(chosen),
                       **{f"sum_{field}": summed(chosen, field) for field in SUMMED},
                       "sum_weighted_mean": float(sum(number(r["mean"]) * weight[r["storm_id"]] for r in chosen)),
                       "storm_tail_80": tail.get("cvar_80"), "storm_tail_90": tail.get("cvar_90"),
                       "storm_tail_80_effective_storms": tail.get("cvar_80_effective_storms"),
                       "storm_tail_90_effective_storms": tail.get("cvar_90_effective_storms"),
                       "realized_tail_80": realized_tails.get(name, {}).get("cvar_80"),
                       "realized_tail_90": realized_tails.get(name, {}).get("cvar_90"), **shared}
                for alpha in (10, 100):
                    values = [number(r[f"relative_regret_{alpha}"]) for r in chosen]
                    finite = sorted((v for v in values if v is not None and math.isfinite(v)), reverse=True)
                    defined = name != ORACLE
                    row[f"sum_relative_regret_{alpha}"] = float(sum(finite)) if defined else None
                    row[f"storms_relative_regret_{alpha}"] = len(finite) if defined else None
                    for k in range(3):
                        row[f"relative_regret_{alpha}_largest_{k + 1}"] = finite[k] if k < len(finite) else None
                rows.append(row)
    return rows


def group_key(record):
    return (record["layout"], record["cell"], int(record["replication"]), record["config_hash"])


def sort_key(key):
    """Layouts and cells in the plan's order (others after them, by name), then replication and hash."""
    layout, cell, replication, config_hash = key
    ranks = {name: rank for rank, name in enumerate(CELL_ORDER.get(layout, ()))}
    layout_rank = LAYOUTS.index(layout) if layout in LAYOUTS else len(LAYOUTS)
    return (layout_rank, layout, ranks.get(cell, len(ranks)), cell, replication, config_hash)


def merged(groups, committed):
    """New row groups replace committed groups with the same (layout, cell, replication, hash); all are sorted."""
    combined = dict(committed)
    combined.update(groups)
    return [row for key in sorted(combined, key=sort_key) for row in combined[key]]


def grouped(rows):
    groups = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)
    return groups


LOG_DROPPED = ("storm_tails", "realized_storm_tails", "reference_flags")


def log_record(record):
    """replication.json for the committed log, without the storm tails (in replications.csv.gz) and the per-storm
    reference flags (in storms.csv.gz), which it replaces by their counts per setting."""
    counts = {}
    for setting, storms in (record.get("reference_flags") or {}).items():  # {setting: {storm: flags}}
        counts[setting] = {"storms": len(storms),
                           "cv_tied": sum(bool(flags.get("cv_tied")) for flags in storms.values()),
                           "cv_replaced_by_el": sum(bool(flags.get("cv_replaced_by_el")) for flags in storms.values()),
                           "lp_not_optimal": sum("Optimal" not in str(flags.get("lp_status", "Optimal"))
                                                 for flags in storms.values())}
    return {**{key: value for key, value in record.items() if key not in LOG_DROPPED},
            "reference_flag_counts": counts}


def aggregate(output_dir):
    """Rebuild the aggregates from the finished replications under runs/ and merge them with the rows already
    committed in ``output_dir``, keyed by (layout, cell, replication, configuration hash). Deterministic."""
    output = Path(output_dir)
    built = {name: {} for name in AGGREGATE_FILES}
    records = [json.loads(path.read_text()) for path in sorted(output.glob("runs/*/*/*/replication.json"))]
    for record in sorted(records, key=lambda r: sort_key(group_key(r))):
        folder = output / "runs" / record["layout"] / record["cell"] / str(record["replication"])
        key = group_key(record)
        labels = {"layout": record["layout"], "cell": record["cell"], "replication": record["replication"],
                  "config_hash": record["config_hash"], "pilot": int(record["pilot"])}
        storms = read_gzip_csv(folder / "storms.csv.gz")
        built["replications.csv.gz"][key] = replication_rows(record, storms)
        if record["inference"]:
            built["inference_b0.csv.gz"][key] = [{**labels, "setting": rolling_evaluation.PRIMARY.name,
                                                  "analysis_set": MAIN, **row} for row in record["inference"]]
        if record["cell"] == "B0":
            built["storms_b0.csv.gz"][key] = [{**labels, **row} for row in storms
                                              if row["policy"] in STORMS_B0_POLICIES
                                              or row["policy"] not in rolling_evaluation.POLICIES]
        built["gendfl_training.csv.gz"][key] = [{**labels, **row} for row in read_gzip_csv(folder / "training.csv.gz")]
        built["replication_log.jsonl.gz"][key] = [log_record(record)]
        built["runtime.jsonl.gz"][key] = [json.loads((folder / "runtime.json").read_text())]
    fields = {"replications.csv.gz": REPLICATION_FIELDS, "inference_b0.csv.gz": INFERENCE_FIELDS,
              "storms_b0.csv.gz": STORMS_B0_FIELDS,
              "gendfl_training.csv.gz": (*KEY_FIELDS, *TRAINING_FIELDS)}
    for name in AGGREGATE_FILES:
        path = output / name
        jsonl = name.endswith(".jsonl.gz")
        committed = grouped(read_gzip_jsonl(path) if jsonl else read_gzip_csv(path)) if path.exists() else {}
        groups = {key: rows for key, rows in built[name].items() if rows}
        rows = merged(groups, committed)
        if jsonl:
            write_gzip_jsonl(path, rows)
        else:
            write_gzip_csv(path, fields[name], rows)
        print(f"{name}: {len(rows)} rows ({len(groups)} replications rebuilt, "
              f"{len(set(committed) - set(groups))} kept from the committed file)", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# The fidelity check
# ---------------------------------------------------------------------------------------------------------------

def fidelity_check(output_dir, table=RESULTS / "county_storm.csv", features=CANDIDATE_FEATURES, saved=REAL_SUMMARY):
    """The patched pipeline once on the real table (primary setting), every policy's P against the saved main run.

    The reduced grids change some selections, so differences are expected; they are reported, not gated.
    """
    output = Path(output_dir).resolve()
    if within(output, RESULTS.resolve()):
        raise SystemExit("The fidelity check writes outside storm_join/results")
    began = time.time()
    with apply_patches():
        summary = rolling_evaluation.run(table, output / "rolling", setting_names=[rolling_evaluation.PRIMARY.name],
                                         features_path=features)
    main_run = json.loads(Path(saved).read_text())
    reference = main_run["settings_results"]["primary"]["policies"]
    patched_policies = summary["settings_results"]["primary"]["policies"]
    rows = [{"policy": name, "saved_p": reference[name]["prescriptiveness"],
             "patched_p": patched_policies[name]["prescriptiveness"],
             "difference": patched_policies[name]["prescriptiveness"] - reference[name]["prescriptiveness"]}
            for name in rolling_evaluation.POLICIES]
    selections = {year: {key: {"saved": main_run["selections"][year].get(key), "patched": value}
                         for key, value in choices.items() if main_run["selections"][year].get(key) != value}
                  for year, choices in summary["selections"].items()}
    report = {"table_sha256": regression.sha256(table), "features_sha256": regression.sha256(features),
              "saved_summary": str(saved), "test_storms": summary["settings_results"]["primary"]["test_storms"],
              "policies": rows, "changed_selections": selections, "seconds": time.time() - began}
    write_atomic(output / "fidelity.json", json_text(report))
    print(f"{'policy':16s} {'saved P':>9s} {'patched P':>10s} {'difference':>11s}")
    for row in rows:
        print(f"{row['policy']:16s} {row['saved_p']:9.3f} {row['patched_p']:10.3f} {row['difference']:11.4f}")
    return report


if __name__ == "__main__":
    main()
