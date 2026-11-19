"""The declared outage mechanism of the simulation study (storm_join/simulation_plan.md, "The declared generator").

A replication keeps the real table's 68 storm rosters, their 1,663 county rows, features and customers served, and
simulates only the outcomes and the calendar. This module holds:

- ``Mechanism``, the declared mechanism's parameters, and ``InFamily``, the learned family's (the in-family cell I0);
- ``Drivers``, the per-row inputs the mechanism reads, which are never altered;
- the seeded streams: one ``numpy.random.SeedSequence`` root, keyed by (replication, stream) and, for per-storm draws,
  also by the storm's real roster index and copy index, so a storm's draws come from the same base variates in every
  cell that contains it;
- ``sample_storm``, exact ancestral sampling of one roster's true conditional law, ``table_fractions`` for a whole
  table at once, and ``draw_labels``;
- ``make_layout``, the rolling and fixed layouts with N- halving and N+ twins, and the table, features and truth
  writers;
- ``Summaries`` and ``calibration_summaries``, the targets the calibration fits and the checks it reports.

No existing module changes behavior.
"""

import csv
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import regression
from .regression import EXPOSURE, Design, capped_excess, exclusion_reason, storm_weights

ROOT_SEED, PILOT_SEED, CALIBRATION_SEED = 20261119, 20261120, 20261121
LAYOUT, LABELS, REFERENCE, VALIDATION, SCORING, TRAINING, GENERATOR = range(7)
PER_STORM_STREAMS = (LABELS, REFERENCE, VALIDATION, SCORING, GENERATOR)
HALVING = 1  # N-'s sub-stream of the layout stream
CHI_DF = 5  # the declared nu; T0's Gaussian shocks use the same normals and ignore the chi-square draws
FLOOR = 1e-4  # the learned family's log offset, u = log(f + 1e-4)
SIGMA_A, SIGMA_B = 0.12, 0.20
LINEAR_EXTRAS = ("pw_sq", "ha_q90")  # the C3 linear design: the 11 base columns, then PW and HX
TEST_SEASONS = tuple(range(2018, 2026))
FIXED_TRAINING, FIXED_VALIDATION, FIXED_TEST = tuple(range(2015, 2021)), 2022, 2023
FIXED_SIZES = {FIXED_VALIDATION: 14, FIXED_TEST: 15}
DATETIME_COLUMNS = ("decision_cycle_utc", "decision_issued_utc", "first_landfall_near_conus_utc",
                    "best_track_last_exposure_utc", "outage_window_start_utc", "outage_window_end_exclusive_utc",
                    "first_peak_utc")
FEATURE_COLUMNS = ("storm_id", "fips_code", "pw_peak_kt", "ha_q90_frac")
ELIGIBLE_FIELDS = {"issue_at_or_after_conus_landfall": "0", "overlapping_outage_window": "0", "overlapping_storms": "",
                   "county_tracked": "1", "feed_gap": "", "peak_censored": "0", "background_peak_customers_out": "0"}
CREW = 1000.0  # customers per crew


def logistic(value):
    return expit(value)


@dataclass(frozen=True)
class Mechanism:
    """Every parameter of the declared mechanism (the plan's Mechanism and Declared constants).

    ``slopes`` are the frozen anchor slopes (beta_W, beta_O, beta_A, beta_H, beta_N). ``nu`` is 5 or infinity.
    """

    beta0: float
    lam: float
    tau: float
    rho: float
    gamma0: float
    slopes: tuple
    q_u: float = 0.5
    kappa: float = 1.0
    nu: float = 5.0
    pi_s: float = 0.05
    delta_s: float = 1.5
    pi_u: float = 0.05
    delta_u: float = 5.0
    gamma_w: float = 1.0
    sigma_a: float = SIGMA_A
    sigma_b: float = SIGMA_B

    def __post_init__(self):
        if not (self.nu == CHI_DF or math.isinf(self.nu)):
            raise ValueError(f"nu must be {CHI_DF} or infinity, got {self.nu}")
        if not 0 <= self.rho <= 1 or self.tau < 0 or self.lam < 0 or len(self.slopes) != 5:
            raise ValueError("Invalid mechanism parameters")

    def to_dict(self):
        values = asdict(self)
        values["slopes"] = list(self.slopes)
        values["nu"] = "inf" if math.isinf(self.nu) else self.nu
        return values

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values["slopes"] = tuple(values["slopes"])
        values["nu"] = math.inf if values.get("nu") == "inf" else float(values.get("nu", CHI_DF))
        return cls(**values)


@dataclass(frozen=True)
class InFamily:
    """The learned generator's family with fixed parameters: the in-family control I0's true law.

    Per storm, u_i = log(f_i + 1e-4) = mu(x_i) + sigma(x_i) (sqrt(rho) z_s + sqrt(1 - rho) e_i), with mu and log sigma
    linear (intercept first) in the storm-weight-standardized C3 linear features and rho = sigmoid(r). Draws are
    clipped at zero and at full outage, and labels are rounded to whole customers.
    """

    mu: tuple
    log_sigma: tuple
    r: float

    @property
    def rho(self):
        return float(logistic(self.r))

    def to_dict(self):
        return {"mu": list(self.mu), "log_sigma": list(self.log_sigma), "r": self.r}

    @classmethod
    def from_dict(cls, values):
        return cls(tuple(values["mu"]), tuple(values["log_sigma"]), float(values["r"]))


@dataclass(frozen=True)
class Drivers:
    """Per-row inputs of one table, in its row order, with each row's storm position."""

    pw: np.ndarray
    o50: np.ndarray
    log1p_a: np.ndarray
    h: np.ndarray
    log_n: np.ndarray
    customers: np.ndarray
    weak: np.ndarray
    storm: np.ndarray  # each row's position in ``storms``
    storms: tuple  # storm IDs in order of first appearance
    x: np.ndarray = field(repr=False)  # storm-weight-standardized C3 linear features (I0 only)

    @classmethod
    def from_rows(cls, rows, design, standardization):
        """``design`` is the C3 linear Design fitted on the real eligible rows; ``standardization`` its (mean, scale)."""
        features = design.matrix(rows)
        storms = tuple(dict.fromkeys(row["storm_id"] for row in rows))
        position = {storm: index for index, storm in enumerate(storms)}
        o50 = np.array([float(row["max_50kt_overlap_share"]) for row in rows])
        overlap_wind = np.array([float(row["max_overlapping_forecast_wind_kt"]) for row in rows])
        customers = np.array([float(row[EXPOSURE]) for row in rows])
        mean, scale = standardization
        return cls(
            pw=np.array([float(row["pw_peak_kt"]) for row in rows]),
            o50=o50,
            log1p_a=features[:, regression.FEATURE_NAMES.index("log_fcst_closest_approach_km")],
            h=features[:, len(regression.FEATURE_NAMES) + LINEAR_EXTRAS.index("ha_q90")],
            log_n=np.log(customers),
            customers=customers,
            weak=(o50 == 0) & (overlap_wind <= 52.5),
            storm=np.array([position[row["storm_id"]] for row in rows]),
            storms=storms,
            x=(features - np.asarray(mean)) / np.asarray(scale),
        )

    def rows_of(self, storm_position):
        return np.flatnonzero(self.storm == storm_position)


def linear_design(real_rows):
    """The C3 linear design fitted on the real eligible rows, and its storm-weighted standardization."""
    eligible = [row for row in real_rows if exclusion_reason(row) is None]
    design = Design.fit(eligible, LINEAR_EXTRAS)
    features = design.matrix(eligible)
    mean, scale = regression.standardization(features, storm_weights([row["storm_id"] for row in eligible]))
    return design, (mean, scale)


# ---------------------------------------------------------------------------------------------------------------
# Seeds and base variates
# ---------------------------------------------------------------------------------------------------------------

def stream_rng(root, replication, stream, *key):
    """A generator keyed by (replication, stream) and, for per-storm draws, (roster index, copy index)."""
    return np.random.default_rng(np.random.SeedSequence(root, spawn_key=(replication, stream, *key)))


def storm_rng(root, replication, stream, roster, copy=0):
    if stream not in PER_STORM_STREAMS:
        raise ValueError(f"Stream {stream} is not a per-storm stream")
    return stream_rng(root, replication, stream, roster, copy)


def draw_variates(rng, size, counties):
    """Every base variate of one storm, in a fixed order, so that every cell draws the same numbers."""
    return {
        "a": rng.standard_normal((size, 1)),
        "b": rng.standard_normal((size, counties)),
        "zs": rng.standard_normal((size, 1)),
        "vs": rng.chisquare(CHI_DF, (size, 1)),
        "zi": rng.standard_normal((size, counties)),
        "vi": rng.chisquare(CHI_DF, (size, counties)),
        "uj": rng.uniform(size=(size, 1)),
        "uk": rng.uniform(size=(size, 1)),
        "ug": rng.uniform(size=(size, counties)),
        "uz": rng.uniform(size=(size, counties)),
    }


STORM_LEVEL = ("a", "zs", "vs", "uj", "uk")


def table_variates(drivers, size, rng_for_storm):
    """Base variates for every row of a table: storm-level arrays (size, storms) and row arrays (size, rows).

    ``rng_for_storm(position)`` returns the generator of the storm at that position.
    """
    storms, rows = len(drivers.storms), len(drivers.customers)
    out = {name: np.empty((size, storms if name in STORM_LEVEL else rows)) for name in
           ("a", "b", "zs", "vs", "zi", "vi", "uj", "uk", "ug", "uz")}
    for position in range(storms):
        index = drivers.rows_of(position)
        draws = draw_variates(rng_for_storm(position), size, len(index))
        for name, value in draws.items():
            if name in STORM_LEVEL:
                out[name][:, position] = value[:, 0]
            else:
                out[name][:, index] = value
    return out


def t_unit(z, v, nu):
    """A Student-t with nu degrees of freedom scaled to unit variance, from a normal and a chi-square(5) draw."""
    if math.isinf(nu):
        return z
    return z / np.sqrt(v / nu) * np.sqrt((nu - 2) / nu)


def fractions(mechanism, drivers, variates, rows=None):
    """Fractions out of the given rows (all by default) from base variates shaped as ``table_variates`` returns."""
    rows = np.arange(len(drivers.customers)) if rows is None else np.asarray(rows)
    storm = drivers.storm[rows]
    row_draws = {name: value[:, rows] for name, value in variates.items() if name not in STORM_LEVEL}
    if isinstance(mechanism, InFamily):
        x = drivers.x[rows]
        mu = mechanism.mu[0] + x @ np.asarray(mechanism.mu[1:])
        sigma = np.exp(mechanism.log_sigma[0] + x @ np.asarray(mechanism.log_sigma[1:]))
        rho = mechanism.rho
        u = mu + sigma * (np.sqrt(rho) * variates["zs"][:, storm] + np.sqrt(1 - rho) * row_draws["zi"])
        return np.clip(np.exp(u) - FLOOR, 0.0, 1.0)
    m = mechanism
    a = m.kappa * m.sigma_a * variates["a"][:, storm]
    b = m.kappa * m.sigma_b * row_draws["b"]
    w_star = np.maximum(drivers.pw[rows] * np.exp(a + b) - 34.0, 0.0) ** 2 / 100.0
    b_w, b_o, b_a, b_h, b_n = m.slopes
    eta = m.beta0 + m.lam * (b_w * w_star + b_o * drivers.o50[rows] + b_a * drivers.log1p_a[rows]
                             + b_h * drivers.h[rows] + b_n * drivers.log_n[rows])
    shock = m.tau * (np.sqrt(m.rho) * t_unit(variates["zs"], variates["vs"], m.nu)[:, storm]
                     + np.sqrt(1 - m.rho) * t_unit(row_draws["zi"], row_draws["vi"], m.nu))
    storm_wide = variates["uj"][:, storm] < m.pi_s
    surprise = (variates["uk"][:, storm] < m.pi_u) & (row_draws["ug"] < m.q_u) & drivers.weak[rows]
    zero = row_draws["uz"] < logistic(m.gamma0 - m.gamma_w * w_star)
    value = logistic(eta + shock + m.delta_s * storm_wide + m.delta_u * surprise)
    return np.where(zero, 0.0, value)


def sample_storm(mechanism, drivers, position, size, rng):
    """An (size, counties) array of fractions out: exact ancestral samples of one roster's true conditional law."""
    index = drivers.rows_of(position)
    draws = draw_variates(rng, size, len(index))
    local = Drivers(**{**{name: getattr(drivers, name)[index] for name in
                          ("pw", "o50", "log1p_a", "h", "log_n", "customers", "weak", "x")},
                       "storm": np.zeros(len(index), dtype=int), "storms": (drivers.storms[position],)})
    return fractions(mechanism, local, draws)


def labels_from_fractions(values, customers):
    """Whole customers out, at most customers served."""
    return np.minimum(np.rint(values * customers), customers).astype(np.int64)


def draw_labels(mechanism, drivers, root, replication, roster_of, copy_of):
    """One label per row: each storm's draw from stream 1, keyed by its real roster index and copy index."""
    labels = np.empty(len(drivers.customers), dtype=np.int64)
    for position in range(len(drivers.storms)):
        index = drivers.rows_of(position)
        rng = storm_rng(root, replication, LABELS, roster_of[position], copy_of[position])
        labels[index] = labels_from_fractions(sample_storm(mechanism, drivers, position, 1, rng)[0],
                                              drivers.customers[index])
    return labels


# ---------------------------------------------------------------------------------------------------------------
# Layouts and files
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LayoutStorm:
    storm_id: str  # the new SMkkYYYY ID
    roster: int  # real roster index, 0-67 in the real table's order
    copy: int  # 0 for originals, 1 for N+ twins
    season: int


def real_rosters(real_rows):
    """Real storm IDs in table order, each with its season and row indices."""
    storms = list(dict.fromkeys(row["storm_id"] for row in real_rows))
    seasons = {row["storm_id"]: int(row["season"]) for row in real_rows}
    rows = {storm: [] for storm in storms}
    for index, row in enumerate(real_rows):
        rows[row["storm_id"]].append(index)
    return storms, seasons, rows


def season_slots(real_rows, kind):
    """The season of each slot a permutation fills: the real counts per season (rolling), or 39/14/15 (fixed)."""
    storms, seasons, _ = real_rosters(real_rows)
    counts = Counter(seasons[storm] for storm in storms)
    if kind == "rolling":
        return [season for season in sorted(counts) for _ in range(counts[season])]
    if kind == "fixed":
        training = [season for season in FIXED_TRAINING for _ in range(counts[season])]
        slots = training + [FIXED_VALIDATION] * FIXED_SIZES[FIXED_VALIDATION] + [FIXED_TEST] * FIXED_SIZES[FIXED_TEST]
        if len(slots) != len(storms):
            raise ValueError(f"The fixed layout needs {len(slots)} storms, the table has {len(storms)}")
        return slots
    raise ValueError(f"Unknown layout {kind!r}")


def make_layout(real_rows, kind, rng, halving_rng=None, twins=False):
    """Assign the real rosters to seasons by a uniformly random permutation that keeps the slot counts.

    ``halving_rng`` (N-) keeps ceil(c/2) of each season's c storms; ``twins`` (N+) adds one twin per storm in the
    same season. Storm IDs become SMkkYYYY, numbered within each season by the storms' decision times.
    """
    storms, _, rows = real_rosters(real_rows)
    slots = season_slots(real_rows, kind)
    permutation = rng.permutation(len(slots))
    assigned = [(roster, slots[permutation[roster]]) for roster in range(len(storms))]
    if halving_rng is not None:
        by_season = {}
        for roster, season in assigned:
            by_season.setdefault(season, []).append(roster)
        kept = set()
        for season in sorted(by_season):
            group = by_season[season]
            keep = math.ceil(len(group) / 2)
            kept.update(int(roster) for roster in halving_rng.permutation(group)[:keep])
        assigned = [(roster, season) for roster, season in assigned if roster in kept]
    entries = [(roster, 0, season) for roster, season in assigned]
    if twins:
        entries += [(roster, 1, season) for roster, season in assigned]
    decision = {roster: real_rows[rows[storms[roster]][0]]["decision_issued_utc"] for roster in range(len(storms))}
    numbered, counter = [], Counter()
    for roster, copy, season in sorted(entries, key=lambda e: (e[2], decision[e[0]][5:], e[0], e[1])):
        counter[season] += 1
        numbered.append(LayoutStorm(f"SM{counter[season]:02d}{season}", roster, copy, season))
    return tuple(numbered)


def shift_years(stamp, years):
    """Move an ISO timestamp by whole years (empty stays empty)."""
    if not stamp or years == 0:
        return stamp
    moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    try:
        moved = moment.replace(year=moment.year + years)
    except ValueError:  # 29 February
        moved = moment.replace(year=moment.year + years, day=28)
    return moved.strftime("%Y-%m-%dT%H:%M:%SZ")


def layout_rows(real_rows, layout):
    """The real row indices of each layout storm, in layout order, as a flat list with each row's layout position."""
    storms, _, rows = real_rosters(real_rows)
    order, position = [], []
    for index, entry in enumerate(layout):
        order.extend(rows[storms[entry.roster]])
        position.extend([index] * len(rows[storms[entry.roster]]))
    return np.array(order), np.array(position)


def simulated_rows(real_rows, layout, labels):
    """The simulated table's rows: real rosters and features, new IDs and calendar, every row eligible.

    ``labels`` holds one whole-customer label per row of ``layout_rows(real_rows, layout)``.
    """
    order, position = layout_rows(real_rows, layout)
    if len(labels) != len(order):
        raise ValueError("One label per layout row is required")
    out = []
    for index, slot, label in zip(order, position, labels):
        real, entry = real_rows[index], layout[slot]
        if not 0 <= int(label) <= int(float(real[EXPOSURE])):
            raise ValueError("Labels must lie between zero and customers served")
        row = dict(real)
        shift = entry.season - int(real["season"])
        row.update({name: shift_years(real[name], shift) for name in DATETIME_COLUMNS if name in real})
        row.update(ELIGIBLE_FIELDS)
        row.update({"storm_id": entry.storm_id, "storm_name": entry.storm_id, "season": str(entry.season),
                    "peak_customers_out": str(int(label)), "peak_excess_customers_out": str(int(label))})
        out.append(row)
    return out


def table_fields(table_path=regression.RESULTS / "county_storm.csv"):
    """The real table's own header, in its order."""
    with Path(table_path).open(newline="", encoding="utf-8-sig") as stream:
        return csv.DictReader(stream).fieldnames


def write_table(path, rows, fields):
    """Write simulated rows with the real table's 61 columns; candidate feature columns are not written here."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_features(path, rows):
    """The features file, re-keyed to the new IDs and written without a sidecar."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FEATURE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_truth(path, real_rows, layout, cell, seeds, mechanism):
    """The truth sidecar: the layout map, the cell's parameters and the seeds. The models never read it."""
    storms, _, _ = real_rosters(real_rows)
    payload = {
        "cell": cell,
        "layout": [{"storm_id": e.storm_id, "real_storm_id": storms[e.roster], "roster": e.roster, "copy": e.copy,
                    "season": e.season} for e in layout],
        "mechanism": mechanism.to_dict() if mechanism is not None else None,
        "seeds": seeds,
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Calibration summaries
# ---------------------------------------------------------------------------------------------------------------

FITTED = ("zero_share", "median_fraction", "p90_fraction", "icc", "r2", "surprise_share", "binding_25")
CHECKS = ("p25_fraction", "p75_fraction", "p95_fraction", "p99_fraction", "share_90pct_out", "share_capped",
          "storm_total_p10", "storm_total_p25", "storm_total_p50", "storm_total_p75", "storm_total_p90",
          "top3_demand_share", "binding_10", "binding_50", "binding_100")


class RidgeSplit:
    """The pipeline's 11-feature Ridge on one fitting set, for every alpha, as linear maps of the fractions.

    It reproduces ``allocation_backtest.ridge_fraction_forecast``: storm-weighted standardization, Ridge without
    intercept on the standardized fraction with the storm weights, predictions clipped to [0, 1]. Because the
    standardized columns have weighted mean zero, the coefficients are (X'WX + alpha I)^-1 X'W y for any target.
    """

    def __init__(self, fit_x, weights, alphas):
        mean, scale = regression.standardization(fit_x, weights)
        self.mean, self.scale, self.weights = mean, scale, weights
        design = (fit_x - mean) / scale
        gram = design.T @ (design * weights[:, None])
        cross = design.T * weights[None, :]
        self.maps = {alpha: np.linalg.solve(gram + alpha * np.eye(design.shape[1]), cross) for alpha in alphas}

    def predict(self, targets, query_x, alpha):
        """Clipped predictions (tables, query rows) for target fractions (tables, fitting rows)."""
        coefficients = targets @ self.maps[alpha].T
        level = targets @ self.weights
        query = (query_x - self.mean) / self.scale
        return np.clip(level[:, None] + coefficients @ query.T, 0.0, 1.0)


class Summaries:
    """The calibration summaries of label vectors on one table's rows (``mask`` marks the scored rows).

    Fitted targets (the plan's seven): share of zero labels, median and 90th percentile of the fraction out, the
    between-storm share (ICC) of logit residuals after a storm-weighted linear fit on the C3 linear design and that
    fit's storm-weighted R^2, the share of rows with weak exposure yet at least half out, and the share of 2018-2025
    storms whose demand exceeds a 25% fleet under the pipeline's own fleet rule.
    """

    def __init__(self, rows, design, mask=None):
        self.rows = rows
        self.mask = np.ones(len(rows), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self.storm_ids = np.array([row["storm_id"] for row in rows])
        self.storms = list(dict.fromkeys(self.storm_ids))
        self.position = np.array([self.storms.index(s) for s in self.storm_ids])
        self.season = np.array([int(row["season"]) for row in rows])
        self.customers = np.array([float(row[EXPOSURE]) for row in rows])
        o50 = np.array([float(row["max_50kt_overlap_share"]) for row in rows])
        wind = np.array([float(row["max_overlapping_forecast_wind_kt"]) for row in rows])
        self.weak = (o50 == 0) & (wind <= 52.5)
        m = self.mask
        linear = design.matrix([row for row, keep in zip(rows, m) if keep])
        self.fit_weights = storm_weights(list(self.storm_ids[m]))
        basis = np.column_stack([np.ones(m.sum()), linear]) * np.sqrt(self.fit_weights)[:, None]
        self.q, _ = np.linalg.qr(basis)
        groups = self.position[m]
        _, self.group_index = np.unique(groups, return_inverse=True)
        self.group_sizes = np.bincount(self.group_index)
        self.base_x = Design().matrix(rows)
        self._binding_setup()

    def _binding_setup(self):
        self.splits = []
        m = self.mask
        for year in TEST_SEASONS:
            query = self.season == year
            scored = np.bincount(self.position[query & m], minlength=len(self.storms)) > 0
            if not scored.any():
                continue
            select, validate, fit = m & (self.season < year - 1), m & (self.season == year - 1), m & (self.season < year)
            if not (select.any() and validate.any()):
                raise ValueError(f"Season {year} has no selection or validation rows")
            self.splits.append({
                "query": query, "scored": scored, "select": select, "validate": validate, "fit": fit,
                "select_ridge": RidgeSplit(self.base_x[select], storm_weights(list(self.storm_ids[select])),
                                           regression.ALPHAS),
                "validation_weights": storm_weights(list(self.storm_ids[validate])),
                "fit_weights": storm_weights(list(self.storm_ids[fit])),
                "fit_rows": fit,
            })

    def _logit_residuals(self, fraction):
        clipped = np.clip(fraction, 1e-3, 1 - 1e-3)
        y = np.log(clipped / (1 - clipped))
        root = np.sqrt(self.fit_weights)
        scaled = y * root
        residual = (scaled - (scaled @ self.q) @ self.q.T) / root
        return y, residual

    def icc_r2(self, fraction):
        """ICC (one-way ANOVA estimator with the unbalanced n0) and storm-weighted R^2, per table."""
        y, residual = self._logit_residuals(fraction)
        n, k = residual.shape[1], len(self.group_sizes)
        means = np.stack([np.bincount(self.group_index, weights=r, minlength=k) for r in residual]) / self.group_sizes
        grand = residual.mean(axis=1, keepdims=True)
        between = (self.group_sizes * (means - grand) ** 2).sum(axis=1)
        within = ((residual - means[:, self.group_index]) ** 2).sum(axis=1)
        msb, msw = between / (k - 1), within / (n - k)
        n0 = (n - np.sum(self.group_sizes ** 2) / n) / (k - 1)
        icc = (msb - msw) / (msb + (n0 - 1) * msw)
        w = self.fit_weights
        centered = y - (y @ w)[:, None]
        total = (centered ** 2) @ w
        r2 = 1 - (residual ** 2) @ w / np.where(total > 0, total, 1.0)
        # A table whose clipped logits are all equal has no defined ICC or R^2 (both would be round-off noise).
        return np.where(between + within > 1e-12 * n, icc, np.nan), np.where(total > 1e-12, r2, np.nan)

    def binding(self, labels, fractions_of_fleet=(0.25,)):
        """Share of scored 2018-2025 storms whose realized demand exceeds each fraction of the pipeline's fleet.

        The pipeline's rule: for test season y, the 11-feature Ridge alpha is chosen from ``regression.ALPHAS`` by
        storm-weighted validation RMSE in customers on season y - 1, with the Ridge fitted on the seasons before
        y - 1; the Ridge is refitted at that alpha on all seasons before y, and each storm's fleet is the fraction
        of its summed forecast in crews over its full roster.
        """
        labels = np.atleast_2d(labels).astype(float)
        frac = np.clip(np.where(self.mask, labels, 0.0) / self.customers, 0, 1)
        hits = {share: np.zeros(len(labels)) for share in fractions_of_fleet}
        total = 0
        for split in self.splits:
            select, validate = split["select"], split["validate"]
            ridge = split["select_ridge"]
            customers_val = self.customers[validate]
            best = None
            for alpha in regression.ALPHAS:
                prediction = ridge.predict(frac[:, select], self.base_x[validate], alpha) * customers_val
                rmse = np.sqrt(((prediction - labels[:, validate]) ** 2) @ split["validation_weights"])
                best = (rmse, np.full(len(labels), alpha)) if best is None else (
                    np.minimum(best[0], rmse), np.where(rmse < best[0], alpha, best[1]))
            fit = split["fit_rows"]
            refit = RidgeSplit(self.base_x[fit], split["fit_weights"], tuple(np.unique(best[1])))
            query = split["query"]
            crews = np.empty((len(labels), query.sum()))
            for alpha in np.unique(best[1]):
                tables = best[1] == alpha
                crews[tables] = refit.predict(frac[tables][:, fit], self.base_x[query], alpha) * self.customers[query]
            crews /= CREW
            forecast = np.stack([np.bincount(self.position[query], weights=c, minlength=len(self.storms))
                                 for c in crews])
            scored_rows = query & self.mask
            demand = np.stack([np.bincount(self.position[scored_rows], weights=l[scored_rows] / CREW,
                                           minlength=len(self.storms)) for l in labels])
            for share in fractions_of_fleet:
                hits[share] += ((demand > share * forecast) & split["scored"]).sum(axis=1)
            total += int(split["scored"].sum())
        return {share: value / total for share, value in hits.items()}

    def evaluate(self, labels, checks=False):
        """A dict of arrays (one value per label vector) of the fitted targets, and the checks if asked."""
        labels = np.atleast_2d(labels).astype(float)
        scored = labels[:, self.mask]
        fraction = scored / self.customers[self.mask]
        icc, r2 = self.icc_r2(fraction)
        binding = self.binding(labels, (0.25, 0.10, 0.50, 1.00) if checks else (0.25,))
        out = {
            "zero_share": (scored == 0).mean(axis=1),
            "median_fraction": np.median(fraction, axis=1),
            "p90_fraction": np.quantile(fraction, 0.9, axis=1),
            "icc": icc,
            "r2": r2,
            "surprise_share": (self.weak[self.mask] & (fraction >= 0.5)).mean(axis=1),
            "binding_25": binding[0.25],
        }
        if checks:
            quantiles = np.quantile(fraction, [0.25, 0.75, 0.95, 0.99], axis=1)
            totals = np.stack([np.bincount(self.position[self.mask], weights=s / CREW, minlength=len(self.storms))
                               for s in scored])
            totals = totals[:, np.bincount(self.position[self.mask], minlength=len(self.storms)) > 0]
            storm_quantiles = np.quantile(totals, [0.10, 0.25, 0.50, 0.75, 0.90], axis=1)
            top3 = np.sort(totals, axis=1)[:, -3:].sum(axis=1) / totals.sum(axis=1)
            out.update({
                "p25_fraction": quantiles[0], "p75_fraction": quantiles[1], "p95_fraction": quantiles[2],
                "p99_fraction": quantiles[3], "share_90pct_out": (fraction >= 0.9).mean(axis=1),
                "share_capped": (fraction >= 1).mean(axis=1),
                "storm_total_p10": storm_quantiles[0], "storm_total_p25": storm_quantiles[1],
                "storm_total_p50": storm_quantiles[2], "storm_total_p75": storm_quantiles[3],
                "storm_total_p90": storm_quantiles[4], "top3_demand_share": top3,
                "binding_10": binding[0.10], "binding_50": binding[0.50], "binding_100": binding[1.00],
            })
        return out


def calibration_summaries(rows, design=None):
    """The fitted targets and checks of one table (real or simulated), scored on its eligible rows."""
    mask = np.array([exclusion_reason(row) is None for row in rows])
    design = design or linear_design(rows)[0]
    labels = np.array([capped_excess(row) if keep else 0 for row, keep in zip(rows, mask)], dtype=float)
    values = Summaries(rows, design, mask).evaluate(labels, checks=True)
    return {name: float(value[0]) for name, value in values.items()}
