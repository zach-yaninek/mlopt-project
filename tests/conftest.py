"""Shared synthetic county–storm table in the rebuilt schema."""

import csv
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest


FIELDS = [
    "storm_id", "storm_name", "season", "fips_code", "county", "state_fips", "decision_cycle_utc",
    "decision_issued_utc", "decision_technique", "population_2010", "land_area_km2",
    "max_34kt_overlap_share", "max_50kt_overlap_share", "first_34kt_overlap_hours",
    "max_overlapping_forecast_wind_kt", "available_34kt_forecast_steps", "fcst_closest_approach_km",
    "fcst_closest_approach_hours", "fcst_vmax_at_closest_approach_kt", "fcst_forward_speed_kmh",
    "first_landfall_near_conus_utc", "issue_at_or_after_conus_landfall", "best_track_available", "best_track_exposed",
    "best_track_last_exposure_utc", "outage_window_start_utc", "outage_window_end_exclusive_utc",
    "outage_window_rule", "overlapping_outage_window", "overlapping_storms", "customers_served", "customers_source",
    "prior_record_days", "tracking_lookback_days", "recent_record_days", "county_tracked", "expected_intervals",
    "reported_intervals", "absent_intervals", "reported_zero_intervals", "missing_count_intervals",
    "conflicting_intervals", "collection_gap_intervals", "unknown_intervals", "duplicate_records",
    "longest_absent_run_hours", "max_reported_customers_out", "feed_gap", "peak_censored", "peak_customers_out",
    "first_peak_utc",
    "intervals_at_peak", "peak_in_final_6h", "background_peak_customers_out", "baseline_days",
    "baseline_median_customers_out", "baseline_reported_intervals", "baseline_longest_absent_run_hours",
    "baseline_skipped_intervals", "baseline_duplicate_records", "peak_excess_customers_out",
]


def utc(moment):
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def synthetic_rows(seed=0, storms_per_season=3, counties_per_storm=8):
    """Generate a learnable table: closer, stronger forecasts raise the fraction of customers out."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in range(2015, 2026):
        for number in range(1, storms_per_season + 1):
            storm_id = f"AL{number:02d}{season}"
            issue = datetime(season, 6 + 2 * number, 10, 3, tzinfo=UTC)
            strength = rng.uniform(40, 130)
            for county in range(counties_per_storm):
                fips = f"{12 + county % 3:02d}{(number * 37 + county * 11) % 900 + 1:03d}"
                customers = int(rng.lognormal(10.5, 1.0)) + 500
                distance = rng.uniform(0, 300)
                fraction = np.clip(0.9 * (strength / 130) * np.exp(-distance / 120) + rng.normal(0, 0.03), 0, 1)
                baseline = int(rng.integers(0, 30))
                excess = int(round(fraction * customers))
                tracked = 0 if county == counties_per_storm - 1 and number == 1 else 1
                end = issue + timedelta(hours=int(rng.integers(96, 200)))
                rows.append({
                    "storm_id": storm_id, "storm_name": f"S{number}", "season": season, "fips_code": fips,
                    "county": f"C{county}", "state_fips": fips[:2], "decision_cycle_utc": utc(issue - timedelta(hours=3)),
                    "decision_issued_utc": utc(issue), "decision_technique": "OFCL",
                    "population_2010": int(customers / 0.45), "land_area_km2": round(rng.uniform(200, 3000), 3),
                    "max_34kt_overlap_share": round(rng.uniform(0.05, 1), 4),
                    "max_50kt_overlap_share": round(rng.uniform(0, 0.5) * (strength > 70), 4),
                    "first_34kt_overlap_hours": float(rng.choice([9, 21, 33, 45, 69])),
                    "max_overlapping_forecast_wind_kt": int(strength), "available_34kt_forecast_steps": 5,
                    "fcst_closest_approach_km": round(distance, 3), "fcst_closest_approach_hours": float(rng.integers(0, 90)),
                    "fcst_vmax_at_closest_approach_kt": round(strength * rng.uniform(0.6, 1), 2),
                    "fcst_forward_speed_kmh": round(rng.uniform(5, 35), 3),
                    "first_landfall_near_conus_utc": "", "issue_at_or_after_conus_landfall": 0,
                    "best_track_available": 1, "best_track_exposed": 1,
                    "best_track_last_exposure_utc": utc(end - timedelta(hours=72)),
                    "outage_window_start_utc": utc(issue), "outage_window_end_exclusive_utc": utc(end),
                    "outage_window_rule": "exposure_plus_72h", "overlapping_outage_window": 0, "overlapping_storms": "",
                    "customers_served": customers, "customers_source": "synthetic",
                    "prior_record_days": 200 if tracked else 0, "tracking_lookback_days": 365,
                    "recent_record_days": 20 if tracked else 0, "county_tracked": tracked,
                    "expected_intervals": int((end - issue).total_seconds() // 900), "reported_intervals": 100,
                    "absent_intervals": 0, "reported_zero_intervals": 0, "missing_count_intervals": 0,
                    "conflicting_intervals": 0, "collection_gap_intervals": 0, "unknown_intervals": 0,
                    "duplicate_records": 0, "longest_absent_run_hours": 2.0,
                    "max_reported_customers_out": excess + baseline, "feed_gap": "",
                    "peak_censored": 0 if tracked else "",
                    "peak_customers_out": excess + baseline if tracked else "",
                    "first_peak_utc": utc(issue + timedelta(hours=30)) if tracked else "",
                    "intervals_at_peak": 1 if tracked else "", "peak_in_final_6h": 0 if tracked else "",
                    "background_peak_customers_out": baseline if tracked else "", "baseline_days": 28,
                    "baseline_median_customers_out": baseline // 2 if tracked else "",
                    "baseline_reported_intervals": 1500, "baseline_longest_absent_run_hours": 6.0,
                    "baseline_skipped_intervals": 0, "baseline_duplicate_records": 0,
                    "peak_excess_customers_out": excess if tracked else "",
                })
    return rows


@pytest.fixture
def county_storm_csv(tmp_path):
    path = tmp_path / "county_storm.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(synthetic_rows())
    return path


CANDIDATE_FIELDS = ["storm_id", "fips_code", "pw_peak_kt", "ha_q90_frac", "ha_valid_days", "ha_filled"]


def synthetic_candidate_features(rows, seed=1, missing_every=13):
    """Candidate columns in the candidate_features.csv schema for every synthetic row.

    The parametric wind rises with forecast strength and falls with distance. The routine outage fraction is
    lognormal; every ``missing_every``-th row has none, so the fit-time median fill applies in every season, and
    a few rows exceed one, which the transform caps.
    """
    rng = np.random.default_rng(seed)
    features = []
    for index, row in enumerate(rows):
        strength, distance = float(row["max_overlapping_forecast_wind_kt"]), float(row["fcst_closest_approach_km"])
        wind = strength * np.exp(-distance / 150) + rng.uniform(0, 5)
        q90 = 1.5 if index % 97 == 40 else float(rng.lognormal(-4.5, 1.2))
        missing = index % missing_every == 5
        features.append({
            "storm_id": row["storm_id"], "fips_code": row["fips_code"], "pw_peak_kt": round(float(wind), 4),
            "ha_q90_frac": "" if missing else round(q90, 8), "ha_valid_days": 0 if missing else 361,
            "ha_filled": int(missing),
        })
    return features


def write_candidate_features(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CANDIDATE_FIELDS)
        writer.writeheader()
        writer.writerows(synthetic_candidate_features(rows))
    return path


@pytest.fixture
def candidate_features_csv(county_storm_csv, tmp_path):
    """Synthetic candidate features keyed one to one with the county_storm_csv table."""
    with county_storm_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return write_candidate_features(tmp_path / "candidate_features.csv", rows)
