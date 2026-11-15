"""Measure how often an unobserved stretch would change a window's recorded peak.

Run from the project root after the build:
  uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.label_audit

Virtual unobserved runs are placed at every position of every clean window:
a labeled row with no feed gap, no unknown slot, and a peak of at least 100
customers out. For each placement the peak recorded outside the run is
compared with the true peak, grouped by run length and by what a real run
lets one observe: the border share, the larger count next to the run over the
largest count outside it. These rates are the evidence behind the unknown-run
rule in ``outages.py``. The table is written to results/label_audit.json.
"""

import csv
import json
from datetime import datetime, timezone

import numpy as np

from .build import EAGLEI
from .outages import OutageWindow, window_series
from .regression import RESULTS


RUN_SLOTS = (25, 48, 62, 96)
SHARE_BANDS = ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.0))
MIN_PEAK = 100


def utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def clean_windows(table):
    """Windows the build labeled without feed gaps or unknown slots, as OutageWindow objects."""
    return [OutageWindow(row["storm_id"], row["fips_code"], utc(row["outage_window_start_utc"]),
                         utc(row["outage_window_end_exclusive_utc"]))
            for row in table
            if row["county_tracked"] == "1" and not row["feed_gap"] and int(row["unknown_intervals"]) == 0
            and row["peak_customers_out"] and int(row["peak_customers_out"]) >= MIN_PEAK]


def placement_rates(series_list, length):
    """Recorded-over-true peak ratios and observable border shares for every placement of one run length."""
    shares, ratios = [], []
    for counts in series_list:
        series = np.maximum(np.asarray(counts, dtype=float), 0)  # absent slots are zero for tracked counties
        peak = series.max()
        for start in range(1, len(series) - length - 1):
            outside = max(series[:start].max(), series[start + length:].max())
            if outside > 0:
                shares.append(max(series[start - 1], series[start + length]) / outside)
                ratios.append(outside / peak)
    return np.asarray(shares), np.asarray(ratios)


def audit(table, eaglei_dir=EAGLEI):
    windows = clean_windows(table)
    series = window_series(eaglei_dir, windows)
    if any(min(counts) < -1 for counts in series.values()):
        raise ValueError("A window the build found clean has unknown slots in the extract; rebuild first")
    result = {"clean_windows": len(windows), "min_peak": MIN_PEAK, "runs": []}
    for length in RUN_SLOTS:
        shares, ratios = placement_rates(series.values(), length)
        bands = []
        for low, high in SHARE_BANDS:
            mask = (shares >= low) & ((shares < high) if high < 1 else (shares <= high))
            values = ratios[mask]
            bands.append({"share_from": low, "share_to": high, "placements": int(mask.sum()),
                          "exact_share": float(np.mean(values >= 0.9999)) if mask.any() else None,
                          "mean_ratio": float(values.mean()) if mask.any() else None,
                          "p5_ratio": float(np.quantile(values, 0.05)) if mask.any() else None})
        result["runs"].append({"hours": length / 4, "placements": int(len(shares)), "bands": bands})
    return result


def main():
    with (RESULTS / "county_storm.csv").open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    result = audit(table)
    (RESULTS / "label_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{result['clean_windows']} clean windows with a peak of at least {MIN_PEAK} customers out")
    for run in result["runs"]:
        print(f"Unobserved run of {run['hours']:g} h, {run['placements']:,} placements: share of placements where the "
              "recorded peak stays exact, by border share")
        for band in run["bands"]:
            if band["placements"]:
                print(f"  [{band['share_from']:.2f}, {band['share_to']:.2f}]: {band['exact_share']:.1%} exact, "
                      f"mean recorded/true {band['mean_ratio']:.3f}, 5th percentile {band['p5_ratio']:.3f} "
                      f"({band['placements']:,})")


if __name__ == "__main__":
    main()
