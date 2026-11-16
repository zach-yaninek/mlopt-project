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
from .outages import UNKNOWN, OutageWindow, collection_gaps, read_coverage, slot_number, window_series
from .regression import RESULTS


# 6.25 h is the Florence gap; 11.75 h and 23.75 h are the longest runs of the censored and ignored tiers.
RUN_SLOTS = (25, 47, 48, 62, 95, 96)
# The first band holds zero borders alone: absent or zero counts on both sides of the run.
SHARE_BANDS = ((0.0, 0.0), (0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.0))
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


def placement_rates(series_list, length, known_list=None):
    """Recorded-over-true peak ratios, observable border shares, and series indices for every placement.

    ``known_list`` optionally marks each series' observed slots; a placement then needs its run and both
    borders observed, and the true and recorded peaks use observed slots only.
    """
    shares, ratios, owners = [], [], []
    for owner, counts in enumerate(series_list):
        series = np.maximum(np.asarray(counts, dtype=float), 0)  # absent slots are zero for tracked counties
        known = np.ones(len(series), bool) if known_list is None else np.asarray(known_list[owner])
        observed = np.where(known, series, -np.inf)
        peak = observed.max()
        for start in range(1, len(series) - length - 1):
            if not known[start - 1:start + length + 1].all():
                continue
            outside = max(observed[:start].max(), observed[start + length:].max())
            if outside > 0:
                shares.append(max(series[start - 1], series[start + length]) / outside)
                ratios.append(outside / peak)
                owners.append(owner)
    return np.asarray(shares), np.asarray(ratios), np.asarray(owners, dtype=int)


def band_mask(shares, low, high):
    """Placements in one border-share band; a band ending at zero holds zero borders alone."""
    if high == 0:
        return shares == 0
    above = shares > low if low == 0 else shares >= low
    return above & ((shares < high) if high < 1 else (shares <= high))


def storm_balanced_exact(ratios, owners, storms, mask):
    """The exact share with every storm's placements given equal total weight."""
    keys = np.array([storms[owner] for owner in owners[mask]])
    exact = (ratios[mask] >= 0.9999).astype(float)
    per_storm = [exact[keys == key].mean() for key in np.unique(keys)]
    return float(np.mean(per_storm)) if per_storm else None


def censored_check(table, eaglei_dir=EAGLEI, length=25):
    """Exact shares for virtual runs placed on the observed slots of the censored rows themselves."""
    rows = [row for row in table if row["peak_censored"] == "1"]
    if not rows:
        return None
    windows = [OutageWindow(row["storm_id"], row["fips_code"], utc(row["outage_window_start_utc"]),
                            utc(row["outage_window_end_exclusive_utc"])) for row in rows]
    series = window_series(eaglei_dir, windows)
    spans = [(slot_number(window.start), slot_number(window.end)) for window in windows]
    years = {window.start.year for window in windows} | {window.end.year for window in windows}
    gaps = set(collection_gaps(read_coverage(eaglei_dir, years), spans).tolist())
    counts, known = [], []
    for window, (low, high) in zip(windows, spans):
        values = series[window.storm_id, window.fips_code]
        counts.append(values)
        known.append([slot not in gaps and value not in UNKNOWN for slot, value in zip(range(low, high), values)])
    shares, ratios, _ = placement_rates(counts, length, known)
    return {"rows": len(rows), "hours": length / 4, "bands": [
        {"share_from": low, "share_to": high, "placements": int(band_mask(shares, low, high).sum()),
         "exact_share": float(np.mean(ratios[band_mask(shares, low, high)] >= 0.9999))
         if band_mask(shares, low, high).any() else None}
        for low, high in SHARE_BANDS if low >= 0.5]}


def audit(table, eaglei_dir=EAGLEI):
    windows = clean_windows(table)
    series = window_series(eaglei_dir, windows)
    if any(min(counts) < -1 for counts in series.values()):
        raise ValueError("A window the build found clean has unknown slots in the extract; rebuild first")
    storms = [window.storm_id for window in windows]
    ordered = [series[window.storm_id, window.fips_code] for window in windows]
    result = {"clean_windows": len(windows), "storms": len(set(storms)), "min_peak": MIN_PEAK, "runs": []}
    for length in RUN_SLOTS:
        shares, ratios, owners = placement_rates(ordered, length)
        bands = []
        for low, high in SHARE_BANDS:
            mask = band_mask(shares, low, high)
            values = ratios[mask]
            bands.append({"share_from": low, "share_to": high, "placements": int(mask.sum()),
                          "exact_share": float(np.mean(values >= 0.9999)) if mask.any() else None,
                          "storm_balanced_exact_share": storm_balanced_exact(ratios, owners, storms, mask),
                          "mean_ratio": float(values.mean()) if mask.any() else None,
                          "p5_ratio": float(np.quantile(values, 0.05)) if mask.any() else None})
        result["runs"].append({"hours": length / 4, "placements": int(len(shares)), "bands": bands})
    result["censored_rows"] = censored_check(table, eaglei_dir)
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
                low, high = band["share_from"], band["share_to"]
                label = ("zero border" if high == 0
                         else f"({low:.2f}, {high:.2f})" if low == 0 else f"[{low:.2f}, {high:.2f})")
                print(f"  {label}: {band['exact_share']:.1%} exact ({band['storm_balanced_exact_share']:.1%} with "
                      f"storms weighted equally), mean recorded/true {band['mean_ratio']:.3f}, 5th percentile "
                      f"{band['p5_ratio']:.3f} ({band['placements']:,})")
    check = result["censored_rows"]
    if check:
        print(f"On the observed slots of the {check['rows']} censored rows, a hidden {check['hours']:g} h run "
              "is exact in: "
              + ", ".join(f"[{band['share_from']:.2f}, {band['share_to']:.2f}] {band['exact_share']:.1%}"
                          f" ({band['placements']:,})" for band in check["bands"] if band["placements"]))


if __name__ == "__main__":
    main()
