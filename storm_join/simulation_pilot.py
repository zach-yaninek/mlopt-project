"""Pilot tools of the simulation study (storm_join/simulation_plan.md, "References: SAA check" and "Compute budget
and shrinkages"): the SAA check that fixes S_ref, and the runtime projection that decides any shrinkage.

usage:
  python -m storm_join.simulation_pilot saa PILOT_DIR [--output FILE]
  python -m storm_join.simulation_pilot project PILOT_DIR

PILOT_DIR is a pilot run's output folder (simulation_run.py --pilot). Pilot outputs are never results.
"""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np

from . import simulation_mechanism as sm, simulation_references as sr
from .rolling_evaluation import all_settings
from .simulation_calibrate import Real

SAA_SIZES = (1000, 2000, 4000)
SAA_SMALL_ONLY = 50  # S = 4,000 only up to 50 counties
SAA_STORMS = 12
SAA_SCORING = 50_000
SAA_REPLICATION = 1000  # a pilot-root key no pilot replication uses
SAA_SETTINGS = ("primary", "fleet_100pct")
CEILING_SHARE, LOSS_SHARE = 0.10, 0.0005
LARGE_ROSTER, SLOW_SECONDS = 100, 60.0


def pilot_storms(pilot_dir):
    """(roster, counties, setting, fleet) for every scored original storm in the pilot's rolling B0 replications."""
    found = {}
    for path in sorted(Path(pilot_dir).glob("runs/rolling/B0/*/storms.csv.gz")):
        with gzip.open(path, "rt", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("policy") not in ("EL*", "CV*") or row["setting"] not in SAA_SETTINGS:
                    continue
                key = (int(row["roster"]), row["setting"])
                found.setdefault(key, (int(row["counties"]), float(row["fleet"])))
    return found


def choose_storms(found, count=SAA_STORMS):
    """Rosters spanning the sizes seen in the pilot (both settings present), evenly spaced in size order."""
    rosters = sorted({roster for roster, setting in found if all((roster, s) in found for s in SAA_SETTINGS)},
                     key=lambda roster: (found[(roster, SAA_SETTINGS[0])][0], roster))
    picks = np.unique(np.round(np.linspace(0, len(rosters) - 1, min(count, len(rosters)))).astype(int))
    return [rosters[i] for i in picks]


def run_saa(pilot_dir, calibration_path):
    """CV* at S = 1,000, 2,000 and 4,000 (4,000 up to 50 counties) for 12 pilot storms at the 25% and 100% fleets,
    scored on 50,000 fresh true draws; S_ref per size band, and the residual SAA error."""
    real = Real()
    base = sm.Mechanism.from_dict(json.loads(Path(calibration_path).read_text())["base"])
    settings = {setting.name: setting for setting in all_settings()}
    found = pilot_storms(pilot_dir)
    rows = []
    for roster in choose_storms(found):
        counties = found[(roster, SAA_SETTINGS[0])][0]
        index = real.drivers.rows_of(roster)
        customers = real.drivers.customers[index]
        sizes = [s for s in SAA_SIZES if s < SAA_SIZES[-1] or counties <= SAA_SMALL_ONLY]

        def draws(stream, size):
            rng = sm.storm_rng(sm.PILOT_SEED, SAA_REPLICATION, stream, roster, 0)
            return sm.labels_from_fractions(sm.sample_storm(base, real.drivers, roster, size, rng), customers)

        planning = draws(sm.REFERENCE, sr.S_REF_EL)
        validation = draws(sm.VALIDATION, sr.VALIDATION_DRAWS)
        scoring = draws(sm.SCORING, SAA_SCORING)
        for name in SAA_SETTINGS:
            setting = settings[name]
            scale = 1.0 / setting.customers_per_crew
            fleet = found[(roster, name)][1]
            plans, seconds = {}, {}
            for size in sizes:
                began = time.perf_counter()
                result = sr.reference_plans(planning * scale, validation * scale, fleet, setting, size)
                seconds[size] = time.perf_counter() - began
                plans[size] = result["CV*"]
                el = result["EL*"]
            tails = {size: sr.equal_cvar(sr.losses(plan, scoring * scale, setting), sr.ALPHA)
                     for size, plan in plans.items()}
            tail_el = sr.equal_cvar(sr.losses(el, scoring * scale, setting), sr.ALPHA)
            best = min(min(tails.values()), tail_el)
            ceiling = tail_el - best
            threshold = max(CEILING_SHARE * ceiling, LOSS_SHARE * tail_el)
            rows.append({"roster": roster, "counties": counties, "setting": name, "fleet": fleet,
                         "cvar_el": tail_el, "best": best, "ceiling": ceiling, "threshold": threshold,
                         **{f"excess_{s}": tails[s] - best for s in sizes},
                         **{f"seconds_{s}": seconds[s] for s in sizes},
                         "passes": [s for s in sizes if tails[s] - best <= threshold]})
    return rows, s_ref_bands(rows)


def s_ref_bands(rows):
    """S_ref per size band (at most 40 counties; above), the smallest S at which every storm in the band passes;
    for rosters above 100 counties an S slower than 60 s per LP falls back to 2,000."""
    bands = {}
    for band, members in (("small", [r for r in rows if r["counties"] <= sr.S_REF_LIMIT]),
                          ("large", [r for r in rows if r["counties"] > sr.S_REF_LIMIT])):
        if not members:
            continue
        candidates = sorted({s for r in members for s in SAA_SIZES if f"excess_{s}" in r})
        chosen = next((s for s in candidates if all(s in r["passes"] for r in members if f"excess_{s}" in r)),
                      candidates[-1])
        slow = [r for r in members if r["counties"] > LARGE_ROSTER and r.get(f"seconds_{chosen}", 0) > SLOW_SECONDS]
        if slow and chosen > 2000:
            chosen = 2000
        residual = max(r.get(f"excess_{chosen}", float("nan")) / r["cvar_el"] for r in members)
        bands[band] = {"s_ref": int(chosen), "storms": len(members), "all_pass": all(chosen in r["passes"]
                                                                                   for r in members),
                       "largest_relative_excess": float(residual)}
    return bands


def project(pilot_dir):
    """Per-replication seconds from the pilot's runtime records, by layout and cell."""
    seconds = {}
    for path in sorted(Path(pilot_dir).glob("runs/*/*/*/runtime.json")):
        layout, cell = path.parts[-4], path.parts[-3]
        record = json.loads(path.read_text())
        total = record.get("seconds", {}).get("total") or sum(record.get("seconds", {}).values())
        seconds.setdefault((layout, cell), []).append(float(total))
    return {f"{layout}/{cell}": {"replications": len(v), "mean_seconds": float(np.mean(v)),
                                 "max_seconds": float(np.max(v))} for (layout, cell), v in seconds.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("saa", "project"))
    parser.add_argument("pilot_dir", type=Path)
    parser.add_argument("--calibration", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "simulation" / "calibration.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.task == "saa":
        rows, bands = run_saa(args.pilot_dir, args.calibration)
        payload = {"storms": rows, "bands": bands}
    else:
        payload = project(args.pilot_dir)
    text = json.dumps(payload, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
