#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Recompute every result of the paper and check it against the published tables.

Runs the steps in dependency order into ``outputs/`` and compares each file
with its counterpart in ``tables/``, which is what the manuscript quotes.

    python verify_results.py            # run everything and compare
    python verify_results.py --list     # show the order without running
"""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
OUT = ROOT / "outputs"
TABLES = ROOT / "tables"
PAIRS = ROOT / "data" / "raw" / "mice_bullet_like_pairs.csv"

# Relative agreement required between a recomputed value and the published one.
# The manuscript quotes at most four significant figures.  Quadrature and
# least-squares stopping rules differ between releases of NumPy and SciPy, and
# the flattest direction of a fit (the scale radius of the main-clump component
# in run_baryon_reference.py) moves by up to 3e-5 between them.
TOLERANCE = 1e-4
# Values at the level of rounding error, such as a quadrature error of 1e-16 that
# one build returns as zero, are compared in absolute terms.
ABS_TOLERANCE = 1e-12

# (script, arguments, tables it writes)
STEPS = [
    ("hmg_deflection_derivation.py", [], []),
    ("run_mond_reproduction.py", [], ["mond_reproduction.csv"]),
    ("prediction_lensing_vs_dynamics.py", [], ["kids_fields.csv"]),
    ("run_hmg_w.py", [], ["hmg_w_measurement.csv"]),
    ("run_three_way.py", [], ["three_way_comparison.csv"]),
    ("run_a0eff.py", [], ["a0eff.csv"]),
    ("run_clean_apertures.py", [], ["clean_apertures.csv"]),
    ("run_predict_s.py", [], ["predict_s.csv"]),
    ("run_numerics_convergence.py", [], ["numerics_convergence.csv"]),
    ("run_baryon_reference.py", [], ["baryon_reference.csv"]),
    ("run_timing_calibration.py", [],
     ["timing_calibration_pairs.csv", "timing_calibration_bins.csv",
      "timing_calibration_summary.csv"]),
    ("run_timing_calibration.py", ["--sample", "wide"],
     ["timing_calibration_wide_pairs.csv", "timing_calibration_wide_bins.csv",
      "timing_calibration_wide_summary.csv"]),
    ("run_timing_calibration.py", ["--sample", "outside"],
     ["timing_calibration_outside_pairs.csv", "timing_calibration_outside_bins.csv",
      "timing_calibration_outside_summary.csv"]),
    ("run_tau_floor.py", [], ["tau_floor.csv", "tau_extrapolation.csv"]),
    ("run_collision_velocity.py", [],
     ["collision_velocity.csv", "impact_parameter.csv", "systematic_spans.csv",
      "subclump_variants.csv", "cosmic_threshold.csv", "requirement_by_ratio.csv"]),
    ("run_vicinity_sensitivity.py", [], ["vicinity_sensitivity.csv"]),
    ("run_orbit_sensitivity.py", [], ["orbit_sensitivity.csv"]),
    ("run_phantom_3d.py", [], ["phantom_3d.csv", "phantom_3d_budgets.csv"]),
    ("run_pair_abundance.py",
     ["--pairs", str(PAIRS), "--out-prefix", str(OUT / "pair_abundance")],
     ["pair_abundance_pairs.csv", "pair_abundance_bins.csv", "pair_abundance_summary.csv"]),
    ("run_carry_field.py", [], ["carry_field.csv"]),
    ("make_figures.py", [], []),
]


def compare(name: str) -> tuple[bool, str]:
    """Largest relative difference between the recomputed table and the published one."""
    produced, published = OUT / name, TABLES / name
    if not produced.exists():
        return False, "not produced"
    if not published.exists():
        return False, "not published"
    with open(produced, encoding="utf-8") as fh:
        a = list(csv.reader(fh))
    with open(published, encoding="utf-8") as fh:
        b = list(csv.reader(fh))
    if len(a) != len(b):
        return False, f"{len(b)} rows published, {len(a)} produced"
    worst = 0.0
    for ra, rb in zip(a, b):
        for x, y in zip(ra, rb):
            if x == y:
                continue
            try:
                fx, fy = float(x), float(y)
            except ValueError:
                return False, f"{x!r} against {y!r}"
            if math.isnan(fx) and math.isnan(fy):
                continue
            if abs(fx - fy) <= ABS_TOLERANCE:
                continue
            worst = max(worst, abs(fx - fy) / max(abs(fx), abs(fy), 1e-30))
    return worst <= TOLERANCE, f"largest relative difference {worst:.1e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the order and stop")
    args = ap.parse_args()

    if args.list:
        for i, (script, extra, tables) in enumerate(STEPS, start=1):
            print(f"{i:>3}  {script} {' '.join(extra)}")
            for t in tables:
                print(f"     -> tables/{t}")
        return 0

    OUT.mkdir(exist_ok=True)
    failures = []
    for script, extra, tables in STEPS:
        print(f"[run] {script}", flush=True)
        done = subprocess.run([sys.executable, script, *extra], cwd=SCRIPTS,
                              capture_output=True, text=True)
        if done.returncode != 0:
            last = done.stderr.strip().splitlines()[-1:] or ["failed"]
            failures.append((script, last[0]))
            print(f"      failed: {last[0]}")
            continue
        for name in tables:
            ok, detail = compare(name)
            print(f"      tables/{name}: {'matches' if ok else 'DIFFERS'} ({detail})")
            if not ok:
                failures.append((name, detail))

    print()
    if failures:
        print(f"{len(failures)} check(s) did not pass:")
        for what, detail in failures:
            print(f"  {what}: {detail}")
        return 1
    print("every published table was reproduced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
