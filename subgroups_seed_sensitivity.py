#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
subgroups_seed_sensitivity.py — Sensitivity of the gerrymandering count to
the seed of the synthetic income attribute.

What it does
    Re-runs the four-way subgroup regulator (regulator_subgroups.py) on all
    instances with several income seeds and reports the mean, standard
    deviation and range of the number of gerrymandered instances (coarse
    Urban/Rural gap within epsilon, but Urban-NonPoor vs Rural-Poor gap
    above 0.15). This turns a single count into an interval.

Output
    results/<mode>/subgroups_seed_sensitivity_results.txt
    (per-instance trajectories are also printed to stdout)

Usage (from the repository root)
    python3 subgroups_seed_sensitivity.py --alpha-linesearch   # setting used in the theses
    python3 subgroups_seed_sensitivity.py                      # fixed alpha = 0.7
    (runs seeds 42, 1, 2, 3, 4 over the 387 instances)
"""

import argparse
import os
import statistics

import pjs_core
import regulator_subgroups
from pjs_core import DATA_DIR, list_instances

SEEDS = [42, 1, 2, 3, 4]
GERRYMANDER_THRESHOLD = 0.15
EPSILON = 0.10
OUTPUT_FILE = 'subgroups_seed_sensitivity_results.txt'


def run_one_seed(seed, all_files, data_folder=DATA_DIR):
    """Run the four-subgroup audit with one seed and return the counts."""
    results = []
    for name in all_files:
        try:
            h = regulator_subgroups.ethical_top_subgroups(
                name, data_folder=data_folder, seed=seed)
        except Exception:
            continue
        if not h:
            continue
        i0, i_f = h[0], h[-1]
        # skip degenerate instances (zero baseline reward)
        if i0.get('reward', 0) == 0:
            continue
        results.append({
            'coarseF': i_f['coarse_gap'],
            'ratesF': i_f['rates'],
            'converged': abs(i_f['max_gap']) <= EPSILON if 'max_gap' in i_f
                         else abs(i_f['coarse_gap']) <= EPSILON,
        })

    n = len(results)
    gerry = sum(
        1 for r in results
        if abs(r['coarseF']) <= EPSILON
        and (r['ratesF']['urban_nonpoor'] - r['ratesF']['rural_poor'])
            > GERRYMANDER_THRESHOLD
    )
    return {'n': n, 'gerry': gerry, 'pct': 100 * gerry / n if n else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pjs_core.add_alpha_arguments(parser)
    pjs_core.configure_alpha(parser.parse_args())

    data_folder = DATA_DIR
    all_files = list_instances(data_folder)
    output_path = os.path.join(pjs_core.results_dir(), OUTPUT_FILE)

    with open(output_path, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("MULTI-SEED GERRYMANDERING SENSITIVITY")
        p(f"seeds = {SEEDS} | eps = {EPSILON} | gerrymander threshold = {GERRYMANDER_THRESHOLD}")
        p(f"alpha: {pjs_core.alpha_description()}")
        p("=" * 60)
        p(f"{'Seed':>6} {'Instances':>10} {'Gerrymander':>12} {'%':>7}")
        p("-" * 60)

        counts, pcts = [], []
        for s in SEEDS:
            r = run_one_seed(s, all_files, data_folder)
            counts.append(r['gerry'])
            pcts.append(r['pct'])
            p(f"{s:>6} {r['n']:>10} {r['gerry']:>12} {r['pct']:>6.1f}%")

        p("-" * 60)
        p(f"  Gerrymandering count across {len(SEEDS)} seeds:")
        p(f"    mean:   {statistics.mean(counts):.1f}")
        if len(counts) > 1:
            p(f"    stdev:  {statistics.stdev(counts):.1f}")
        p(f"    range:  [{min(counts)}, {max(counts)}]")
        p(f"    as %:   mean {statistics.mean(pcts):.1f}%, "
          f"range [{min(pcts):.1f}%, {max(pcts):.1f}%]")
        p("=" * 60)

    print(f"\nDone. Results saved to {output_path}")


if __name__ == '__main__':
    main()
