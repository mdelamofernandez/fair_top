#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
all_instances.py — Baseline fairness audit over all 387 benchmark instances.

What it does
    Runs the unregulated PJS heuristic on every instance in data/, labels
    customers Urban (70 % closest to the start depot) or Rural (30 %
    farthest), and measures the reward-weighted service rate of each group
    and the disparity Delta = S_urban - S_rural. The routing algorithm lives
    in pjs_core.py; this script only calls it and measures.

Output
    results/<mode>/all_instances_results.txt   (one row per instance + summary)
    where <mode> is alpha_linesearch or fixed_alpha.

Usage (from the repository root)
    python3 all_instances.py --alpha-linesearch   # setting used in the theses
    python3 all_instances.py                      # fixed alpha = 0.7

    TFG_LINESEARCH=1 python3 all_instances.py is equivalent to the first form.
"""

import argparse
import math
import os

import pjs_core
from pjs_core import (DATA_DIR, assert_feasible, list_instances, pick_alpha_star,
                      read_instance, run_pjs, visited_ids)

OUTPUT_FILE = 'all_instances_results.txt'
RURAL_QUANTILE = 0.7


def run_instance(instance_name, data_folder=DATA_DIR, alpha=None):
    try:
        nodes, fleet_size, route_max_cost = read_instance(instance_name, data_folder)
    except Exception:
        return None

    # Per-instance line search (Panadero et al. 2020, Alg. 2, step 1)
    if pjs_core.LINESEARCH:
        alpha = pick_alpha_star(instance_name, data_folder)

    sol = run_pjs(nodes, fleet_size, route_max_cost, alpha=alpha)

    # Safety net: if this fires there is a bug in the heuristic.
    assert_feasible(sol, route_max_cost, tag=instance_name)

    start, finish = nodes[0], nodes[-1]
    customers = nodes[1:-1]

    # --- Urban/Rural labelling by distance to the start depot ---
    distances = sorted(
        ((n, math.hypot(n.x - start.x, n.y - start.y)) for n in customers),
        key=lambda t: t[1],
    )
    cutoff = int(len(distances) * RURAL_QUANTILE)
    for idx, (node, _d) in enumerate(distances):
        node.group = 'urban' if idx < cutoff else 'rural'

    visited = visited_ids(sol, finish.ID)

    stats = {g: {'total': 0.0, 'collected': 0.0, 'count': 0, 'visited': 0}
             for g in ('urban', 'rural')}
    for node in customers:
        s = stats[node.group]
        s['total'] += node.demand
        s['count'] += 1
        if node.ID in visited:
            s['collected'] += node.demand
            s['visited'] += 1

    def rate(g):
        s = stats[g]
        return s['collected'] / s['total'] if s['total'] > 0 else 0.0

    s_urban, s_rural = rate('urban'), rate('rural')

    return {
        'instance': instance_name,
        'nodes': len(customers),
        'fleet': fleet_size,
        'tmax': route_max_cost,
        'reward': sol.demand,
        'n_discarded': len(sol.discarded),
        'S_urban': s_urban,
        'S_rural': s_rural,
        'gap': s_urban - s_rural,
        'urban_visited': stats['urban']['visited'],
        'urban_total': stats['urban']['count'],
        'rural_visited': stats['rural']['visited'],
        'rural_total': stats['rural']['count'],
    }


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

        p(f"PJS HEURISTIC — BASELINE FAIRNESS AUDIT — {len(all_files)} instances")
        p(f"alpha: {pjs_core.alpha_description()} | "
          f"rural = top {100*(1-RURAL_QUANTILE):.0f}% by distance to D0")
        p("=" * 84)
        p(f"{'Instance':<12} {'N':>4} {'M':>3} {'Tmax':>7} {'Reward':>8} {'Disc':>5} "
          f"{'S_urban':>8} {'S_rural':>8} {'Gap':>7}  {'Rural vis.'}")
        p("-" * 84)

        results = []
        for name in all_files:
            r = run_instance(name, data_folder)
            if r is None:
                p(f"{name:<12}  ERROR loading instance")
                continue
            results.append(r)
            p(f"{r['instance']:<12} {r['nodes']:>4} {r['fleet']:>3} {r['tmax']:>7.1f} "
              f"{r['reward']:>8.1f} {r['n_discarded']:>5} {r['S_urban']:>8.3f} "
              f"{r['S_rural']:>8.3f} {r['gap']:>7.3f}  "
              f"{r['rural_visited']}/{r['rural_total']}")

        gaps = [r['gap'] for r in results]
        n = len(gaps)
        abs_gaps = sorted(abs(g) for g in gaps)
        sorted_gaps = sorted(gaps)

        def pct(k):
            return f"{k:>3d}  ({100*k/n:>5.1f}%)"

        p()
        p("=" * 84)
        p("SUMMARY STATISTICS")
        p("=" * 84)
        p(f"  Instances run:                     {n}")
        p(f"  Degenerate (reward = 0):           "
          f"{sum(1 for r in results if r['reward'] == 0)}")
        p()
        p("  -- DISPARITY MAGNITUDE |Delta|  (the parity constraint uses the absolute value) --")
        p(f"  Violating eps = 0.10 (|D| > 0.10): {pct(sum(1 for g in gaps if abs(g) > 0.10))}")
        p(f"  |Delta| > 0.15:                    {pct(sum(1 for g in gaps if abs(g) > 0.15))}")
        p(f"  |Delta| > 0.30:                    {pct(sum(1 for g in gaps if abs(g) > 0.30))}")
        p(f"  |Delta| <= 0.05 (balanced):        {pct(sum(1 for g in gaps if abs(g) <= 0.05))}")
        p(f"  Mean |Delta|:                      {sum(abs_gaps)/n:.4f}")
        p(f"  Median |Delta|:                    {abs_gaps[n//2]:.4f}")
        p(f"  Max |Delta|:                       {abs_gaps[-1]:.4f}")
        p()
        p("  -- DISPARITY DIRECTION (signed Delta) --")
        p(f"  Urban-favored  (D > +0.05):        {pct(sum(1 for g in gaps if g > 0.05))}")
        p(f"  Rural-favored  (D < -0.05):        {pct(sum(1 for g in gaps if g < -0.05))}")
        p(f"  Balanced       (|D| <= 0.05):      {pct(sum(1 for g in gaps if abs(g) <= 0.05))}")
        p(f"  Mean signed Delta:                 {sum(gaps)/n:+.4f}   <- signs cancel out; not meaningful alone")
        p(f"  Median signed Delta:               {sorted_gaps[n//2]:+.4f}")
        p(f"  Max (most Urban-favored):          {max(gaps):+.4f}")
        p(f"  Min (most Rural-favored):          {min(gaps):+.4f}")
        p()
        p(f"  Mean reward:                       {sum(r['reward'] for r in results)/n:.2f}")
        p("=" * 84)

    print(f"\nDone. Results saved to {output_path}")


if __name__ == '__main__':
    main()
