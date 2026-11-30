#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
static_baseline.py — Control experiment: dynamic vs. static bounty at
matched reward cost.

What it does
    Compares two ways of spending the same bounty budget:

      (A) DYNAMIC — the Regulator-Oracle loop: lambda_g grows iteratively
                    with each group's shortfall.
      (B) STATIC  — a single fixed lambda for the under-served group,
                    applied once without iterating (the same loop with the
                    feedback switched off).

    For a fair comparison the static lambda is CALIBRATED (geometric sweep)
    to spend approximately the same reward as the dynamic loop on that
    instance, so the two are compared on the fairness each one buys at
    equal cost.

    This script always uses the fixed alpha of pjs_core (0.7 by default);
    it does not implement the alpha line search.

Output
    results/fixed_alpha/static_baseline_results.txt

Usage (from the repository root)
    python3 static_baseline.py
"""

import argparse
import math
import os
import statistics

import pjs_core
from pjs_core import DATA_DIR, list_instances, read_instance, run_pjs, visited_ids

EPSILON = 0.10
STEP_SIZE = 10.0
MAX_ITER = 50
RURAL_QUANTILE = 0.7
OUTPUT_FILE = 'static_baseline_results.txt'


def assign_groups(nodes):
    start = nodes[0]
    customers = nodes[1:-1]
    dists = sorted(((nd, math.hypot(nd.x - start.x, nd.y - start.y))
                    for nd in customers), key=lambda t: t[1])
    cutoff = int(len(dists) * RURAL_QUANTILE)
    for idx, (nd, _d) in enumerate(dists):
        nd.group = 'urban' if idx < cutoff else 'rural'
    return customers


def rates(sol, customers, finish_id):
    vis = visited_ids(sol, finish_id)
    st = {g: [0.0, 0.0] for g in ('urban', 'rural')}
    for nd in customers:
        st[nd.group][0] += nd.demand
        if nd.ID in vis:
            st[nd.group][1] += nd.demand
    return tuple(st[g][1] / st[g][0] if st[g][0] > 0 else 0.0
                 for g in ('urban', 'rural'))


def run_dynamic(name, data_folder):
    """Regulator-Oracle loop. Returns (best gap, cost %, baseline reward)."""
    nodes, fleet_size, tmax = read_instance(name, data_folder)
    customers = assign_groups(nodes)
    fid = nodes[-1].ID
    lambdas = {'urban': 0.0, 'rural': 0.0}
    best = None
    r0 = None
    for t in range(MAX_ITER):
        rw = {nd.ID: nd.demand + lambdas[nd.group] for nd in customers}
        sol = run_pjs(nodes, fleet_size, tmax, rewards=rw)
        s_urban, s_rural = rates(sol, customers, fid)
        if r0 is None:
            r0 = sol.demand
        gap = s_urban - s_rural
        if best is None or abs(gap) < abs(best[0]):
            best = (gap, sol.demand)
        if abs(gap) <= EPSILON:
            break
        hi = max(s_urban, s_rural)
        for g, rt in (('urban', s_urban), ('rural', s_rural)):
            if hi - rt > EPSILON:
                lambdas[g] += STEP_SIZE * (hi - rt)
    cost = 100 * (r0 - best[1]) / r0 if r0 > 0 else 0.0
    return best[0], cost, r0


def run_static(name, data_folder, target_cost, r0):
    """A single fixed lambda on the under-served group, calibrated by search
    to spend ~target_cost. Returns (final gap, cost %)."""
    nodes, fleet_size, tmax = read_instance(name, data_folder)
    customers = assign_groups(nodes)
    fid = nodes[-1].ID

    # under-served group at baseline
    sol0 = run_pjs(nodes, fleet_size, tmax)
    s_urban, s_rural = rates(sol0, customers, fid)
    worse = 'rural' if s_urban >= s_rural else 'urban'

    # find the lambda whose cost is closest to the target (geometric sweep)
    best_gap, best_cost, best_diff = s_urban - s_rural, 0.0, 1e9
    lam = 1.0
    for _ in range(60):
        rw = {nd.ID: nd.demand + (lam if nd.group == worse else 0.0)
              for nd in customers}
        nodes2, fleet_size2, tmax2 = read_instance(name, data_folder)
        c2 = assign_groups(nodes2)
        # re-label and apply the same reward dict by ID
        rw2 = {nd.ID: nd.demand + (lam if nd.group == worse else 0.0)
               for nd in c2}
        sol = run_pjs(nodes2, fleet_size2, tmax2, rewards=rw2)
        g1, g0 = rates(sol, c2, nodes2[-1].ID)
        cost = 100 * (r0 - sol.demand) / r0 if r0 > 0 else 0.0
        if abs(cost - target_cost) < best_diff:
            best_diff = abs(cost - target_cost)
            best_gap, best_cost = g1 - g0, cost
        lam *= 1.3          # geometric increase
        if cost > target_cost + 5:   # already past the target cost
            break
    return best_gap, best_cost


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter
                            ).parse_args()

    data_folder = DATA_DIR
    all_files = list_instances(data_folder)
    output_path = os.path.join(pjs_core.results_dir('fixed_alpha'), OUTPUT_FILE)

    with open(output_path, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("STATIC vs DYNAMIC BOUNTY — matched reward cost")
        p(f"eps = {EPSILON} | step = {STEP_SIZE} | max_iter = {MAX_ITER} | "
          f"alpha: fixed alpha = {pjs_core.DEFAULT_ALPHA}")
        p("=" * 78)
        p(f"{'Instance':<12}{'|gap| dyn':>10}{'|gap| stat':>11}"
          f"{'cost dyn':>10}{'cost stat':>11}{'winner':>10}")
        p("-" * 78)

        dyn_gaps, stat_gaps = [], []
        dyn_wins = stat_wins = ties = 0
        n = 0

        for name in all_files:
            gd, cd, r0 = run_dynamic(name, data_folder)
            if r0 == 0:
                continue
            n += 1
            gs, cs = run_static(name, data_folder, cd, r0)
            dyn_gaps.append(abs(gd))
            stat_gaps.append(abs(gs))
            if abs(gd) < abs(gs) - 0.005:
                w = "DYNAMIC"
                dyn_wins += 1
            elif abs(gs) < abs(gd) - 0.005:
                w = "static"
                stat_wins += 1
            else:
                w = "tie"
                ties += 1
            p(f"{name:<12}{abs(gd):>10.3f}{abs(gs):>11.3f}"
              f"{cd:>9.1f}%{cs:>10.1f}%{w:>10}")

        p("-" * 78)
        p(f"\n  Non-degenerate instances: {n}")
        p(f"  Mean |gap| — DYNAMIC: {statistics.mean(dyn_gaps):.4f}")
        p(f"  Mean |gap| — static:  {statistics.mean(stat_gaps):.4f}")
        p(f"  Dynamic strictly better: {dyn_wins}  ({100*dyn_wins/n:.1f}%)")
        p(f"  Static strictly better:  {stat_wins}  ({100*stat_wins/n:.1f}%)")
        p(f"  Ties:                    {ties}  ({100*ties/n:.1f}%)")
        p("=" * 78)

    print(f"\nDone. Results saved to {output_path}")


if __name__ == '__main__':
    main()
