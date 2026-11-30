#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
alpha_line_search.py — Line search of the savings parameter alpha on the
unregulated baseline.

What it does
    Panadero et al. (2021), Section 4, do not prescribe a single value of
    alpha: it is tuned empirically and depends on how heterogeneous the
    rewards are ("alpha is set close to zero in problems with high
    heterogeneity rewards and one in problems with homogeneous customer
    rewards"). This script performs that tuning: it sweeps alpha over
    {0.1, ..., 0.9} on every instance and reports, per instance, the alpha
    that maximises the baseline PJS reward, how often each alpha wins, and
    how much the per-instance choice gains over the fixed default 0.7.

    It is independent of the --alpha-linesearch mode: the sweep is always
    performed.

Output
    results/alpha_line_search_results.txt

Usage (from the repository root)
    python3 alpha_line_search.py
"""

import argparse
import os
import statistics
from collections import Counter

import pjs_core
from pjs_core import DATA_DIR, list_instances, read_instance, run_pjs

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
OUTPUT_FILE = 'alpha_line_search_results.txt'


def best_alpha_for(instance_name, data_folder=DATA_DIR):
    """Return (reward_per_alpha, alpha*, reward*), or None if degenerate."""
    rewards = {}
    for a in ALPHAS:
        nodes, fleet_size, tmax = read_instance(instance_name, data_folder)
        sol = run_pjs(nodes, fleet_size, tmax, alpha=a)
        rewards[a] = sol.demand
    best_r = max(rewards.values())
    if best_r == 0:
        return None
    # alpha* = smallest alpha reaching the maximum (stable tie-break)
    best_a = min(a for a in ALPHAS if abs(rewards[a] - best_r) < 1e-9)
    return rewards, best_a, best_r


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter
                            ).parse_args()

    data_folder = DATA_DIR
    all_files = list_instances(data_folder)
    os.makedirs(pjs_core.RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(pjs_core.RESULTS_DIR, OUTPUT_FILE)

    with open(output_path, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("ALPHA LINE SEARCH — baseline PJS reward per instance")
        p(f"alphas = {ALPHAS}")
        p("=" * 90)
        p(f"{'Instance':<12}" + "".join(f"a={a:<4}" for a in ALPHAS)
          + f"{'a*':>5}{'R*':>8}{'R(0.7)':>8}{'gain%':>7}")
        p("-" * 90)

        best_counter = Counter()
        gains = []          # gain of alpha* over 0.7, per instance
        n = 0
        vs_07_wins = 0

        for name in all_files:
            res = best_alpha_for(name, data_folder)
            if res is None:
                continue
            rewards, best_a, best_r = res
            n += 1
            best_counter[best_a] += 1
            r07 = rewards[0.7]
            gain = 100 * (best_r - r07) / r07 if r07 > 0 else 0.0
            gains.append(gain)
            if best_r > r07 + 1e-9:
                vs_07_wins += 1
            row = "".join(f"{rewards[a]:<6.0f}" for a in ALPHAS)
            p(f"{name:<12}{row}{best_a:>5.1f}{best_r:>8.0f}{r07:>8.0f}{gain:>6.1f}%")

        p("-" * 90)
        p(f"\nInstances (non-degenerate): {n}")
        p()
        p("  -- Distribution of the reward-maximising alpha --")
        for a in ALPHAS:
            c = best_counter[a]
            bar = "#" * int(40 * c / n) if n else ""
            star = "  <- default fixed value" if abs(a - 0.7) < 1e-9 else ""
            p(f"    alpha = {a}:  {c:>4}  ({100*c/n:>5.1f}%)  {bar}{star}")
        p()
        p("  -- alpha = 0.7 vs per-instance best --")
        p(f"    Instances where some alpha beats 0.7:  {vs_07_wins}  "
          f"({100*vs_07_wins/n:.1f}%)")
        p(f"    Mean reward gain of best over 0.7:     {statistics.mean(gains):.2f}%")
        p(f"    Max reward gain:                       {max(gains):.2f}%")
        p(f"    Median gain:                           {statistics.median(gains):.2f}%")
        p()
        # which single alpha is best ON AVERAGE (if one had to be fixed)
        p("  -- If a single alpha had to be fixed for the whole benchmark --")
        # recompute the total reward per alpha (to pick the global best)
        sums = {a: 0.0 for a in ALPHAS}
        cnt = 0
        for name in all_files:
            res = best_alpha_for(name, data_folder)
            if res is None:
                continue
            rewards, _, _ = res
            cnt += 1
            for a in ALPHAS:
                sums[a] += rewards[a]
        best_global = max(sums, key=sums.get)
        for a in ALPHAS:
            star = "  <- best global" if a == best_global else ""
            s07 = "  (default value)" if abs(a - 0.7) < 1e-9 else ""
            p(f"    alpha = {a}:  total reward {sums[a]:>10.0f}{star}{s07}")
        p()
        p(f"  Best single alpha for this benchmark: {best_global}")
        p("=" * 90)

    print(f"\nDone. Results saved to {output_path}")


if __name__ == '__main__':
    main()
