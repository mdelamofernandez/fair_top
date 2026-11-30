#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regulator_subgroups.py — Four-way subgroup regulator and fairness-
gerrymandering detection.

What it does
    Crosses the Urban/Rural zone with a synthetic income attribute to form
    four subgroups: urban_nonpoor, urban_poor, rural_nonpoor, rural_poor.
    Income is assigned per instance with its own random.Random(seed) stream
    (Rural nodes are Poor with probability 0.6, Urban nodes with 0.3), so
    the assignment does not depend on the order in which instances are run.

    The dual update acts on the four subgroups simultaneously. The
    question: does closing the coarse Urban/Rural gap leave Rural-Poor
    under-served relative to the other subgroups? That would be empirical
    evidence of fairness gerrymandering (Kearns et al. 2018) in routing.

    An instance is flagged as gerrymandered when the coarse Urban/Rural gap
    is within epsilon but Urban-NonPoor vs Rural-Poor still differ by more
    than 0.15. The reported iterate is the last one. With
    --alpha-linesearch, alpha is re-selected by line search at every
    iteration (see pjs_core.run_pjs_from_modified).

Output
    results/<mode>/regulator_subgroups_results.txt
        per-instance trajectories, a one-row-per-instance table and a
        summary (used by cross_audit.py and the plot_* scripts).

Usage (from the repository root)
    python3 regulator_subgroups.py --alpha-linesearch   # setting used in the theses
    python3 regulator_subgroups.py                      # fixed alpha = 0.7
    python3 regulator_subgroups.py --seed 1             # other income seed
"""

import argparse
import math
import os
import random

import pjs_core
from pjs_core import DATA_DIR, list_instances, read_instance
from pjs_core import run_pjs_from_modified as run_pjs

# Seed of the synthetic income attribute (one stream per instance).
SEED = int(os.environ.get('TFG_SEED', 42))

OUTPUT_FILE = 'regulator_subgroups_results.txt'

SUBGROUPS = ['urban_nonpoor', 'urban_poor', 'rural_nonpoor', 'rural_poor']


# ── Service rate computation (four subgroups) ─────────────────

def compute_service_rates(sol, customers, finish_id):
    """
    Compute true service rates for all four subgroups using real rewards.
    Returns (dict subgroup -> service_rate, per-subgroup stats).
    """
    visited = set()
    for route in sol.routes:
        for edge in route.edges:
            if edge.end.ID != finish_id:
                visited.add(edge.end.ID)

    stats = {sg: {'total': 0.0, 'collected': 0.0} for sg in SUBGROUPS}

    for node in customers:
        sg = node.subgroup
        stats[sg]['total'] += node.demand
        if node.ID in visited:
            stats[sg]['collected'] += node.demand

    rates = {}
    for sg in SUBGROUPS:
        t = stats[sg]['total']
        rates[sg] = stats[sg]['collected'] / t if t > 0 else 0.0

    return rates, stats


# ── Ethical TOP with four-way subgroup regulator ──────────────

def ethical_top_subgroups(instance_name, data_folder=DATA_DIR, seed=None,
                          epsilon=0.10, step_size=10.0,
                          max_iter=50, out=None):
    seed = SEED if seed is None else seed

    def p(s=''):
        print(s)
        if out:
            out.write(s + '\n')

    nodes, fleet_size, route_max_cost = read_instance(instance_name, data_folder)

    start = nodes[0]
    finish = nodes[-1]
    customers = nodes[1:-1]

    # ── Group assignment: Urban/Rural by distance ──────────────
    distances = [(n, math.sqrt((n.x - start.x)**2 + (n.y - start.y)**2))
                 for n in customers]
    distances.sort(key=lambda x: x[1])
    cutoff = int(len(distances) * 0.7)

    # Independent random stream per instance: the income attribute does not
    # depend on the order in which files are run, and seeds can be swept.
    rng = random.Random(seed)

    for idx, (node, _) in enumerate(distances):
        node.group = 'urban' if idx < cutoff else 'rural'
        # Income: Rural nodes have a 60% chance of being Poor,
        #         Urban nodes a 30% chance.
        node.income = 'poor' if rng.random() < \
                      (0.6 if node.group == 'rural' else 0.3) else 'nonpoor'
        node.subgroup = f"{node.group}_{node.income}"

    # Count nodes per subgroup for reporting
    sg_counts = {sg: sum(1 for n in customers if n.subgroup == sg)
                 for sg in SUBGROUPS}

    # ── Initialise dual variables and modified demands ─────────
    lambdas = {sg: 0.0 for sg in SUBGROUPS}
    for node in customers:
        node.modified_demand = node.demand

    history = []

    p(f"\n{'='*65}")
    p(f"  ETHICAL TOP (4-subgroup) -- {instance_name}")
    p(f"  eps={epsilon} | step={step_size} | "
      f"urban_np={sg_counts['urban_nonpoor']} "
      f"urban_p={sg_counts['urban_poor']} "
      f"rural_np={sg_counts['rural_nonpoor']} "
      f"rural_p={sg_counts['rural_poor']}")
    p(f"{'='*65}")
    p(f"{'Iter':>4} {'S_unp':>7} {'S_up':>7} {'S_rnp':>7} {'S_rp':>7} "
      f"{'MaxGap':>8} {'Reward':>8}")
    p(f"{'-'*65}")

    for t in range(max_iter):

        sol = run_pjs(nodes, fleet_size, route_max_cost)
        rates, stats = compute_service_rates(sol, customers, finish.ID)
        true_reward = sol.demand

        best_rate = max(rates.values()) if rates else 0.0
        # Max gap: worst shortfall of any subgroup vs the best-served one
        max_gap = max(best_rate - rates[sg] for sg in SUBGROUPS)

        # Also track the coarse Urban/Rural gap for comparison
        urban_rate = (
            (stats['urban_nonpoor']['collected'] + stats['urban_poor']['collected']) /
            max((stats['urban_nonpoor']['total'] + stats['urban_poor']['total']), 1e-9)
        )
        rural_rate = (
            (stats['rural_nonpoor']['collected'] + stats['rural_poor']['collected']) /
            max((stats['rural_nonpoor']['total'] + stats['rural_poor']['total']), 1e-9)
        )
        coarse_gap = urban_rate - rural_rate

        entry = {
            'iter': t,
            'rates': dict(rates),
            'max_gap': max_gap,
            'coarse_gap': coarse_gap,
            'reward': true_reward,
            'lambdas': dict(lambdas),
        }
        history.append(entry)

        p(f"{t:>4} "
          f"{rates['urban_nonpoor']:>7.3f} "
          f"{rates['urban_poor']:>7.3f} "
          f"{rates['rural_nonpoor']:>7.3f} "
          f"{rates['rural_poor']:>7.3f} "
          f"{max_gap:>8.3f} "
          f"{true_reward:>8.1f}")

        # Convergence: all subgroups within epsilon of the best-served one
        if max_gap <= epsilon:
            p(f"\n  Converged at iteration {t} — all subgroup gaps within eps={epsilon}")
            break

        # Dual update: boost every subgroup below the best
        best_sg = max(rates, key=rates.get)
        for sg in SUBGROUPS:
            shortfall = rates[best_sg] - rates[sg]
            if shortfall > epsilon:
                lambdas[sg] += step_size * shortfall

        # Update modified demands
        for node in customers:
            node.modified_demand = node.demand + lambdas[node.subgroup]

    else:
        p(f"\n  Max iterations ({max_iter}) reached without convergence")

    # ── Results summary ────────────────────────────────────────
    init = history[0]
    final = history[-1]

    p(f"\n{'='*65}")
    p(f"  RESULTS SUMMARY — {instance_name}")
    p(f"{'='*65}")
    p(f"  {'Subgroup':<20} {'S_baseline':>11} {'S_final':>9} {'Change':>8}")
    p(f"  {'-'*50}")
    for sg in SUBGROUPS:
        s0 = init['rates'][sg]
        sf = final['rates'][sg]
        p(f"  {sg:<20} {s0:>11.3f} {sf:>9.3f} {sf-s0:>+8.3f}")
    p(f"  {'-'*50}")
    p(f"  Max gap baseline:  {init['max_gap']:>7.4f}")
    p(f"  Max gap final:     {final['max_gap']:>7.4f}")
    p(f"  Gap reduction:     {init['max_gap']-final['max_gap']:>+7.4f}")
    p(f"  Coarse Urban-Rural gap (baseline): {init['coarse_gap']:>+.4f}")
    p(f"  Coarse Urban-Rural gap (final):    {final['coarse_gap']:>+.4f}")
    p(f"  Reward baseline:   {init['reward']:>8.1f}")
    p(f"  Reward final:      {final['reward']:>8.1f}")
    rew_cost = init['reward'] - final['reward']
    rew_pct = 100 * rew_cost / init['reward'] if init['reward'] > 0 else 0
    p(f"  Reward cost:       {rew_cost:>8.1f}  ({rew_pct:.1f}%)")
    p(f"{'='*65}")

    return history


# ── Run ALL instances ──────────────────────────────────────────

def main():
    global SEED
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pjs_core.add_alpha_arguments(parser)
    parser.add_argument('--seed', type=int, default=None,
                        help=f'seed of the income attribute (default {SEED}; '
                             f'equivalent to TFG_SEED)')
    args = parser.parse_args()
    pjs_core.configure_alpha(args)
    if args.seed is not None:
        SEED = args.seed

    data_folder = DATA_DIR
    all_files = list_instances(data_folder)
    output_path = os.path.join(pjs_core.results_dir(), OUTPUT_FILE)

    with open(output_path, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p(f"ETHICAL TOP — FOUR-WAY SUBGROUP REGULATOR — {len(all_files)} instances")
        p(f"income seed per-instance | epsilon=0.10 | step=10.0 | max_iter=50")
        p(f"income seed = {SEED} | alpha: {pjs_core.alpha_description()}")
        p(f"Subgroups: {SUBGROUPS}")
        p()

        # Summary header
        p(f"{'Instance':<12} {'Gap0':>7} {'GapF':>7} {'DeltaGap':>9} "
          f"{'UNP0':>6} {'UP0':>6} {'RNP0':>6} {'RP0':>6} "
          f"{'UNPF':>6} {'UPF':>6} {'RNPF':>6} {'RPF':>6} "
          f"{'Rew0':>7} {'RewF':>7} {'Status'}")
        p("-" * 110)

        all_results = []
        for name in all_files:
            try:
                h = ethical_top_subgroups(
                    name, data_folder=data_folder,
                    epsilon=0.10, step_size=10.0,
                    max_iter=50, out=out)

                if h:
                    i0, i_f = h[0], h[-1]
                    gap_red = i0['max_gap'] - i_f['max_gap']
                    rew_pct = (100 * (i0['reward'] - i_f['reward']) / i0['reward']
                               if i0['reward'] > 0 else 0)
                    converged = i_f['max_gap'] <= 0.10
                    status = 'CONVERGED' if converged else 'MAX_ITER'

                    all_results.append({
                        'instance': name,
                        'gap0': i0['max_gap'],
                        'gapF': i_f['max_gap'],
                        'gap_red': gap_red,
                        'rates0': i0['rates'],
                        'ratesF': i_f['rates'],
                        'coarse0': i0['coarse_gap'],
                        'coarseF': i_f['coarse_gap'],
                        'rew0': i0['reward'],
                        'rewF': i_f['reward'],
                        'rew_pct': rew_pct,
                        'converged': converged,
                    })

                    r0 = i0['rates']
                    r_f = i_f['rates']
                    p(f"{name:<12} "
                      f"{i0['max_gap']:>7.3f} {i_f['max_gap']:>7.3f} "
                      f"{gap_red:>9.3f} "
                      f"{r0['urban_nonpoor']:>6.3f} {r0['urban_poor']:>6.3f} "
                      f"{r0['rural_nonpoor']:>6.3f} {r0['rural_poor']:>6.3f} "
                      f"{r_f['urban_nonpoor']:>6.3f} {r_f['urban_poor']:>6.3f} "
                      f"{r_f['rural_nonpoor']:>6.3f} {r_f['rural_poor']:>6.3f} "
                      f"{i0['reward']:>7.1f} {i_f['reward']:>7.1f}  {status}")

            except Exception as e:
                p(f"{name:<12} ERROR: {e}")

        # ── Overall summary ────────────────────────────────────────
        n = len(all_results)
        if n == 0:
            p("No results.")
        else:
            converged_n = sum(1 for r in all_results if r['converged'])
            improved_n = sum(1 for r in all_results if r['gap_red'] > 0.01)
            unchanged_n = sum(1 for r in all_results if abs(r['gap_red']) <= 0.01)
            worsened_n = sum(1 for r in all_results if r['gap_red'] < -0.01)

            # Gerrymandering detection:
            # instances where the coarse Urban/Rural gap closes (|coarseF| <= 0.10)
            # but Rural-Poor is still badly under-served relative to Urban-NonPoor.
            gerrymander_threshold = 0.15
            gerrymander_n = sum(
                1 for r in all_results
                if abs(r['coarseF']) <= 0.10
                and (r['ratesF']['urban_nonpoor'] - r['ratesF']['rural_poor'])
                    > gerrymander_threshold
            )

            p()
            p("=" * 70)
            p("OVERALL SUMMARY — FOUR-WAY SUBGROUP AUDIT")
            p("=" * 70)
            p(f"  Instances run:                    {n}")
            p(f"  Converged (max_gap <= 0.10):      {converged_n}  "
              f"({100*converged_n/n:.1f}%)")
            p(f"  Gap improved (>0.01):             {improved_n}  "
              f"({100*improved_n/n:.1f}%)")
            p(f"  Gap unchanged:                    {unchanged_n}  "
              f"({100*unchanged_n/n:.1f}%)")
            p(f"  Gap worsened:                     {worsened_n}  "
              f"({100*worsened_n/n:.1f}%)")

            gap_reds = [r['gap_red'] for r in all_results if r['gap_red'] > 0.01]
            if gap_reds:
                p(f"  Mean gap reduction (improved):    {sum(gap_reds)/len(gap_reds):.4f}")
                p(f"  Max gap reduction:                {max(gap_reds):.4f}")

            rew_pcts = [r['rew_pct'] for r in all_results]
            p(f"  Mean reward cost (%):             {sum(rew_pcts)/len(rew_pcts):.2f}%")

            p()
            p(f"  GERRYMANDERING ANALYSIS")
            p(f"  (coarse Urban/Rural gap <= 0.10 BUT")
            p(f"   Urban-NonPoor vs Rural-Poor gap > {gerrymander_threshold})")
            p(f"  Instances with gerrymandering:    {gerrymander_n}  "
              f"({100*gerrymander_n/n:.1f}%)")

            # Baseline subgroup rates averaged across all instances
            p()
            p(f"  AVERAGE BASELINE SERVICE RATES BY SUBGROUP")
            for sg in SUBGROUPS:
                avg = sum(r['rates0'][sg] for r in all_results) / n
                p(f"    {sg:<20}: {avg:.4f}")

            p()
            p(f"  AVERAGE FINAL SERVICE RATES BY SUBGROUP")
            for sg in SUBGROUPS:
                avg = sum(r['ratesF'][sg] for r in all_results) / n
                p(f"    {sg:<20}: {avg:.4f}")

            p("=" * 70)

    print(f"\nDone. Results saved to {output_path}")


if __name__ == '__main__':
    main()
