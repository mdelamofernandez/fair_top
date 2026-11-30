#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regulator_coverage.py — Regulator with a coverage-based service rate
(separating utility from need).

What it does
    Same two-group Regulator-Oracle loop as regulator.py, but the fairness
    audit uses COVERAGE instead of the reward-weighted service rate:

      Reward-weighted (regulator.py):
          S_g = sum(p_i * y_i for i in g) / sum(p_i for i in g)
          A Rural node with p_i = 100 counts 50x more than one with p_i = 2,
          so low-reward Rural nodes are under-weighted in both the metric
          and the dual update.

      Coverage (this script, n_i = 1 for every node):
          C_g = nodes visited in g / nodes in g
          Every node counts equally regardless of its reward, so the
          regulator responds to whether the group is reached, not to how
          much reward it contributes.

    PJS still routes on the modified rewards p'_i = p_i + lambda_g (utility);
    the audit uses coverage (need). Because the same bounty is added to
    every node of a group, it lifts low-reward nodes proportionally more
    (p_i = 2 -> 52 is a 26x increase; p_i = 100 -> 150 is 1.5x).

    The loop runs until |C_urban - C_rural| <= epsilon or max_iter; the
    reported iterate is the last one. With --alpha-linesearch, alpha is
    re-selected by line search at every iteration (see
    pjs_core.run_pjs_from_modified).

Output
    results/<mode>/regulator_coverage_results.txt
        per-instance trajectories, a one-row-per-instance table (coverage
        AND reward-weighted gaps) and a summary.

Usage (from the repository root)
    python3 regulator_coverage.py --alpha-linesearch   # setting used in the theses
    python3 regulator_coverage.py                      # fixed alpha = 0.7
"""

import argparse
import math
import os

import pjs_core
from pjs_core import DATA_DIR, list_instances, read_instance
from pjs_core import run_pjs_from_modified as run_pjs

OUTPUT_FILE = 'regulator_coverage_results.txt'


# ── Fairness audit ────────────────────────────────────────────

def compute_metrics(sol, customers, finish_id):
    """
    Compute both coverage-based and reward-weighted fairness metrics.

    Coverage (need, n_i = 1):
        C_g = nodes_visited_in_g / total_nodes_in_g
        Every node counts equally regardless of reward.

    Reward-weighted (utility proxy, original formulation):
        S_g = sum(p_i * y_i for i in g) / sum(p_i for i in g)
        High-reward nodes dominate.

    Returns both so the two formulations can be compared.
    """
    visited = set()
    for route in sol.routes:
        for edge in route.edges:
            if edge.end.ID != finish_id:
                visited.add(edge.end.ID)

    stats = {g: {'n': 0, 'visited': 0, 'demand': 0.0, 'collected': 0.0}
             for g in ('urban', 'rural')}

    for node in customers:
        g = node.group
        stats[g]['n'] += 1
        stats[g]['demand'] += node.demand
        if node.ID in visited:
            stats[g]['visited'] += 1
            stats[g]['collected'] += node.demand

    # Coverage rates (n_i = 1)
    c_urban = (stats['urban']['visited'] / stats['urban']['n']
               if stats['urban']['n'] > 0 else 0.0)
    c_rural = (stats['rural']['visited'] / stats['rural']['n']
               if stats['rural']['n'] > 0 else 0.0)

    # Reward-weighted rates (original formulation)
    s_urban = (stats['urban']['collected'] / stats['urban']['demand']
               if stats['urban']['demand'] > 0 else 0.0)
    s_rural = (stats['rural']['collected'] / stats['rural']['demand']
               if stats['rural']['demand'] > 0 else 0.0)

    return c_urban, c_rural, s_urban, s_rural, stats


# ── Ethical TOP with coverage-based fairness ──────────────────

def ethical_top_coverage(instance_name, data_folder=DATA_DIR,
                         epsilon=0.10, step_size=10.0,
                         max_iter=50, out=None):

    def p(s=''):
        print(s)
        if out:
            out.write(s + '\n')

    nodes, fleet_size, route_max_cost = read_instance(instance_name, data_folder)

    start = nodes[0]
    finish = nodes[-1]
    customers = nodes[1:-1]

    # Urban/Rural assignment by distance
    distances = [(n, math.sqrt((n.x - start.x)**2 + (n.y - start.y)**2))
                 for n in customers]
    distances.sort(key=lambda x: x[1])
    cutoff = int(len(distances) * 0.7)
    for idx, (node, _) in enumerate(distances):
        node.group = 'urban' if idx < cutoff else 'rural'

    n_urban = sum(1 for n in customers if n.group == 'urban')
    n_rural = sum(1 for n in customers if n.group == 'rural')

    # Initialise dual variables and modified demands
    lambdas = {'urban': 0.0, 'rural': 0.0}
    for node in customers:
        node.modified_demand = node.demand

    history = []

    p(f"\n{'='*65}")
    p(f"  COVERAGE REGULATOR -- {instance_name}")
    p(f"  eps={epsilon} | step={step_size} | "
      f"urban={n_urban} | rural={n_rural}")
    p(f"  Fairness metric: COVERAGE (n_i=1, not reward-weighted)")
    p(f"{'='*65}")
    p(f"{'Iter':>4} {'C_urb':>7} {'C_rur':>7} {'C_gap':>7} "
      f"{'S_urb':>7} {'S_rur':>7} {'S_gap':>7} {'Reward':>8}")
    p(f"{'-'*65}")

    for t in range(max_iter):

        sol = run_pjs(nodes, fleet_size, route_max_cost)
        c_u, c_r, s_u, s_r, stats = compute_metrics(sol, customers, finish.ID)

        coverage_gap = c_u - c_r          # coverage-based gap (audited)
        reward_gap = s_u - s_r            # reward-weighted gap (reference)
        true_reward = sol.demand

        entry = {
            'iter': t,
            'C_urban': c_u, 'C_rural': c_r, 'coverage_gap': coverage_gap,
            'S_urban': s_u, 'S_rural': s_r, 'reward_gap': reward_gap,
            'reward': true_reward,
            'lambda_urban': lambdas['urban'],
            'lambda_rural': lambdas['rural'],
            'urban_visited': stats['urban']['visited'],
            'rural_visited': stats['rural']['visited'],
        }
        history.append(entry)

        p(f"{t:>4} "
          f"{c_u:>7.3f} {c_r:>7.3f} {coverage_gap:>7.3f} "
          f"{s_u:>7.3f} {s_r:>7.3f} {reward_gap:>7.3f} "
          f"{true_reward:>8.1f}")

        # Convergence on the COVERAGE gap (not reward-weighted)
        if abs(coverage_gap) <= epsilon:
            p(f"\n  Converged at iteration {t} — "
              f"coverage gap within eps={epsilon}")
            break

        # Dual update on coverage rates
        best_cov = max(c_u, c_r)
        for g, cov in [('urban', c_u), ('rural', c_r)]:
            shortfall = best_cov - cov
            if shortfall > epsilon:
                lambdas[g] += step_size * shortfall

        # Apply bounties to modified demands (routing signal):
        #   p'_i = p_i + lambda_g
        # The same bounty is added to p_i = 2 and p_i = 100 within a group,
        # which gives a proportionally larger lift to low-reward nodes.
        for node in customers:
            node.modified_demand = node.demand + lambdas[node.group]

    else:
        p(f"\n  Max iterations ({max_iter}) reached")

    init = history[0]
    final = history[-1]

    p(f"\n{'='*65}")
    p(f"  RESULTS SUMMARY -- {instance_name}")
    p(f"{'='*65}")
    p(f"  COVERAGE-BASED (fairness metric, n_i=1):")
    p(f"    Baseline:  C_urban={init['C_urban']:.3f}  "
      f"C_rural={init['C_rural']:.3f}  "
      f"gap={init['coverage_gap']:+.3f}")
    p(f"    Final:     C_urban={final['C_urban']:.3f}  "
      f"C_rural={final['C_rural']:.3f}  "
      f"gap={final['coverage_gap']:+.3f}")
    cov_red = abs(init['coverage_gap']) - abs(final['coverage_gap'])
    p(f"    Gap reduction: {cov_red:+.4f}")
    p(f"  REWARD-WEIGHTED (reference, original formulation):")
    p(f"    Baseline:  S_urban={init['S_urban']:.3f}  "
      f"S_rural={init['S_rural']:.3f}  "
      f"gap={init['reward_gap']:+.3f}")
    p(f"    Final:     S_urban={final['S_urban']:.3f}  "
      f"S_rural={final['S_rural']:.3f}  "
      f"gap={final['reward_gap']:+.3f}")
    rew_red = abs(init['reward_gap']) - abs(final['reward_gap'])
    p(f"    Gap reduction: {rew_red:+.4f}")
    p(f"  Reward baseline: {init['reward']:>8.1f}")
    p(f"  Reward final:    {final['reward']:>8.1f}")
    cost = init['reward'] - final['reward']
    pct = 100 * cost / init['reward'] if init['reward'] > 0 else 0
    p(f"  Reward cost:     {cost:>8.1f}  ({pct:.1f}%)")
    p(f"  Urban visited:   {final['urban_visited']}/{n_urban}")
    p(f"  Rural visited:   {final['rural_visited']}/{n_rural}")
    p(f"{'='*65}")

    return history


# ── Run ALL instances ──────────────────────────────────────────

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

        p(f"ETHICAL TOP — COVERAGE REGULATOR (n_i=1) — {len(all_files)} instances")
        p(f"Fairness metric: coverage (nodes visited / total nodes in group)")
        p(f"Routing signal:  modified rewards p'_i = p_i + lambda_g  (unchanged)")
        p(f"epsilon=0.10 | step=10.0 | max_iter=50 | alpha: {pjs_core.alpha_description()}")
        p()

        hdr = (f"{'Instance':<12} "
               f"{'C0_urb':>7} {'C0_rur':>7} {'C0_gap':>7} "
               f"{'CF_urb':>7} {'CF_rur':>7} {'CF_gap':>7} "
               f"{'S0_gap':>7} {'SF_gap':>7} "
               f"{'Rew0':>7} {'RewF':>7} {'Rew%':>6} {'Status'}")
        p(hdr)
        p("-" * len(hdr))

        all_results = []
        for name in all_files:
            try:
                h = ethical_top_coverage(
                    name, data_folder=data_folder,
                    epsilon=0.10, step_size=10.0,
                    max_iter=50, out=out)

                if h:
                    i0, i_f = h[0], h[-1]
                    cov_red = abs(i0['coverage_gap']) - abs(i_f['coverage_gap'])
                    rew_red = abs(i0['reward_gap']) - abs(i_f['reward_gap'])
                    rew_pct = (100 * (i0['reward'] - i_f['reward']) / i0['reward']
                               if i0['reward'] > 0 else 0)
                    converged = abs(i_f['coverage_gap']) <= 0.10
                    status = 'CONV' if converged else 'MAX'

                    all_results.append({
                        'instance': name,
                        'C0_gap': i0['coverage_gap'],
                        'CF_gap': i_f['coverage_gap'],
                        'cov_red': cov_red,
                        'S0_gap': i0['reward_gap'],
                        'SF_gap': i_f['reward_gap'],
                        'rew_red': rew_red,
                        'rew0': i0['reward'],
                        'rewF': i_f['reward'],
                        'rew_pct': rew_pct,
                        'converged': converged,
                        'C0_urban': i0['C_urban'], 'C0_rural': i0['C_rural'],
                        'CF_urban': i_f['C_urban'], 'CF_rural': i_f['C_rural'],
                        'S0_urban': i0['S_urban'], 'S0_rural': i0['S_rural'],
                        'SF_urban': i_f['S_urban'], 'SF_rural': i_f['S_rural'],
                    })

                    p(f"{name:<12} "
                      f"{i0['C_urban']:>7.3f} {i0['C_rural']:>7.3f} "
                      f"{i0['coverage_gap']:>7.3f} "
                      f"{i_f['C_urban']:>7.3f} {i_f['C_rural']:>7.3f} "
                      f"{i_f['coverage_gap']:>7.3f} "
                      f"{i0['reward_gap']:>7.3f} {i_f['reward_gap']:>7.3f} "
                      f"{i0['reward']:>7.1f} {i_f['reward']:>7.1f} "
                      f"{rew_pct:>5.1f}%  {status}")
            except Exception as e:
                p(f"{name:<12} ERROR: {e}")

        # ── Summary ───────────────────────────────────────────────
        n = len(all_results)
        if n == 0:
            p("No results.")
        else:
            conv_n = sum(1 for r in all_results if r['converged'])
            imp_n = sum(1 for r in all_results if r['cov_red'] > 0.01)
            unch_n = sum(1 for r in all_results if abs(r['cov_red']) <= 0.01)
            wors_n = sum(1 for r in all_results if r['cov_red'] < -0.01)

            p()
            p("=" * 70)
            p("OVERALL SUMMARY — COVERAGE REGULATOR")
            p("=" * 70)
            p(f"  Instances run:                      {n}")
            p(f"  Converged (|C_gap| <= 0.10):        {conv_n}  "
              f"({100*conv_n/n:.1f}%)")
            p(f"  Coverage gap improved (>0.01):       {imp_n}  "
              f"({100*imp_n/n:.1f}%)")
            p(f"  Coverage gap unchanged:              {unch_n}  "
              f"({100*unch_n/n:.1f}%)")
            p(f"  Coverage gap worsened (<-0.01):      {wors_n}  "
              f"({100*wors_n/n:.1f}%)")

            cov_reds = [r['cov_red'] for r in all_results if r['cov_red'] > 0.01]
            if cov_reds:
                p(f"  Mean coverage gap reduction:         "
                  f"{sum(cov_reds)/len(cov_reds):.4f}")
                p(f"  Max coverage gap reduction:          {max(cov_reds):.4f}")

            rew_pcts = [r['rew_pct'] for r in all_results]
            p(f"  Mean reward cost (%):                "
              f"{sum(rew_pcts)/len(rew_pcts):.2f}%")

            # How does coverage regulation affect the reward-weighted gap?
            # (instances where coverage converged)
            conv_results = [r for r in all_results if r['converged']]
            if conv_results:
                avg_s0 = sum(abs(r['S0_gap']) for r in conv_results) / len(conv_results)
                avg_sf = sum(abs(r['SF_gap']) for r in conv_results) / len(conv_results)
                p()
                p(f"  CROSS-METRIC ANALYSIS")
                p(f"  (instances where coverage gap converged, n={len(conv_results)})")
                p(f"  Mean |reward gap| at baseline:       {avg_s0:.4f}")
                p(f"  Mean |reward gap| at final:          {avg_sf:.4f}")
                p(f"  Reward gap also improved:            "
                  f"{sum(1 for r in conv_results if r['rew_red'] > 0.01)} instances")
                p(f"  Reward gap worsened:                 "
                  f"{sum(1 for r in conv_results if r['rew_red'] < -0.01)} instances")

            # Group averages (comparison with the reward-weighted regulator)
            p()
            p(f"  AVERAGE BASELINE COVERAGE BY GROUP")
            avg_c0_u = sum(r['C0_urban'] for r in all_results) / n
            avg_c0_r = sum(r['C0_rural'] for r in all_results) / n
            p(f"    Urban: {avg_c0_u:.4f}    Rural: {avg_c0_r:.4f}    "
              f"Gap: {avg_c0_u-avg_c0_r:+.4f}")

            p(f"  AVERAGE FINAL COVERAGE BY GROUP")
            avg_cf_u = sum(r['CF_urban'] for r in all_results) / n
            avg_cf_r = sum(r['CF_rural'] for r in all_results) / n
            p(f"    Urban: {avg_cf_u:.4f}    Rural: {avg_cf_r:.4f}    "
              f"Gap: {avg_cf_u-avg_cf_r:+.4f}")

            p()
            p(f"  AVERAGE BASELINE REWARD-WEIGHTED RATE BY GROUP")
            avg_s0_u = sum(r['S0_urban'] for r in all_results) / n
            avg_s0_r = sum(r['S0_rural'] for r in all_results) / n
            p(f"    Urban: {avg_s0_u:.4f}    Rural: {avg_s0_r:.4f}    "
              f"Gap: {avg_s0_u-avg_s0_r:+.4f}")

            p(f"  AVERAGE FINAL REWARD-WEIGHTED RATE BY GROUP")
            avg_sf_u = sum(r['SF_urban'] for r in all_results) / n
            avg_sf_r = sum(r['SF_rural'] for r in all_results) / n
            p(f"    Urban: {avg_sf_u:.4f}    Rural: {avg_sf_r:.4f}    "
              f"Gap: {avg_sf_u-avg_sf_r:+.4f}")

            p("=" * 70)

    print(f"\nDone. Results saved to {output_path}")


if __name__ == '__main__':
    main()
