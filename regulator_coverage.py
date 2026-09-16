#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 02:34:53 2026

@author: marcosdelamo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regulator_coverage.py
---------------------
Ethical TOP with utility/need separation.

THE CORE DISTINCTION:
  Original regulator (regulator.py):
      Service rate = sum(p_i * y_i for i in group) / sum(p_i for i in group)
      → A Rural node with p_i=100 counts 50x more than one with p_i=2.
      → The regulator prioritises high-reward Rural nodes that are already
        somewhat attractive to PJS. Low-reward Rural nodes are underweighted
        in both the fairness metric and the dual update.

  This script — coverage-based (n_i = 1 for all nodes):
      Coverage rate = number of nodes visited / total nodes in group
      → Every node counts equally regardless of its reward.
      → A low-reward Rural node (p_i=2) has the same fairness weight as
        a high-reward one (p_i=100). The regulator responds to whether
        the group is being reached, not how much reward it contributes.

  KEY: PJS routing still uses modified rewards p'_i to select routes
  (utility). The fairness audit uses coverage (need). These are now
  separated, which is the utility/need distinction.

  BOUNTY APPLICATION:
      p'_i = p_i + lambda_g
  The bounty λ is added to the true reward. For a low-reward node
  (p_i=2) with bounty λ=50, p'_i=52 — a 26x increase.
  For a high-reward node (p_i=100) with the same bounty, p'_i=150 —
  a 1.5x increase. The bounty disproportionately lifts low-reward
  nodes in the efficiency ranking, which is the desired behaviour.

OUTPUT:
  Saves both coverage rates AND reward-weighted rates for every
  instance, so the two formulations can be compared directly in the
  thesis.

Author: Marcos del Amo
"""

import os
import math
import operator
from routing_objects import Node, Edge, Route, Solution


OUTPUT_FILE = 'regulator_coverage_results.txt'
# --- PJS: unica implementacion, en pjs_core.py ---------------------
# El run_pjs local se elimino: descartaba clientes infactibles en el
# paso 1 y ordenaba el paso 4 por el premio real en vez de por p'_i.
from pjs_core import run_pjs_from_modified as run_pjs
from pjs_core import assert_feasible, visited_ids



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

    Returns both so the thesis can compare the two formulations.
    """
    visited_ids = set()
    for route in sol.routes:
        for edge in route.edges:
            if edge.end.ID != finish_id:
                visited_ids.add(edge.end.ID)

    stats = {g: {'n': 0, 'visited': 0, 'demand': 0.0, 'collected': 0.0}
             for g in ('urban', 'rural')}

    for node in customers:
        g = node.group
        stats[g]['n'] += 1
        stats[g]['demand'] += node.demand
        if node.ID in visited_ids:
            stats[g]['visited'] += 1
            stats[g]['collected'] += node.demand

    # Coverage rates (n_i = 1)
    C_urban = (stats['urban']['visited'] / stats['urban']['n']
               if stats['urban']['n'] > 0 else 0.0)
    C_rural = (stats['rural']['visited'] / stats['rural']['n']
               if stats['rural']['n'] > 0 else 0.0)

    # Reward-weighted rates (original formulation)
    S_urban = (stats['urban']['collected'] / stats['urban']['demand']
               if stats['urban']['demand'] > 0 else 0.0)
    S_rural = (stats['rural']['collected'] / stats['rural']['demand']
               if stats['rural']['demand'] > 0 else 0.0)

    return C_urban, C_rural, S_urban, S_rural, stats


# ── Ethical TOP with coverage-based fairness ──────────────────

def ethical_top_coverage(instanceName, dataFolder='top-data',
                          epsilon=0.10, step_size=10.0,
                          max_iter=50, out=None):

    def p(s=''):
        print(s)
        if out: out.write(s + '\n')

    fileName = f'{dataFolder}/{instanceName}.txt'
    with open(fileName) as f:
        i = -3; nodes = []
        for line in f:
            if   i == -3: pass
            elif i == -2: fleetSize    = int(line.split(';')[1])
            elif i == -1: routeMaxCost = float(line.split(';')[1])
            else:
                data = [float(x) for x in line.split(';')]
                nodes.append(Node(i, data[0], data[1], data[2]))
            i += 1

    start = nodes[0]; finish = nodes[-1]; customers = nodes[1:-1]

    # Urban/Rural assignment by distance
    distances = [(n, math.sqrt((n.x - start.x)**2 + (n.y - start.y)**2))
                 for n in customers]
    distances.sort(key=lambda x: x[1])
    cutoff = int(len(distances) * 0.7)
    for idx, (node, _) in enumerate(distances):
        node.group = 'urban' if idx < cutoff else 'rural'

    n_urban = sum(1 for n in customers if n.group == 'urban')
    n_rural = sum(1 for n in customers if n.group == 'rural')

    # Initialise: dual variables and modified demands
    lambdas = {'urban': 0.0, 'rural': 0.0}
    for node in customers:
        node.modified_demand = node.demand

    history = []

    p(f"\n{'='*65}")
    p(f"  COVERAGE REGULATOR -- {instanceName}")
    p(f"  eps={epsilon} | step={step_size} | "
      f"urban={n_urban} | rural={n_rural}")
    p(f"  Fairness metric: COVERAGE (n_i=1, not reward-weighted)")
    p(f"{'='*65}")
    p(f"{'Iter':>4} {'C_urb':>7} {'C_rur':>7} {'C_gap':>7} "
      f"{'S_urb':>7} {'S_rur':>7} {'S_gap':>7} {'Reward':>8}")
    p(f"{'-'*65}")

    for t in range(max_iter):

        sol = run_pjs(nodes, fleetSize, routeMaxCost)
        C_u, C_r, S_u, S_r, stats = compute_metrics(
            sol, customers, finish.ID)

        coverage_gap = C_u - C_r          # coverage-based gap (audited)
        reward_gap   = S_u - S_r          # reward-weighted gap (reference)
        true_reward  = sol.demand

        entry = {
            'iter': t,
            'C_urban': C_u, 'C_rural': C_r, 'coverage_gap': coverage_gap,
            'S_urban': S_u, 'S_rural': S_r, 'reward_gap': reward_gap,
            'reward': true_reward,
            'lambda_urban': lambdas['urban'],
            'lambda_rural': lambdas['rural'],
            'urban_visited': stats['urban']['visited'],
            'rural_visited': stats['rural']['visited'],
        }
        history.append(entry)

        p(f"{t:>4} "
          f"{C_u:>7.3f} {C_r:>7.3f} {coverage_gap:>7.3f} "
          f"{S_u:>7.3f} {S_r:>7.3f} {reward_gap:>7.3f} "
          f"{true_reward:>8.1f}")

        # Convergence on COVERAGE gap (not reward-weighted)
        if abs(coverage_gap) <= epsilon:
            p(f"\n  Converged at iteration {t} — "
              f"coverage gap within eps={epsilon}")
            break

        # Dual update on coverage rates
        best_cov = max(C_u, C_r)
        for g, cov in [('urban', C_u), ('rural', C_r)]:
            shortfall = best_cov - cov
            if shortfall > epsilon:
                lambdas[g] += step_size * shortfall

        # Apply bounties to modified demands (routing signal)
        # p'_i = p_i + lambda_g
        # Note: same bounty for p_i=2 and p_i=100 within the same group
        # → proportionally much larger lift for low-reward nodes
        for node in customers:
            node.modified_demand = node.demand + lambdas[node.group]

    else:
        p(f"\n  Max iterations ({max_iter}) reached")

    init = history[0]; final = history[-1]

    p(f"\n{'='*65}")
    p(f"  RESULTS SUMMARY -- {instanceName}")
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
    pct  = 100 * cost / init['reward'] if init['reward'] > 0 else 0
    p(f"  Reward cost:     {cost:>8.1f}  ({pct:.1f}%)")
    p(f"  Urban visited:   {final['urban_visited']}/{n_urban}")
    p(f"  Rural visited:   {final['rural_visited']}/{n_rural}")
    p(f"{'='*65}")

    return history


# ── Run ALL instances ──────────────────────────────────────────

dataFolder = 'top-data'
allFiles = sorted([f.replace('.txt', '')
                   for f in os.listdir(dataFolder)
                   if f.endswith('.txt')])

with open(OUTPUT_FILE, 'w') as out:
    def p(s=''):
        print(s)
        out.write(s + '\n')

    p(f"ETHICAL TOP — COVERAGE REGULATOR (n_i=1) — {len(allFiles)} instances")
    p(f"Fairness metric: coverage (nodes visited / total nodes in group)")
    p(f"Routing signal:  modified rewards p'_i = p_i + lambda_g  (unchanged)")
    p(f"epsilon=0.10 | step=10.0 | max_iter=50")
    p()

    hdr = (f"{'Instance':<12} "
           f"{'C0_urb':>7} {'C0_rur':>7} {'C0_gap':>7} "
           f"{'CF_urb':>7} {'CF_rur':>7} {'CF_gap':>7} "
           f"{'S0_gap':>7} {'SF_gap':>7} "
           f"{'Rew0':>7} {'RewF':>7} {'Rew%':>6} {'Status'}")
    p(hdr)
    p("-" * len(hdr))

    all_results = []
    for name in allFiles:
        try:
            h = ethical_top_coverage(
                name, dataFolder=dataFolder,
                epsilon=0.10, step_size=10.0,
                max_iter=50, out=out)

            if h:
                i0, iF = h[0], h[-1]
                cov_red  = abs(i0['coverage_gap']) - abs(iF['coverage_gap'])
                rew_red  = abs(i0['reward_gap'])   - abs(iF['reward_gap'])
                rew_pct  = (100 * (i0['reward'] - iF['reward']) / i0['reward']
                            if i0['reward'] > 0 else 0)
                converged = abs(iF['coverage_gap']) <= 0.10
                status    = 'CONV' if converged else 'MAX'

                all_results.append({
                    'instance': name,
                    'C0_gap': i0['coverage_gap'],
                    'CF_gap': iF['coverage_gap'],
                    'cov_red': cov_red,
                    'S0_gap': i0['reward_gap'],
                    'SF_gap': iF['reward_gap'],
                    'rew_red': rew_red,
                    'rew0': i0['reward'],
                    'rewF': iF['reward'],
                    'rew_pct': rew_pct,
                    'converged': converged,
                    'C0_urban': i0['C_urban'], 'C0_rural': i0['C_rural'],
                    'CF_urban': iF['C_urban'], 'CF_rural': iF['C_rural'],
                    'S0_urban': i0['S_urban'], 'S0_rural': i0['S_rural'],
                    'SF_urban': iF['S_urban'], 'SF_rural': iF['S_rural'],
                })

                p(f"{name:<12} "
                  f"{i0['C_urban']:>7.3f} {i0['C_rural']:>7.3f} "
                  f"{i0['coverage_gap']:>7.3f} "
                  f"{iF['C_urban']:>7.3f} {iF['C_rural']:>7.3f} "
                  f"{iF['coverage_gap']:>7.3f} "
                  f"{i0['reward_gap']:>7.3f} {iF['reward_gap']:>7.3f} "
                  f"{i0['reward']:>7.1f} {iF['reward']:>7.1f} "
                  f"{rew_pct:>5.1f}%  {status}")
        except Exception as e:
            p(f"{name:<12} ERROR: {e}")

    # ── Summary ───────────────────────────────────────────────
    n = len(all_results)
    if n == 0:
        p("No results.")
    else:
        conv_n  = sum(1 for r in all_results if r['converged'])
        imp_n   = sum(1 for r in all_results if r['cov_red'] > 0.01)
        unch_n  = sum(1 for r in all_results if abs(r['cov_red']) <= 0.01)
        wors_n  = sum(1 for r in all_results if r['cov_red'] < -0.01)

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

        # How does coverage regulation affect reward-weighted gap?
        # (instances where coverage converged)
        conv_results = [r for r in all_results if r['converged']]
        if conv_results:
            avg_S0 = sum(abs(r['S0_gap']) for r in conv_results) / len(conv_results)
            avg_SF = sum(abs(r['SF_gap']) for r in conv_results) / len(conv_results)
            p()
            p(f"  CROSS-METRIC ANALYSIS")
            p(f"  (instances where coverage gap converged, n={len(conv_results)})")
            p(f"  Mean |reward gap| at baseline:       {avg_S0:.4f}")
            p(f"  Mean |reward gap| at final:          {avg_SF:.4f}")
            p(f"  Reward gap also improved:            "
              f"{sum(1 for r in conv_results if r['rew_red'] > 0.01)} instances")
            p(f"  Reward gap worsened:                 "
              f"{sum(1 for r in conv_results if r['rew_red'] < -0.01)} instances")

        # Comparison with reward-weighted regulator (for thesis table)
        p()
        p(f"  AVERAGE BASELINE COVERAGE BY GROUP")
        avg_C0_u = sum(r['C0_urban'] for r in all_results) / n
        avg_C0_r = sum(r['C0_rural'] for r in all_results) / n
        p(f"    Urban: {avg_C0_u:.4f}    Rural: {avg_C0_r:.4f}    "
          f"Gap: {avg_C0_u-avg_C0_r:+.4f}")

        p(f"  AVERAGE FINAL COVERAGE BY GROUP")
        avg_CF_u = sum(r['CF_urban'] for r in all_results) / n
        avg_CF_r = sum(r['CF_rural'] for r in all_results) / n
        p(f"    Urban: {avg_CF_u:.4f}    Rural: {avg_CF_r:.4f}    "
          f"Gap: {avg_CF_u-avg_CF_r:+.4f}")

        p()
        p(f"  AVERAGE BASELINE REWARD-WEIGHTED RATE BY GROUP")
        avg_S0_u = sum(r['S0_urban'] for r in all_results) / n
        avg_S0_r = sum(r['S0_rural'] for r in all_results) / n
        p(f"    Urban: {avg_S0_u:.4f}    Rural: {avg_S0_r:.4f}    "
          f"Gap: {avg_S0_u-avg_S0_r:+.4f}")

        p(f"  AVERAGE FINAL REWARD-WEIGHTED RATE BY GROUP")
        avg_SF_u = sum(r['SF_urban'] for r in all_results) / n
        avg_SF_r = sum(r['SF_rural'] for r in all_results) / n
        p(f"    Urban: {avg_SF_u:.4f}    Rural: {avg_SF_r:.4f}    "
          f"Gap: {avg_SF_u-avg_SF_r:+.4f}")

        p("=" * 70)

print(f"\nDone. Results saved to {OUTPUT_FILE}")