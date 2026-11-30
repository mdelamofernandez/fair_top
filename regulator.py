#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
regulator.py — Main experiment: two-group Regulator-Oracle loop.

What it does
    For every instance, the Oracle (PJS, pjs_core.py) builds routes on the
    modified rewards p'_i = p_i + lambda_g, and the Regulator audits the
    service rates S_urban and S_rural on the TRUE rewards. While
    |S_urban - S_rural| > epsilon, the under-served group's bounty grows:

        lambda_g <- lambda_g + eta * max(0, S_best - S_g)

    With --alpha-linesearch, alpha* is chosen once on the baseline (true
    rewards) and kept fixed for the whole loop (Panadero et al. 2020,
    Algorithm 2, step 1).

    Design choices:
      * The reported iterate is the BEST of the trajectory, not the last
        (Agarwal et al. 2018, Fig. 1; Kearns et al. 2018, Fig. 3). Bounties
        only increase, so the loop may cycle and the last iterate is an
        arbitrary point of the oscillation.
      * Each instance is classified as ALREADY_FAIR / CONVERGED /
        INFEASIBLE / FAILED. INFEASIBLE means every customer of the
        under-served group is discarded in PJS step 1 (unreachable within
        Tmax): S_g = 0 in every feasible solution and parity could only be
        reached by levelling the other group down, which this mechanism
        does not do by design.
      * Convergence is reported raw and conditional on the instances that
        violated epsilon at baseline (the only ones where the regulator has
        anything to do).

Output
    results/<mode>/regulator_results.txt   (one row per instance + summary)
    where <mode> is alpha_linesearch or fixed_alpha.

Usage (from the repository root)
    python3 regulator.py --alpha-linesearch   # setting used in the theses
    python3 regulator.py                      # fixed alpha = 0.7

    TFG_LINESEARCH=1 python3 regulator.py is equivalent to the first form.
"""

import argparse
import math
import os
import statistics

import pjs_core
from pjs_core import (DATA_DIR, assert_feasible, list_instances, pick_alpha_star,
                      read_instance, run_pjs, visited_ids)

OUTPUT_FILE = 'regulator_results.txt'
EPSILON = 0.10
STEP_SIZE = 10.0
MAX_ITER = 50
RURAL_QUANTILE = 0.7


def assign_groups(nodes):
    """Label customers Urban (70 % closest to the depot) or Rural."""
    start = nodes[0]
    customers = nodes[1:-1]
    dists = sorted(((n, math.hypot(n.x - start.x, n.y - start.y))
                    for n in customers), key=lambda t: t[1])
    cutoff = int(len(dists) * RURAL_QUANTILE)
    for idx, (n, _d) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'
    return customers


def service_rates(sol, customers, finish_id):
    """Service rates with the TRUE reward p_i (audit phase)."""
    vis = visited_ids(sol, finish_id)
    st = {g: {'t': 0.0, 'c': 0.0} for g in ('urban', 'rural')}
    for n in customers:
        st[n.group]['t'] += n.demand
        if n.ID in vis:
            st[n.group]['c'] += n.demand
    return tuple(st[g]['c'] / st[g]['t'] if st[g]['t'] > 0 else 0.0
                 for g in ('urban', 'rural'))


def best_iterate(history):
    """Best point of the trajectory, not the last one.

    The lambda_g are monotonically increasing, so the loop may cycle;
    history[-1] is then an arbitrary point of the oscillation, not the
    outcome of the mechanism. Ties are broken by higher reward.
    """
    return min(history, key=lambda h: (abs(h['gap']), -h['reward']))


def ethical_top(instance_name, data_folder=DATA_DIR,
                epsilon=EPSILON, step_size=STEP_SIZE, max_iter=MAX_ITER):
    """Run the Regulator-Oracle loop on one instance.

    Returns (history, geom): the per-iteration trajectory and, per group,
    (number of customers discarded in PJS step 1, group size).
    """
    nodes, fleet_size, route_max_cost = read_instance(instance_name, data_folder)
    customers = assign_groups(nodes)
    finish_id = nodes[-1].ID

    # Alpha line search (Panadero et al. 2020, Alg. 2, step 1): alpha* is
    # chosen on the baseline and fixed for the whole loop. Without the line
    # search, alpha=None -> DEFAULT_ALPHA (0.7).
    alpha_star = pick_alpha_star(instance_name, data_folder) if pjs_core.LINESEARCH else None

    lambdas = {'urban': 0.0, 'rural': 0.0}
    history = []
    geom = None

    for t in range(max_iter):
        # p'_i = p_i + sum_{g: i in g} lambda_g   (kept outside node.demand)
        rewards = {n.ID: n.demand + lambdas[n.group] for n in customers}

        sol = run_pjs(nodes, fleet_size, route_max_cost, alpha=alpha_star, rewards=rewards)
        assert_feasible(sol, route_max_cost, tag=f'{instance_name} t={t}')

        if geom is None:
            # Step-1 discards depend only on geometry and Tmax, never on the
            # rewards -> computed once.
            disc = set(sol.discarded)
            geom = {}
            for g in ('urban', 'rural'):
                tot = [n for n in customers if n.group == g]
                geom[g] = (sum(1 for n in tot if n.ID in disc), len(tot))

        s_urban, s_rural = service_rates(sol, customers, finish_id)
        history.append({'iter': t, 'S_urban': s_urban, 'S_rural': s_rural,
                        'gap': s_urban - s_rural, 'reward': sol.demand,
                        'lambda_urban': lambdas['urban'],
                        'lambda_rural': lambdas['rural']})

        if abs(s_urban - s_rural) <= epsilon:
            break

        best = max(s_urban, s_rural)
        for g, rate in (('urban', s_urban), ('rural', s_rural)):
            shortfall = best - rate
            if shortfall > epsilon:
                lambdas[g] += step_size * shortfall

    return history, geom


def classify(i0, ib, geom, epsilon=EPSILON):
    """ALREADY_FAIR / CONVERGED / INFEASIBLE / FAILED."""
    if abs(i0['gap']) <= epsilon:
        return 'ALREADY_FAIR'
    if abs(ib['gap']) <= epsilon:
        return 'CONVERGED'
    worse = 'rural' if i0['gap'] > 0 else 'urban'   # under-served group
    disc, tot = geom[worse]
    if tot > 0 and disc == tot:
        return 'INFEASIBLE'
    return 'FAILED'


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

        p(f"ETHICAL TOP — REGULATOR (2 groups) — {len(all_files)} instance files")
        p(f"eps = {EPSILON} | step = {STEP_SIZE} | max_iter = {MAX_ITER} | "
          f"alpha: {pjs_core.alpha_description()}")
        p("reported iterate = best of trajectory (Agarwal 2018; Kearns 2018)")
        p("-" * 92)
        p(f"{'Instance':<12} {'Gap0':>7} {'GapB':>7} {'Reduc':>8} {'Rew0':>8} "
          f"{'RewB':>8} {'Cost%':>7} {'It':>3} {'Rur.disc':>9}  Status")
        p("-" * 92)

        res, errors = [], []
        for name in all_files:
            try:
                h, geom = ethical_top(name, data_folder)
            except Exception as e:
                errors.append((name, e))
                p(f"{name:<12} ERROR: {e}")
                continue

            i0 = h[0]
            if i0['reward'] == 0:                    # degenerate instance
                continue
            ib = best_iterate(h)
            status = classify(i0, ib, geom)
            red = abs(i0['gap']) - abs(ib['gap'])
            cost = 100 * (i0['reward'] - ib['reward']) / i0['reward']
            rd, rt = geom['rural']

            res.append({'instance': name, 'gap0': i0['gap'], 'gapB': ib['gap'],
                        'red': red, 'cost': cost, 'status': status,
                        'iters': len(h), 'rural_disc': rd, 'rural_tot': rt})
            p(f"{name:<12} {i0['gap']:>+7.3f} {ib['gap']:>+7.3f} {red:>+8.3f} "
              f"{i0['reward']:>8.1f} {ib['reward']:>8.1f} {cost:>6.1f}% "
              f"{len(h):>3} {rd:>4}/{rt:<4}  {status}")

        n = len(res)

        def by(s):
            return [r for r in res if r['status'] == s]

        already, conv = by('ALREADY_FAIR'), by('CONVERGED')
        failed, infeas = by('FAILED'), by('INFEASIBLE')
        needed = n - len(already)                    # violated eps at baseline
        costs = sorted(r['cost'] for r in res)
        conv_costs = sorted(r['cost'] for r in conv)
        impr = [r['red'] for r in res if r['red'] > 0.01]
        wors = [r for r in res if r['red'] < -0.01]

        def q(xs, k):
            return statistics.quantiles(xs, n=100)[k - 1] if len(xs) > 1 else xs[0]

        p()
        p("=" * 92)
        p("SUMMARY   (degenerate instances excluded)")
        p("=" * 92)
        p(f"  Instance files:                        {len(all_files)}")
        p(f"  Degenerate (reward 0, excluded):       {len(all_files)-n-len(errors)}")
        p(f"  Errors:                                {len(errors)}"
          + (f"  -> {', '.join(e[0] for e in errors)}" if errors else ""))
        p(f"  Non-degenerate instances:              {n}")
        p()
        p("  -- OUTCOME --")
        p(f"  Already fair at baseline (no-op):       {len(already):>4}  ({100*len(already)/n:>5.1f}%)")
        p(f"  Converged (regulator closed the gap):   {len(conv):>4}  ({100*len(conv)/n:>5.1f}%)")
        p(f"  Infeasible (group fully discarded):     {len(infeas):>4}  ({100*len(infeas)/n:>5.1f}%)")
        p(f"  Failed (feasible but not closed):       {len(failed):>4}  ({100*len(failed)/n:>5.1f}%)")
        p()
        p("  -- CONVERGENCE --")
        p(f"  Raw:          {len(conv)+len(already):>4} / {n:<4} = "
          f"{100*(len(conv)+len(already))/n:>5.1f}%   (inflated: includes instances already within eps)")
        if needed:
            p(f"  Conditional:  {len(conv):>4} / {needed:<4} = "
              f"{100*len(conv)/needed:>5.1f}%   <- measures the mechanism")
        if conv or failed:
            reach = len(conv) + len(failed)
            p(f"  On reachable: {len(conv):>4} / {reach:<4} = "
              f"{100*len(conv)/reach:>5.1f}%   (geometrically infeasible instances excluded)")
        p()
        p("  -- GAP --")
        if impr:
            p(f"  Improved (>0.01):        {len(impr):>4}  ({100*len(impr)/n:.1f}%)")
            p(f"  Mean gap reduction:      {sum(impr)/len(impr):.4f}")
            p(f"  Max gap reduction:       {max(impr):.4f}")
        p(f"  Worsened (<-0.01):       {len(wors):>4}  ({100*len(wors)/n:.1f}%)"
          + ("   <- should be 0 with best-iterate reporting" if wors else "   <- as expected"))
        for r in wors[:10]:
            p(f"      {r['instance']:<10} {r['gap0']:+.3f} -> {r['gapB']:+.3f}  "
              f"({r['iters']} iters)")
        p()
        p("  -- REWARD COST --   (price of fairness, % of baseline reward)")
        p(f"  Mean:    {sum(costs)/n:>7.2f}%")
        p(f"  Median:  {statistics.median(costs):>7.2f}%")
        p(f"  p90:     {q(costs, 90):>7.2f}%")
        p(f"  Max:     {max(costs):>7.2f}%")
        p(f"  Min:     {min(costs):>7.2f}%   (negative = fairer AND more reward)")
        p(f"  Negative-cost instances: {sum(1 for c in costs if c < -0.01)}")
        if conv_costs:
            p("  -- CONVERGED instances only --")
            p(f"  Mean:    {sum(conv_costs)/len(conv_costs):>7.2f}%")
            p(f"  Median:  {statistics.median(conv_costs):>7.2f}%")
            p(f"  Max:     {max(conv_costs):>7.2f}%")
        p("=" * 92)

    print(f"\nDone. Results saved to {output_path}")


if __name__ == '__main__':
    main()
