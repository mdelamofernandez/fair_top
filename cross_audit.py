#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cross_audit.py — Does marginal parity imply subgroup parity?

What it does
    Transfers to routing the central experiment of Kearns, Neel, Roth & Wu
    (2019), "An Empirical Study of Rich Subgroup Fairness for Machine
    Learning": take the solutions produced by the MARGINAL mechanism and
    evaluate them with the SUBGROUP metric. Their conclusion: "marginal
    fairness is not just theoretically, but also empirically a weaker
    notion, and generally will not imply subgroup fairness for free".

    Here the TWO-group regulator (Urban/Rural, identical to regulator.py)
    is run, its best iterate is taken, and on THAT SAME SOLUTION the maximum
    gap across the FOUR subgroups (zone x income) is measured. It is then
    compared with the four-subgroup gap reached by the four-group regulator
    (read from regulator_subgroups_results.txt). Same metric, two
    mechanisms, so no part of the difference is definitional.

    Groups and income are assigned exactly as in regulator_subgroups.py
    (same 0.7 cut-off, same per-instance random stream, seed 42).

Input
    results/<mode>/regulator_subgroups_results.txt (from regulator_subgroups.py)

Output
    results/<mode>/cross_audit_results.txt

Usage (from the repository root)
    python3 cross_audit.py --alpha-linesearch   # setting used in the theses
    python3 cross_audit.py                      # fixed alpha = 0.7
"""

import argparse
import math
import os
import random
import re
import statistics

import pjs_core
from pjs_core import (DATA_DIR, assert_feasible, list_instances, pick_alpha_star,
                      read_instance, run_pjs, visited_ids)

OUTPUT_FILE = 'cross_audit_results.txt'
FOURGROUP_FILE = 'regulator_subgroups_results.txt'

EPSILON = 0.10
STEP_SIZE = 10.0
MAX_ITER = 50
RURAL_QUANTILE = 0.7
SEED = 42                      # same seed as regulator_subgroups.py

SUBGROUPS = ['urban_nonpoor', 'urban_poor', 'rural_nonpoor', 'rural_poor']


# ── Group and subgroup assignment ─────────────────────────────
# Replicates regulator_subgroups.py exactly: same 0.7 cut-off, same
# per-instance stream, same conditional probabilities.

def assign_groups_and_subgroups(nodes, seed=SEED):
    start = nodes[0]
    customers = nodes[1:-1]
    dists = sorted(((n, math.hypot(n.x - start.x, n.y - start.y))
                    for n in customers), key=lambda t: t[1])
    cutoff = int(len(dists) * RURAL_QUANTILE)
    rng = random.Random(seed)
    for idx, (n, _d) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'
        n.income = ('poor' if rng.random() <
                    (0.6 if n.group == 'rural' else 0.3) else 'nonpoor')
        n.subgroup = f"{n.group}_{n.income}"
    return customers


def two_group_rates(sol, customers, finish_id):
    vis = visited_ids(sol, finish_id)
    st = {g: [0.0, 0.0] for g in ('urban', 'rural')}
    for n in customers:
        st[n.group][0] += n.demand
        if n.ID in vis:
            st[n.group][1] += n.demand
    return tuple(st[g][1] / st[g][0] if st[g][0] > 0 else 0.0
                 for g in ('urban', 'rural'))


def four_group_rates(sol, customers, finish_id):
    """Rates of the four subgroups on an ALREADY built solution."""
    vis = visited_ids(sol, finish_id)
    st = {sg: [0.0, 0.0] for sg in SUBGROUPS}
    for n in customers:
        st[n.subgroup][0] += n.demand
        if n.ID in vis:
            st[n.subgroup][1] += n.demand
    rates = {sg: (st[sg][1] / st[sg][0] if st[sg][0] > 0 else 0.0)
             for sg in SUBGROUPS}
    present = [sg for sg in SUBGROUPS if st[sg][0] > 0]
    max_gap = (max(rates[a] - rates[b] for a in present for b in present)
               if len(present) > 1 else 0.0)
    return rates, max_gap


def run_two_group(instance_name, data_folder=DATA_DIR):
    """Two-group loop, identical to regulator.py, keeping the solutions."""
    nodes, fleet_size, route_max_cost = read_instance(instance_name, data_folder)
    customers = assign_groups_and_subgroups(nodes)
    finish_id = nodes[-1].ID

    alpha_star = pick_alpha_star(instance_name, data_folder) if pjs_core.LINESEARCH else None
    lambdas = {'urban': 0.0, 'rural': 0.0}
    history = []

    for t in range(MAX_ITER):
        rewards = {n.ID: n.demand + lambdas[n.group] for n in customers}
        sol = run_pjs(nodes, fleet_size, route_max_cost,
                      alpha=alpha_star, rewards=rewards)
        assert_feasible(sol, route_max_cost, tag=f'{instance_name} t={t}')

        su, sr = two_group_rates(sol, customers, finish_id)
        history.append({'iter': t, 'gap': su - sr, 'reward': sol.demand,
                        'sol': sol})

        if abs(su - sr) <= EPSILON:
            break
        best = max(su, sr)
        for g, rate in (('urban', su), ('rural', sr)):
            shortfall = best - rate
            if shortfall > EPSILON:
                lambdas[g] += STEP_SIZE * shortfall

    best_it = min(history, key=lambda h: (abs(h['gap']), -h['reward']))
    _rates, max_sub = four_group_rates(best_it['sol'], customers, finish_id)
    return {
        'gap0_two': history[0]['gap'],
        'gapB_two': best_it['gap'],
        'reward0': history[0]['reward'],
        'rewardB': best_it['reward'],
        'max_sub_under_two': max_sub,
        'sub0': four_group_rates(history[0]['sol'], customers, finish_id)[1],
    }


def read_fourgroup(path):
    """Read GapF of the four-group regulator, for comparison."""
    if not os.path.exists(path):
        return {}
    hdr, out = None, {}
    for line in open(path, encoding='utf-8', errors='replace'):
        if line.strip().startswith('Instance'):
            hdr = line.split()
            continue
        if hdr and re.match(r'^p\d+\.\d+\.[a-z]+\s', line):
            f = line.split()
            try:
                out[f[0]] = abs(float(f[hdr.index('GapF')]))
            except (ValueError, IndexError):
                pass
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pjs_core.add_alpha_arguments(parser)
    parser.add_argument('--subgroups-file', default=None,
                        help='four-group results file to compare against '
                             f'(default: results/<mode>/{FOURGROUP_FILE})')
    args = parser.parse_args()
    pjs_core.configure_alpha(args)

    out_dir = pjs_core.results_dir()
    four_path = args.subgroups_file or os.path.join(out_dir, FOURGROUP_FILE)
    four = read_fourgroup(four_path)
    print(f"Four-group regulator read from {four_path}: {len(four)} instances")
    if not four:
        print("  (not found: run regulator_subgroups.py first; the SubB|4 column will be nan)")

    rows = []
    output_path = os.path.join(out_dir, OUTPUT_FILE)

    with open(output_path, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("CROSS-AUDIT — does marginal parity imply subgroup parity?")
        p(f"eps={EPSILON} | step={STEP_SIZE} | max_iter={MAX_ITER} | seed={SEED}")
        p(f"alpha: {pjs_core.alpha_description()}")
        p('')
        p(f"{'Instance':<12}{'Gap0_2':>9}{'GapB_2':>9}"
          f"{'Sub0':>9}{'SubB|2':>9}{'SubB|4':>9}{'Rew0':>9}{'RewB':>9}")
        p('-' * 78)

        for name in list_instances(DATA_DIR):
            try:
                r = run_two_group(name)
            except Exception as e:
                print(f"  [skip] {name}: {e}")
                continue
            if r['reward0'] <= 0:          # degenerate instance
                continue
            s4 = four.get(name)
            rows.append((name, r, s4))
            p(f"{name:<12}{r['gap0_two']:>9.3f}{r['gapB_two']:>9.3f}"
              f"{r['sub0']:>9.3f}{r['max_sub_under_two']:>9.3f}"
              f"{(s4 if s4 is not None else float('nan')):>9.3f}"
              f"{r['reward0']:>9.1f}{r['rewardB']:>9.1f}")

        # ── Summary ────────────────────────────────────────────
        n = len(rows)
        sub_two = [r['max_sub_under_two'] for _, r, _ in rows]
        sub_bas = [r['sub0'] for _, r, _ in rows]
        paired = [(r['max_sub_under_two'], s4)
                  for _, r, s4 in rows if s4 is not None]

        p('')
        p('=' * 78)
        p('SUMMARY — subgroup gap measured on the SAME metric')
        p('=' * 78)
        p(f"  Instances:                                  {n}")
        p('')
        p(f"  Mean max subgroup gap, unregulated:         {statistics.mean(sub_bas):.4f}")
        p(f"  Mean max subgroup gap, TWO-group regulator: {statistics.mean(sub_two):.4f}")
        if paired:
            a = [x for x, _ in paired]
            b = [y for _, y in paired]
            p(f"  Mean max subgroup gap, FOUR-group regulator:{statistics.mean(b):.4f}")
            p('')
            p(f"  Paired instances:                           {len(paired)}")
            p(f"  Four-group strictly better (>0.01):         "
              f"{sum(1 for x, y in paired if x - y > 0.01)}")
            p(f"  Two-group strictly better (>0.01):          "
              f"{sum(1 for x, y in paired if y - x > 0.01)}")
            p(f"  Comparable (<=0.01):                        "
              f"{sum(1 for x, y in paired if abs(x - y) <= 0.01)}")
            p('')
            p(f"  Below eps under TWO-group regulation:       "
              f"{sum(1 for x in a if x <= EPSILON)}/{len(a)}")
            p(f"  Below eps under FOUR-group regulation:      "
              f"{sum(1 for y in b if y <= EPSILON)}/{len(b)}")
        p('')
        p(f"  Below eps, two-group gap itself:             "
          f"{sum(1 for _, r, _ in rows if abs(r['gapB_two']) <= EPSILON)}/{n}")
        p('=' * 78)

    print(f"\nSaved: {output_path}")


if __name__ == '__main__':
    main()
