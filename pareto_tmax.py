#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pareto_tmax.py — T_max-relaxation frontiers for resistant instances.

What it does
    On instances where the reward-based regulator fails (p2.2.i, p3.4.n) or
    only partially succeeds (p7.4.n), the binding constraint is geometric:
    Rural nodes cannot be reached within the original T_max however
    attractive their modified rewards are. This script asks a different
    question: how much must the route budget T_max be RELAXED to reach a
    given fairness level?

    For each multiplier in TMAX_MULTIPLIERS (1.0 ... 2.0) the full
    Regulator-Oracle loop runs on T_max * multiplier and every iteration
    contributes the point (T_max increase %, |Delta_t|). The frontier is
    the lower-left Pareto envelope of all points. p3.3.q (already
    effective at the original budget) is included for comparison.

    Axes: x = T_max relaxation (% increase over the original budget),
          y = remaining unfairness |Delta_f|.

    With --alpha-linesearch, alpha is re-selected by line search at every
    iteration (see pjs_core.run_pjs_from_modified).

Output
    figures/pareto_tmax_<mode>.png                          (all instances)
    figures/pareto_by_instance/pareto_tmax_<inst>_<mode>.png   (one per instance)
    The frontier tables are printed to stdout.
    <mode> is alpha_linesearch or fixed_alpha.

Usage (from the repository root)
    python3 pareto_tmax.py --alpha-linesearch   # setting used in the theses
    python3 pareto_tmax.py                      # fixed alpha = 0.7
"""

import argparse
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pjs_core
from pjs_core import DATA_DIR, read_instance
from pjs_core import run_pjs_from_modified as run_pjs

# ── Configuration ─────────────────────────────────────────────
# T_max multipliers to sweep
TMAX_MULTIPLIERS = [1.0, 1.05, 1.10, 1.15, 1.20, 1.30,
                    1.40, 1.50, 1.60, 1.75, 2.00]

# Fixed regulator parameters for this experiment
STEP_SIZE = 10.0
EPSILON = 0.001    # tight: collect the full trajectory
MAX_ITER = 60

# Instances to analyse:
#   p2.2.i  — complete failure at the original Tmax (gap=1.000)
#   p3.4.n  — almost complete failure (gap=0.932)
#   p7.4.n  — partial improvement only (gap=0.396)
#   p3.3.q  — already effective; included for comparison
TMAX_INSTANCES = [
    'p2.2.i',
    'p3.4.n',
    'p7.4.n',
    'p3.3.q',
]


def service_rates(sol, customers, finish_id):
    visited = {e.end.ID for r in sol.routes for e in r.edges
               if e.end.ID != finish_id}
    stats = {g: {'t': 0., 'c': 0.} for g in ('urban', 'rural')}
    for n in customers:
        stats[n.group]['t'] += n.demand
        if n.ID in visited:
            stats[n.group]['c'] += n.demand
    s_urban = (stats['urban']['c'] / stats['urban']['t']
               if stats['urban']['t'] else 0)
    s_rural = (stats['rural']['c'] / stats['rural']['t']
               if stats['rural']['t'] else 0)
    return s_urban, s_rural


# ── Load instance and assign groups ───────────────────────────

def load_instance(instance_name):
    nodes, fleet_size, route_max_cost = read_instance(instance_name, DATA_DIR)
    start = nodes[0]
    customers = nodes[1:-1]
    dists = sorted(
        [(n, math.sqrt((n.x-start.x)**2 + (n.y-start.y)**2))
         for n in customers],
        key=lambda x: x[1])
    cutoff = int(len(dists) * 0.7)
    for idx, (n, _) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'
    return nodes, fleet_size, route_max_cost


# ── Run the regulator at a given Tmax and collect all points ──

def run_regulator_at_tmax(nodes, fleet_size, route_max_cost,
                          tmax_multiplier, step_size,
                          epsilon, max_iter):
    """
    Run the full regulator loop with route_max_cost * tmax_multiplier.
    Returns a list of dicts with iteration-level results.
    """
    effective_tmax = route_max_cost * tmax_multiplier
    customers = nodes[1:-1]
    finish = nodes[-1]

    lambdas = {'urban': 0., 'rural': 0.}
    for n in customers:
        n.modified_demand = n.demand

    points = []
    for t in range(max_iter):
        sol = run_pjs(nodes, fleet_size, effective_tmax)
        s_urban, s_rural = service_rates(sol, customers, finish.ID)
        gap = abs(s_urban - s_rural)
        points.append({
            'iter': t,
            'gap': gap,
            'reward': sol.demand,
            'tmax_mult': tmax_multiplier,
            'tmax_pct': (tmax_multiplier - 1.0) * 100.0,
        })

        if gap <= epsilon:
            break

        best = max(s_urban, s_rural)
        for g, r in [('urban', s_urban), ('rural', s_rural)]:
            if best - r > epsilon:
                lambdas[g] += step_size * (best - r)
        for n in customers:
            n.modified_demand = n.demand + lambdas[n.group]

    return points


# ── Pareto envelope ───────────────────────────────────────────

def pareto_envelope(all_points):
    """
    Lower-left Pareto frontier in (tmax_pct, gap) space.
    Sort by tmax_pct ascending; keep a point only if its gap is lower
    than all previously kept points.
    """
    pts = sorted(all_points, key=lambda p: p['tmax_pct'])
    frontier = []
    min_gap = float('inf')
    for p in pts:
        if p['gap'] < min_gap:
            frontier.append(p)
            min_gap = p['gap']
    return frontier


# ── Main computation ──────────────────────────────────────────

def compute_tmax_pareto(instance_name):
    print(f"\n  [{instance_name}] loading instance...")
    nodes, fleet_size, route_max_cost = load_instance(instance_name)

    # Baseline (multiplier=1.0, no regulator)
    customers = nodes[1:-1]
    finish = nodes[-1]
    for n in customers:
        n.modified_demand = n.demand
    baseline_sol = run_pjs(nodes, fleet_size, route_max_cost)
    s_urban_0, s_rural_0 = service_rates(baseline_sol, customers, finish.ID)
    baseline_gap = abs(s_urban_0 - s_rural_0)
    baseline_reward = baseline_sol.demand
    print(f"  Baseline: reward={baseline_reward:.1f}, "
          f"|Delta_0|={baseline_gap:.3f}, "
          f"Tmax={route_max_cost:.1f}")

    all_points = [{'iter': 0, 'gap': baseline_gap,
                   'reward': baseline_reward,
                   'tmax_mult': 1.0, 'tmax_pct': 0.0}]

    for mult in TMAX_MULTIPLIERS:
        # Reset node state for each run
        for n in nodes[1:-1]:
            n.modified_demand = n.demand
            n.inRoute = None
            n.isLinkedToStart = False
            n.isLinkedToFinish = False

        print(f"    Tmax x{mult:.2f} (+{(mult-1)*100:.0f}%)...",
              end='', flush=True)
        pts = run_regulator_at_tmax(
            nodes, fleet_size, route_max_cost, mult,
            STEP_SIZE, EPSILON, MAX_ITER)
        all_points.extend(pts)
        print(f" {len(pts)} iters, final gap={pts[-1]['gap']:.3f}, "
              f"reward={pts[-1]['reward']:.1f}")

    frontier = pareto_envelope(all_points)
    return all_points, frontier, baseline_gap, baseline_reward, route_max_cost


# ── Plotting ──────────────────────────────────────────────────

def plot_tmax_pareto(instance_name, all_points, frontier,
                     baseline_gap, route_max_cost, ax):
    xs_all = [p['tmax_pct'] for p in all_points]
    ys_all = [p['gap'] for p in all_points]
    xs_fr = [p['tmax_pct'] for p in frontier]
    ys_fr = [p['gap'] for p in frontier]

    # Cloud of all iteration points
    ax.scatter(xs_all, ys_all, color='darkorange', alpha=0.15,
               s=10, zorder=2, label='All iteration points')

    # Pareto frontier
    ax.plot(xs_fr, ys_fr, 'o-', color='darkorange', linewidth=2,
            markersize=6, zorder=4, label='Pareto frontier')

    # Baseline point (Tmax increase = 0%, gap = baseline_gap)
    ax.scatter([0], [baseline_gap], color='red', s=80, zorder=6,
               label=f'Baseline ($|\\Delta_0|={baseline_gap:.3f}$)')

    # Fairness threshold
    ax.axhline(0.10, color='green', linestyle='--',
               linewidth=1.0, alpha=0.8, label='$\\epsilon = 0.10$')
    ax.axvline(0, color='gray', linestyle='--',
               linewidth=0.7, alpha=0.4)

    ax.set_xlabel(
        '$T_{\\max}$ relaxation  (\\% increase over original budget)',
        fontsize=9)
    ax.set_ylabel('Remaining unfairness  $|\\Delta_f|$', fontsize=9)
    ax.set_title(
        f'$T_{{\\max}}$ relaxation frontier --- {instance_name}  '
        f'($|\\Delta_0|={baseline_gap:.3f}$, '
        f'$T_{{\\max}}^{{(0)}}={route_max_cost:.1f}$)',
        fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc='upper right')


# ── Run and save ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pjs_core.add_alpha_arguments(parser)
    pjs_core.configure_alpha(parser.parse_args())

    mode = pjs_core.alpha_mode()
    out_dir = pjs_core.figures_dir()
    per_instance_dir = os.path.join(out_dir, 'pareto_by_instance')
    os.makedirs(per_instance_dir, exist_ok=True)

    n_inst = len(TMAX_INSTANCES)
    ncols = 2
    nrows = (n_inst + 1) // 2
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(8*ncols, 5.5*nrows))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    print(f"Computing Tmax relaxation frontiers for {n_inst} instances...")
    print(f"Tmax multipliers: {TMAX_MULTIPLIERS}")
    print(f"Regulator: step={STEP_SIZE}, max_iter={MAX_ITER}")
    print(f"alpha: {pjs_core.alpha_description()}")

    results = {}
    for idx, inst in enumerate(TMAX_INSTANCES):
        try:
            all_pts, frontier, b_gap, b_rew, tmax0 = \
                compute_tmax_pareto(inst)
            results[inst] = (all_pts, frontier, b_gap, b_rew, tmax0)
            plot_tmax_pareto(inst, all_pts, frontier, b_gap, tmax0,
                             axes[idx])

            # Print frontier table
            print(f"\n  Tmax frontier — {inst}  "
                  f"(baseline gap={b_gap:.3f}, "
                  f"Tmax_0={tmax0:.1f})")
            print(f"  {'TmaxPct%':>9}  {'|Delta_f|':>10}  "
                  f"{'Reward':>8}  {'Iter':>5}")
            for p in frontier:
                print(f"  {p['tmax_pct']:>9.1f}  {p['gap']:>10.4f}  "
                      f"{p['reward']:>8.1f}  {p['iter']:>5}")
        except Exception as e:
            print(f"  ERROR on {inst}: {e}")
            axes[idx].set_visible(False)

    for idx in range(n_inst, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle(
        '$T_{\\max}$ Relaxation Frontiers\n'
        'Ethical Team Orienteering Problem',
        fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_path = os.path.join(out_dir, f'pareto_tmax_{mode}.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"\nSaved: {out_path}")

    # One figure per instance
    for inst, (all_pts, frontier, b_gap, b_rew, tmax0) in results.items():
        fig_i, ax_i = plt.subplots(figsize=(6, 4.5))
        plot_tmax_pareto(inst, all_pts, frontier, b_gap, tmax0, ax_i)
        plt.tight_layout()
        fpath = os.path.join(per_instance_dir, f'pareto_tmax_{inst}_{mode}.png')
        fig_i.savefig(fpath, dpi=200, bbox_inches='tight')
        plt.close(fig_i)
        print(f"Saved: {fpath}")

    print("\nAll done.")


if __name__ == '__main__':
    main()
