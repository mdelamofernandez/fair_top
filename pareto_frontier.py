#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pareto_frontier.py — Reward-cost vs. fairness Pareto frontiers for
selected instances.

What it does
    For each step size eta in STEP_SIZES, the two-group Regulator-Oracle
    loop runs for up to MAX_ITER iterations with a very tight stopping
    tolerance, and EVERY iteration t contributes the point

        (reward_cost_pct, |Delta_t|)

    where reward_cost_pct = 100 * (baseline_reward - reward_t) / baseline_reward
    and |Delta_t| = |S_urban - S_rural|. The Pareto frontier is the
    lower-left envelope of all points: those for which no other point has
    both lower cost and lower gap. This follows Kearns et al. (2018), Fig. 3
    (all (epsilon_t, gamma_t) pairs) and Agarwal et al. (2018), Fig. 1.

    With --alpha-linesearch, alpha is re-selected by line search at every
    iteration (see pjs_core.run_pjs_from_modified).

Output
    figures/pareto_all_<mode>.png                     (all instances, one panel each)
    figures/pareto_by_instance/pareto_<inst>_<mode>.png  (one figure per instance)
    The frontier tables are printed to stdout.
    <mode> is alpha_linesearch or fixed_alpha.

Usage (from the repository root)
    python3 pareto_frontier.py --alpha-linesearch   # setting used in the theses
    python3 pareto_frontier.py                      # fixed alpha = 0.7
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
# Many step sizes -> dense frontier
STEP_SIZES = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100]

EPSILON_STOP = 0.001   # very tight: do not stop early, collect all points
MAX_ITER = 80          # more iterations -> more points per run

PARETO_INSTANCES = [
    'p3.3.q',   # N=31, M=3, baseline gap=0.414
    'p3.4.n',   # N=31, M=4, baseline gap=0.932 — resistant case
    'p7.3.q',   # N=100, M=3, baseline gap=0.206 — rural-favored
    'p7.4.n',   # N=100, M=4, baseline gap=0.396
    'p2.2.i',   # N=19, M=2, baseline gap=1.000 — maximum gap
    'p5.4.q',   # N=64, M=4, baseline gap=0.497
]


def load_with_groups(instance_name):
    """Read an instance and label customers Urban/Rural (70/30 by distance)."""
    nodes, fleet_size, route_max_cost = read_instance(instance_name, DATA_DIR)
    start = nodes[0]
    customers = nodes[1:-1]
    dists = sorted([(n, math.sqrt((n.x-start.x)**2+(n.y-start.y)**2))
                    for n in customers], key=lambda x: x[1])
    cutoff = int(len(dists) * 0.7)
    for idx, (n, _) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'
    return nodes, fleet_size, route_max_cost


def service_rates(sol, customers, finish_id):
    visited = {e.end.ID for r in sol.routes for e in r.edges
               if e.end.ID != finish_id}
    stats = {g: {'t': 0., 'c': 0.} for g in ('urban', 'rural')}
    for n in customers:
        stats[n.group]['t'] += n.demand
        if n.ID in visited:
            stats[n.group]['c'] += n.demand
    s_urban = stats['urban']['c']/stats['urban']['t'] if stats['urban']['t'] else 0
    s_rural = stats['rural']['c']/stats['rural']['t'] if stats['rural']['t'] else 0
    return s_urban, s_rural


# ── Collect ALL iteration points for one step size ────────────

def collect_points(instance_name, step_size,
                   baseline_reward, epsilon_stop, max_iter):
    """
    Run the regulator loop and return a list of (reward_cost_pct, |Delta_t|)
    for every iteration t, including t=0 (baseline).
    """
    nodes, fleet_size, route_max_cost = load_with_groups(instance_name)
    finish = nodes[-1]
    customers = nodes[1:-1]

    lambdas = {'urban': 0., 'rural': 0.}
    for n in customers:
        n.modified_demand = n.demand

    points = []
    for t in range(max_iter):
        sol = run_pjs(nodes, fleet_size, route_max_cost)
        s_urban, s_rural = service_rates(sol, customers, finish.ID)
        gap = abs(s_urban - s_rural)
        rew = sol.demand
        cost_pct = 100.0 * (baseline_reward - rew) / baseline_reward \
            if baseline_reward > 0 else 0.0
        points.append({'iter': t, 'reward': rew,
                       'cost_pct': cost_pct, 'gap': gap,
                       'step': step_size})

        if gap <= epsilon_stop:
            break

        best = max(s_urban, s_rural)
        for g, r in [('urban', s_urban), ('rural', s_rural)]:
            if best - r > epsilon_stop:
                lambdas[g] += step_size * (best - r)
        for n in customers:
            n.modified_demand = n.demand + lambdas[n.group]

    return points


# ── Pareto envelope ───────────────────────────────────────────

def pareto_envelope(all_points):
    """
    Given a list of (x, y) dicts, return the lower-left Pareto frontier:
    points where no other point has strictly lower x AND strictly lower y.
    Sorted by x ascending.
    """
    pts = sorted(all_points, key=lambda p: p['cost_pct'])
    frontier = []
    min_y = float('inf')
    for p in pts:
        if p['gap'] < min_y:
            frontier.append(p)
            min_y = p['gap']
    return frontier


# ── Main computation ──────────────────────────────────────────

def compute_pareto(instance_name):
    print(f"\n  [{instance_name}] getting baseline reward...")
    # Baseline reward (no bounties, one iteration)
    nodes, fleet_size, route_max_cost = load_with_groups(instance_name)
    finish = nodes[-1]
    customers = nodes[1:-1]
    for n in customers:
        n.modified_demand = n.demand
    baseline_sol = run_pjs(nodes, fleet_size, route_max_cost)
    baseline_reward = baseline_sol.demand
    s_urban_0, s_rural_0 = service_rates(baseline_sol, customers, finish.ID)
    baseline_gap = abs(s_urban_0 - s_rural_0)
    print(f"  Baseline: reward={baseline_reward:.1f}, |Delta_0|={baseline_gap:.3f}")

    # Collect points from all step sizes
    all_points = [{'cost_pct': 0.0, 'gap': baseline_gap,
                   'step': 0, 'iter': 0, 'reward': baseline_reward}]

    for step in STEP_SIZES:
        print(f"    step={step}...", end='', flush=True)
        pts = collect_points(instance_name, step,
                             baseline_reward, EPSILON_STOP, MAX_ITER)
        all_points.extend(pts)
        print(f" {len(pts)} points, final gap={pts[-1]['gap']:.3f}")

    frontier = pareto_envelope(all_points)
    return all_points, frontier, baseline_gap, baseline_reward


# ── Plotting ──────────────────────────────────────────────────

def plot_pareto(instance_name, all_points, frontier,
                baseline_gap, ax):
    xs_all = [p['cost_pct'] for p in all_points]
    ys_all = [p['gap'] for p in all_points]
    xs_fr = [p['cost_pct'] for p in frontier]
    ys_fr = [p['gap'] for p in frontier]

    # All intermediate points (light background cloud)
    ax.scatter(xs_all, ys_all, color='steelblue', alpha=0.15,
               s=10, zorder=2, label='All iteration points')

    # Pareto frontier envelope
    ax.plot(xs_fr, ys_fr, 'o-', color='steelblue', linewidth=2,
            markersize=6, zorder=4, label='Pareto frontier')

    # Baseline
    ax.scatter([0], [baseline_gap], color='red', s=80, zorder=6,
               label=f'Baseline ($|\\Delta_0|={baseline_gap:.3f}$)')

    # Fairness threshold
    ax.axhline(0.10, color='green', linestyle='--', linewidth=1.0,
               alpha=0.8, label='$\\epsilon = 0.10$')
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.7, alpha=0.4)

    ax.set_xlabel('Reward cost  (\\% of baseline reward)', fontsize=9)
    ax.set_ylabel('Remaining unfairness  $|\\Delta_f|$', fontsize=9)
    ax.set_title(f'Pareto frontier --- {instance_name}  '
                 f'($|\\Delta_0|={baseline_gap:.3f}$)', fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc='upper right')


# ── Run everything ────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    pjs_core.add_alpha_arguments(parser)
    pjs_core.configure_alpha(parser.parse_args())

    mode = pjs_core.alpha_mode()
    out_dir = pjs_core.figures_dir()
    per_instance_dir = os.path.join(out_dir, 'pareto_by_instance')
    os.makedirs(per_instance_dir, exist_ok=True)

    n_inst = len(PARETO_INSTANCES)
    ncols = 2
    nrows = math.ceil(n_inst / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(8*ncols, 5.5*nrows))
    axes = axes.flatten()

    print(f"Computing Pareto frontiers for {n_inst} instances...")
    print(f"Step sizes: {STEP_SIZES}")
    print(f"Max iterations per run: {MAX_ITER}")
    print(f"alpha: {pjs_core.alpha_description()}")

    for idx, inst in enumerate(PARETO_INSTANCES):
        try:
            all_pts, frontier, b_gap, b_rew = compute_pareto(inst)
            plot_pareto(inst, all_pts, frontier, b_gap, axes[idx])

            # Print frontier table
            print(f"\n  Pareto frontier — {inst}  "
                  f"(baseline gap={b_gap:.3f}, reward={b_rew:.1f})")
            print(f"  {'CostPct':>8}  {'|Delta_f|':>10}  {'Step':>6}  {'Iter':>5}")
            for p in frontier:
                print(f"  {p['cost_pct']:>8.3f}  {p['gap']:>10.4f}  "
                      f"{p['step']:>6}  {p['iter']:>5}")
        except Exception as e:
            print(f"  ERROR on {inst}: {e}")
            axes[idx].set_visible(False)

    for idx in range(n_inst, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Efficiency--Fairness Pareto Frontiers\n'
                 'Ethical Team Orienteering Problem',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_path = os.path.join(out_dir, f'pareto_all_{mode}.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"\nSaved combined figure: {out_path}")

    # One figure per instance
    for idx, inst in enumerate(PARETO_INSTANCES):
        try:
            all_pts, frontier, b_gap, b_rew = compute_pareto(inst)
            fig_i, ax_i = plt.subplots(figsize=(6, 4.5))
            plot_pareto(inst, all_pts, frontier, b_gap, ax_i)
            plt.tight_layout()
            fpath = os.path.join(per_instance_dir, f'pareto_{inst}_{mode}.png')
            fig_i.savefig(fpath, dpi=200, bbox_inches='tight')
            plt.close(fig_i)
            print(f"Saved: {fpath}")
        except Exception as e:
            print(f"  Could not save individual plot for {inst}: {e}")

    print("\nAll done.")


if __name__ == '__main__':
    main()
