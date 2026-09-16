#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pareto_frontier.py
------------------
Computes the efficiency-fairness Pareto frontier for selected TOP instances.

HOW IT WORKS:
  For each step_size value, the Regulator-Oracle loop runs for max_iter
  iterations. At EVERY iteration t, we record the pair:
      (reward_cost_pct, |Delta_t|)
  where reward_cost_pct = 100 * (baseline_reward - current_reward) / baseline_reward
  and |Delta_t| = |S_urban - S_rural| at iteration t.

  This gives hundreds of (x, y) points across all step sizes.
  The TRUE Pareto frontier is then the lower-left envelope:
  the set of points where no other point has BOTH lower x AND lower y.

  This matches the methodology in:
    Kearns et al. (2018), Figure 3 — all (epsilon_t, gamma_t) pairs
    Agarwal et al. (2018), Figure 1 — convex envelope of all classifiers

Author: Marcos del Amo
"""

import os
import math
import operator
import matplotlib
matplotlib.use('Agg')      # use 'Qt5Agg' or delete this line in Spyder
import matplotlib.pyplot as plt
import numpy as np
from routing_objects import Node, Edge, Route, Solution

# ── Configuration ─────────────────────────────────────────────
DATA_FOLDER = 'top-data'
OUTPUT_FOLDER = 'pareto_plots'

# Many step sizes → dense frontier
STEP_SIZES = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100]

EPSILON_STOP = 0.001   # very tight: don't stop early, collect all points
MAX_ITER     = 80      # more iterations → more points per run

PARETO_INSTANCES = [
    'p3.3.q',   # N=31, M=3, baseline gap=0.414
    'p3.4.n',   # N=31, M=4, baseline gap=0.932 — resistant case
    'p7.3.q',   # N=100, M=3, baseline gap=0.206 — rural-favored
    'p7.4.n',   # N=100, M=4, baseline gap=0.396
    'p2.2.i',   # N=19, M=2, baseline gap=1.000 — maximum gap
    'p5.4.q',   # N=64, M=4, baseline gap=0.497
]

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
# --- PJS: unica implementacion, en pjs_core.py ---------------------
# El run_pjs local se elimino: descartaba clientes infactibles en el
# paso 1 y ordenaba el paso 4 por el premio real en vez de por p'_i.
from pjs_core import run_pjs_from_modified as run_pjs
from pjs_core import assert_feasible, visited_ids



def service_rates(sol, customers, finish_id):
    visited = {e.end.ID for r in sol.routes for e in r.edges
               if e.end.ID != finish_id}
    stats = {g: {'t': 0., 'c': 0.} for g in ('urban', 'rural')}
    for n in customers:
        stats[n.group]['t'] += n.demand
        if n.ID in visited: stats[n.group]['c'] += n.demand
    sg1 = stats['urban']['c']/stats['urban']['t'] if stats['urban']['t'] else 0
    sg0 = stats['rural']['c']/stats['rural']['t'] if stats['rural']['t'] else 0
    return sg1, sg0


# ── Collect ALL iteration points for one step_size ────────────

def collect_points(instanceName, step_size,
                   baseline_reward, epsilon_stop, max_iter):
    """
    Run the regulator loop and return a list of (reward_cost_pct, |Delta_t|)
    for every iteration t, including t=0 (baseline).
    """
    fname = f'{DATA_FOLDER}/{instanceName}.txt'
    with open(fname) as f:
        i = -3; nodes = []
        for line in f:
            if   i == -3: pass
            elif i == -2: fleetSize    = int(line.split(';')[1])
            elif i == -1: routeMaxCost = float(line.split(';')[1])
            else:
                d = [float(x) for x in line.split(';')]
                nodes.append(Node(i, d[0], d[1], d[2]))
            i += 1

    start, finish = nodes[0], nodes[-1]
    customers = nodes[1:-1]

    dists = sorted([(n, math.sqrt((n.x-start.x)**2+(n.y-start.y)**2))
                    for n in customers], key=lambda x: x[1])
    cutoff = int(len(dists) * 0.7)
    for idx, (n, _) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'

    lambdas = {'urban': 0., 'rural': 0.}
    for n in customers:
        n.modified_demand = n.demand

    points = []
    for t in range(max_iter):
        sol = run_pjs(nodes, fleetSize, routeMaxCost)
        sg1, sg0 = service_rates(sol, customers, finish.ID)
        gap  = abs(sg1 - sg0)
        rew  = sol.demand
        cost_pct = 100.0 * (baseline_reward - rew) / baseline_reward \
                   if baseline_reward > 0 else 0.0
        points.append({'iter': t, 'reward': rew,
                       'cost_pct': cost_pct, 'gap': gap,
                       'step': step_size})

        if gap <= epsilon_stop:
            break

        best = max(sg1, sg0)
        for g, r in [('urban', sg1), ('rural', sg0)]:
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

def compute_pareto(instanceName):
    print(f"\n  [{instanceName}] getting baseline reward...")
    # Get baseline reward (step_size=0, one iteration)
    fname = f'{DATA_FOLDER}/{instanceName}.txt'
    with open(fname) as f:
        i = -3; nodes = []
        for line in f:
            if   i == -3: pass
            elif i == -2: fleetSize    = int(line.split(';')[1])
            elif i == -1: routeMaxCost = float(line.split(';')[1])
            else:
                d = [float(x) for x in line.split(';')]
                nodes.append(Node(i, d[0], d[1], d[2]))
            i += 1
    start, finish = nodes[0], nodes[-1]
    customers = nodes[1:-1]
    dists = sorted([(n, math.sqrt((n.x-start.x)**2+(n.y-start.y)**2))
                    for n in customers], key=lambda x: x[1])
    cutoff = int(len(dists)*0.7)
    for idx, (n, _) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'
    for n in customers:
        n.modified_demand = n.demand
    baseline_sol = run_pjs(nodes, fleetSize, routeMaxCost)
    baseline_reward = baseline_sol.demand
    sg1_0, sg0_0 = service_rates(baseline_sol, customers, finish.ID)
    baseline_gap = abs(sg1_0 - sg0_0)
    print(f"  Baseline: reward={baseline_reward:.1f}, |Delta_0|={baseline_gap:.3f}")

    # Collect points from all step sizes
    all_points = [{'cost_pct': 0.0, 'gap': baseline_gap,
                   'step': 0, 'iter': 0, 'reward': baseline_reward}]

    for step in STEP_SIZES:
        print(f"    step={step}...", end='', flush=True)
        pts = collect_points(instanceName, step,
                             baseline_reward, EPSILON_STOP, MAX_ITER)
        all_points.extend(pts)
        print(f" {len(pts)} points, final gap={pts[-1]['gap']:.3f}")

    frontier = pareto_envelope(all_points)
    return all_points, frontier, baseline_gap, baseline_reward


# ── Plotting ──────────────────────────────────────────────────

def plot_pareto(instanceName, all_points, frontier,
                baseline_gap, ax):
    xs_all = [p['cost_pct'] for p in all_points]
    ys_all = [p['gap']      for p in all_points]
    xs_fr  = [p['cost_pct'] for p in frontier]
    ys_fr  = [p['gap']      for p in frontier]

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
    ax.set_title(f'Pareto frontier --- {instanceName}  '
                 f'($|\\Delta_0|={baseline_gap:.3f}$)', fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc='upper right')
    
# ── Run everything ────────────────────────────────────────────

n_inst = len(PARETO_INSTANCES)
ncols  = 2
nrows  = math.ceil(n_inst / ncols)
fig, axes = plt.subplots(nrows, ncols,
                          figsize=(8*ncols, 5.5*nrows))
axes = axes.flatten()

print(f"Computing Pareto frontiers for {n_inst} instances...")
print(f"Step sizes: {STEP_SIZES}")
print(f"Max iterations per run: {MAX_ITER}")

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

out_path = os.path.join(OUTPUT_FOLDER, 'pareto_all.png')
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print(f"\nSaved combined figure: {out_path}")

# Individual PNGs for LaTeX
for idx, inst in enumerate(PARETO_INSTANCES):
    try:
        all_pts, frontier, b_gap, b_rew = compute_pareto(inst)
        fig_i, ax_i = plt.subplots(figsize=(6, 4.5))
        plot_pareto(inst, all_pts, frontier, b_gap, ax_i)
        plt.tight_layout()
        fpath = os.path.join(OUTPUT_FOLDER, f'pareto_{inst}.png')
        fig_i.savefig(fpath, dpi=200, bbox_inches='tight')
        plt.close(fig_i)
        print(f"Saved: {fpath}")
    except Exception as e:
        print(f"  Could not save individual plot for {inst}: {e}")

print("\nAll done.")