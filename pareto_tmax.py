#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 01:22:04 2026

@author: marcosdelamo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pareto_tmax.py
--------------
Computes the Tmax-relaxation Pareto frontier for resistant/partial instances.

MOTIVATION:
  For instances where the reward-based regulator fails (p2.2.i, p3.4.n)
  or only partially succeeds (p7.4.n), the binding constraint is geometric:
  Rural nodes cannot be reached within the original T_max regardless of
  how attractive their modified rewards are.

  This script asks a different question:
    "How much do we need to RELAX the route budget T_max to achieve
     a given fairness level?"

AXES (matching class/paper convention):
  X-axis: T_max relaxation (% increase over original T_max)
          0% = original budget, 50% = 1.5x original budget
  Y-axis: Remaining unfairness |Delta_f| after regulator converges

HOW IT WORKS:
  For each T_max multiplier (e.g. 1.0, 1.1, ..., 2.0):
    - Run the full Regulator-Oracle loop (fixed step_size, max_iter)
    - Record every iteration's (tmax_increase%, |Delta_t|) pair
  Then compute the Pareto envelope of all collected points.

INSTANCES:
  Focus on resistant/partial instances where original Tmax is binding.
  Running on already-effective instances would just show further improvement.

Author: Marcos del Amo
"""

import os
import math
import operator
import matplotlib
matplotlib.use('Agg')   # remove this line or change to 'Qt5Agg' in Spyder
import matplotlib.pyplot as plt
from routing_objects import Node, Edge, Route, Solution

# ── Configuration ─────────────────────────────────────────────
DATA_FOLDER   = 'top-data'
OUTPUT_FOLDER = 'pareto_plots'

# T_max multipliers to sweep
TMAX_MULTIPLIERS = [1.0, 1.05, 1.10, 1.15, 1.20, 1.30,
                    1.40, 1.50, 1.60, 1.75, 2.00]

# Fixed regulator parameters for this experiment
STEP_SIZE  = 10.0
EPSILON    = 0.001    # tight: collect full trajectory
MAX_ITER   = 60

# Instances to analyse:
#   p2.2.i  — complete failure at original Tmax (gap=1.000)
#   p3.4.n  — almost complete failure (gap=0.932)
#   p7.4.n  — partial improvement only (gap=0.396)
#   p3.3.q  — already effective; included for comparison
TMAX_INSTANCES = [
    'p2.2.i',
    'p3.4.n',
    'p7.4.n',
    'p3.3.q',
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
        if n.ID in visited:
            stats[n.group]['c'] += n.demand
    sg1 = (stats['urban']['c'] / stats['urban']['t']
           if stats['urban']['t'] else 0)
    sg0 = (stats['rural']['c'] / stats['rural']['t']
           if stats['rural']['t'] else 0)
    return sg1, sg0


# ── Load instance and assign groups ───────────────────────────

def load_instance(instanceName):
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
    dists = sorted(
        [(n, math.sqrt((n.x-start.x)**2 + (n.y-start.y)**2))
         for n in customers],
        key=lambda x: x[1])
    cutoff = int(len(dists) * 0.7)
    for idx, (n, _) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'
    return nodes, fleetSize, routeMaxCost


# ── Run regulator at a given Tmax and collect all points ──────

def run_regulator_at_tmax(nodes, fleetSize, routeMaxCost,
                           tmax_multiplier, step_size,
                           epsilon, max_iter):
    """
    Run the full regulator loop with routeMaxCost * tmax_multiplier.
    Returns list of dicts with iteration-level results.
    """
    effective_tmax = routeMaxCost * tmax_multiplier
    customers = nodes[1:-1]
    finish    = nodes[-1]

    lambdas = {'urban': 0., 'rural': 0.}
    for n in customers:
        n.modified_demand = n.demand

    points = []
    for t in range(max_iter):
        sol = run_pjs(nodes, fleetSize, effective_tmax)
        sg1, sg0 = service_rates(sol, customers, finish.ID)
        gap = abs(sg1 - sg0)
        points.append({
            'iter'        : t,
            'gap'         : gap,
            'reward'      : sol.demand,
            'tmax_mult'   : tmax_multiplier,
            'tmax_pct'    : (tmax_multiplier - 1.0) * 100.0,
        })

        if gap <= epsilon:
            break

        best = max(sg1, sg0)
        for g, r in [('urban', sg1), ('rural', sg0)]:
            if best - r > epsilon:
                lambdas[g] += step_size * (best - r)
        for n in customers:
            n.modified_demand = n.demand + lambdas[n.group]

    return points


# ── Pareto envelope ───────────────────────────────────────────

def pareto_envelope(all_points):
    """
    Lower-left Pareto frontier in (tmax_pct, gap) space.
    Sort by tmax_pct ascending; keep point only if gap is lower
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

def compute_tmax_pareto(instanceName):
    print(f"\n  [{instanceName}] loading instance...")
    nodes, fleetSize, routeMaxCost = load_instance(instanceName)

    # Baseline (multiplier=1.0, no regulator)
    customers = nodes[1:-1]; finish = nodes[-1]
    for n in customers:
        n.modified_demand = n.demand
    baseline_sol = run_pjs(nodes, fleetSize, routeMaxCost)
    sg1_0, sg0_0 = service_rates(baseline_sol, customers, finish.ID)
    baseline_gap    = abs(sg1_0 - sg0_0)
    baseline_reward = baseline_sol.demand
    print(f"  Baseline: reward={baseline_reward:.1f}, "
          f"|Delta_0|={baseline_gap:.3f}, "
          f"Tmax={routeMaxCost:.1f}")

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
            nodes, fleetSize, routeMaxCost, mult,
            STEP_SIZE, EPSILON, MAX_ITER)
        all_points.extend(pts)
        print(f" {len(pts)} iters, final gap={pts[-1]['gap']:.3f}, "
              f"reward={pts[-1]['reward']:.1f}")

    frontier = pareto_envelope(all_points)
    return all_points, frontier, baseline_gap, baseline_reward, routeMaxCost


# ── Plotting ──────────────────────────────────────────────────

def plot_tmax_pareto(instanceName, all_points, frontier,
                     baseline_gap, routeMaxCost, ax):
    xs_all = [p['tmax_pct'] for p in all_points]
    ys_all = [p['gap']      for p in all_points]
    xs_fr  = [p['tmax_pct'] for p in frontier]
    ys_fr  = [p['gap']      for p in frontier]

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
        f'$T_{{\\max}}$ relaxation frontier --- {instanceName}  '
        f'($|\\Delta_0|={baseline_gap:.3f}$, '
        f'$T_{{\\max}}^{{(0)}}={routeMaxCost:.1f}$)',
        fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, loc='upper right')


# ── Run and save ──────────────────────────────────────────────

n_inst = len(TMAX_INSTANCES)
ncols  = 2
nrows  = (n_inst + 1) // 2
fig, axes = plt.subplots(nrows, ncols,
                          figsize=(8*ncols, 5.5*nrows))
axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

print(f"Computing Tmax relaxation frontiers for {n_inst} instances...")
print(f"Tmax multipliers: {TMAX_MULTIPLIERS}")
print(f"Regulator: step={STEP_SIZE}, max_iter={MAX_ITER}")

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

out_path = os.path.join(OUTPUT_FOLDER, 'pareto_tmax.png')
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print(f"\nSaved: {out_path}")

# Individual PNGs for LaTeX
for inst, (all_pts, frontier, b_gap, b_rew, tmax0) in results.items():
    fig_i, ax_i = plt.subplots(figsize=(6, 4.5))
    plot_tmax_pareto(inst, all_pts, frontier, b_gap, tmax0, ax_i)
    plt.tight_layout()
    fpath = os.path.join(OUTPUT_FOLDER, f'pareto_tmax_{inst}.png')
    fig_i.savefig(fpath, dpi=200, bbox_inches='tight')
    plt.close(fig_i)
    print(f"Saved: {fpath}")

print("\nAll done.")