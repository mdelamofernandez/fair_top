#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures.py — Remaining thesis figures, following the visual idioms of
Agarwal et al. (2018) and Kearns et al. (2018/2019).

What it does
    fig1  gap_histogram.png   distribution of the baseline |Delta| (all instances)
    fig2  gap_by_set.png      small multiples: one panel per benchmark set
    fig3  convergence.png     trajectories of the Regulator-Oracle loop
    fig4  hfrontier.png       Pareto staircase + lower convex envelope
                              (randomised mixtures of plans)
    fig5  instance_map.png    map of one instance, baseline vs. regulated

    fig1 and fig2 read the baseline audit produced by all_instances.py.
    fig3-fig5 run the two-group regulator directly with the fixed alpha of
    pjs_core (0.7 by default); they do not use the alpha line search.

Input
    <results-dir>/all_instances_results.txt   (fig1, fig2; from all_instances.py)

Output
    figures/gap_histogram.png, gap_by_set.png, convergence.png,
    hfrontier.png, instance_map.png

Usage (from the repository root)
    python3 make_figures.py                  # all five figures
    python3 make_figures.py 3 4              # only figures 3 and 4
    python3 make_figures.py --results-dir results/fixed_alpha 1 2
"""

import argparse
import math
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pjs_core
from pjs_core import DATA_DIR, read_instance, run_pjs, visited_ids

OUT = pjs_core.FIGURES_DIR
EPS = 0.10
ETA = 10.0
MAXIT = 50
RURAL_Q = 0.7

# Baseline audit read by fig1 and fig2 (set from --results-dir in main()).
BASELINE_FILE = os.path.join(pjs_core.RESULTS_DIR, 'alpha_linesearch',
                             'all_instances_results.txt')

plt.rcParams.update({'font.size': 9, 'axes.grid': True,
                     'grid.alpha': .25, 'figure.dpi': 200})


# ======================================================================
#  Utilities: groups, service rates, regulator loop
# ======================================================================
def assign_groups(nodes):
    start = nodes[0]
    cust = nodes[1:-1]
    d = sorted(((n, math.hypot(n.x - start.x, n.y - start.y)) for n in cust),
               key=lambda t: t[1])
    cut = int(len(d) * RURAL_Q)
    for i, (n, _) in enumerate(d):
        n.group = 'urban' if i < cut else 'rural'
    return cust


def rates(sol, cust, finish_id):
    vis = visited_ids(sol, finish_id)
    st = {g: [0.0, 0.0] for g in ('urban', 'rural')}
    for n in cust:
        st[n.group][0] += n.demand
        if n.ID in vis:
            st[n.group][1] += n.demand
    return tuple(st[g][1] / st[g][0] if st[g][0] > 0 else 0.0
                 for g in ('urban', 'rural'))


def regulator_history(name, folder=DATA_DIR, eta=ETA, eps=EPS, maxit=MAXIT):
    """Run the loop and return the full trajectory."""
    nodes, fleet_size, tmax = read_instance(name, folder)
    cust = assign_groups(nodes)
    fid = nodes[-1].ID
    lam = {'urban': 0.0, 'rural': 0.0}
    hist = []
    for t in range(maxit):
        rw = {n.ID: n.demand + lam[n.group] for n in cust}
        sol = run_pjs(nodes, fleet_size, tmax, rewards=rw)
        su, sr = rates(sol, cust, fid)
        hist.append({'it': t, 'gap': su - sr, 'reward': sol.demand,
                     'lam_u': lam['urban'], 'lam_r': lam['rural']})
        if abs(su - sr) <= eps:
            break
        best = max(su, sr)
        for g, r in (('urban', su), ('rural', sr)):
            if best - r > eps:
                lam[g] += eta * (best - r)
    return hist


def lower_convex_hull(pts):
    """Lower-left convex envelope of a cloud (x = cost, y = |gap|).

    Rationale: a policy that runs plan A with probability alpha and plan B
    with probability 1 - alpha has cost and service rates equal to the
    convex combination of both (Agarwal et al., construction over
    Delta(H)). Every segment between two points is therefore attainable,
    and the true frontier is the convex envelope, not the Pareto staircase.
    """
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            # non-clockwise turn -> drop the middle point
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    # keep only the decreasing part (the useful one)
    out, best = [], float('inf')
    for x, y in hull:
        if y < best - 1e-12:
            out.append((x, y))
            best = y
    return out


# ======================================================================
#  FIG 1 — global histogram
# ======================================================================
def read_baseline(path=None):
    path = path or BASELINE_FILE
    gaps, sets = [], []
    pat = re.compile(r'^(p(\d)\.\d\.\w+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+'
                     r'([\d.]+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([-\d.]+)')
    for line in open(path):
        m = pat.match(line)
        if m and float(m.group(6)) > 0:      # group 6 = Reward (skips degenerate)
            gaps.append(abs(float(m.group(10))))  # group 10 = Gap
            sets.append(int(m.group(2)))
    return np.array(gaps), np.array(sets)


def fig1():
    gaps, _ = read_baseline()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(gaps, bins=30, color='#4C72B0', edgecolor='white')
    ax.axvline(EPS, color='green', ls='--', lw=1.5, label=r'$\epsilon=0.10$')
    ax.axvline(gaps.mean(), color='crimson', lw=1.5,
               label=f'mean = {gaps.mean():.3f}')
    ax.set_xlabel(r'Baseline absolute gap  $|\Delta^{(0)}|$')
    ax.set_ylabel('Instances')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{OUT}/gap_histogram.png')
    print(f"  fig1 -> {OUT}/gap_histogram.png  ({len(gaps)} instances)")


# ======================================================================
#  FIG 2 — grid by benchmark set  [small multiples]
# ======================================================================
def fig2():
    gaps, sets = read_baseline()
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        s = k + 1
        if s > 7:
            ax.axis('off')
            continue
        g = gaps[sets == s]
        ax.hist(g, bins=np.linspace(0, 1, 21), color='#4C72B0',
                edgecolor='white')
        ax.axvline(EPS, color='green', ls='--', lw=1.2)
        viol = 100 * (np.abs(g) > EPS).mean() if len(g) else 0
        ax.set_title(f'set p{s}   ($n={len(g)}$, {viol:.0f}\\% violate)',
                     fontsize=9)
        if k >= 3:
            ax.set_xlabel(r'$|\Delta^{(0)}|$')
        if k % 4 == 0:
            ax.set_ylabel('instances')
    fig.suptitle('Baseline disparity by benchmark set', fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/gap_by_set.png')
    print(f"  fig2 -> {OUT}/gap_by_set.png")


# ======================================================================
#  FIG 3 — loop trajectories
# ======================================================================
def fig3(instances=('p3.3.q', 'p3.4.n', 'p5.4.q', 'p1.3.i')):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    cmap = plt.get_cmap('viridis')
    for i, name in enumerate(instances):
        try:
            h = regulator_history(name)
        except Exception as e:
            print(f"    (skipping {name}: {e})")
            continue
        it = [d['it'] for d in h]
        gp = [abs(d['gap']) for d in h]
        rw = [d['reward'] for d in h]
        c = cmap(i / max(1, len(instances) - 1))
        axes[0].plot(it, gp, 'o-', ms=3, color=c, label=name)
        axes[1].plot(it, np.array(rw) / rw[0], 'o-', ms=3, color=c)
        axes[2].plot(np.array(rw) / rw[0], gp, '-', lw=.8, color=c, alpha=.6)
        axes[2].scatter(np.array(rw) / rw[0], gp, c=it, cmap='viridis',
                        s=14, zorder=3)
    axes[0].axhline(EPS, color='green', ls='--', lw=1.2)
    axes[0].set_xlabel('iteration $t$')
    axes[0].set_ylabel(r'$|\Delta^{(t)}|$')
    axes[0].set_title('Fairness violation')
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel('iteration $t$')
    axes[1].set_ylabel('reward / baseline reward')
    axes[1].set_title('Efficiency')
    axes[2].axhline(EPS, color='green', ls='--', lw=1.2)
    axes[2].set_xlabel('reward / baseline reward')
    axes[2].set_ylabel(r'$|\Delta^{(t)}|$')
    axes[2].set_title('Trajectory (colour = iteration)')
    fig.tight_layout()
    fig.savefig(f'{OUT}/convergence.png')
    print(f"  fig3 -> {OUT}/convergence.png")


# ======================================================================
#  FIG 4 — H-frontier: Pareto staircase + convex envelope
# ======================================================================
ETAS = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100]


def fig4(instances=('p3.3.q', 'p7.4.n', 'p5.4.q')):
    fig, axes = plt.subplots(1, len(instances),
                             figsize=(4.2 * len(instances), 3.8))
    if len(instances) == 1:
        axes = [axes]
    for ax, name in zip(axes, instances):
        pts = []
        r0 = None
        for eta in ETAS:
            try:
                h = regulator_history(name, eta=eta, eps=0.001, maxit=80)
            except Exception as e:
                print(f"    (skipping {name}: {e})")
                break
            if r0 is None:
                r0 = h[0]['reward']
            for d in h:
                cost = 100 * (r0 - d['reward']) / r0 if r0 else 0
                pts.append((cost, abs(d['gap'])))
        if not pts:
            continue
        x_vals = [p[0] for p in pts]
        y_vals = [p[1] for p in pts]
        ax.scatter(x_vals, y_vals, s=8, color='#AEC7E8', alpha=.6,
                   label='all iterates')
        # Pareto staircase
        st, best = [], float('inf')
        for x, y in sorted(pts):
            if y < best - 1e-12:
                st.append((x, y))
                best = y
        if st:
            ax.plot([p[0] for p in st], [p[1] for p in st], 's-',
                    ms=4, lw=1.2, color='#4C72B0', label='Pareto staircase')
        hull = lower_convex_hull(pts)
        if len(hull) > 1:
            ax.plot([p[0] for p in hull], [p[1] for p in hull], 'o--',
                    ms=5, lw=1.8, color='crimson',
                    label='convex envelope (mixtures)')
        ax.axhline(EPS, color='green', ls='--', lw=1.2)
        ax.axvline(0, color='grey', ls=':', lw=1)
        ax.set_title(name)
        ax.set_xlabel(r'reward cost (\%)')
        ax.set_ylabel(r'$|\Delta_f|$')
        ax.legend(fontsize=7)
    fig.suptitle('Efficiency--fairness frontier over randomised mixtures',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/hfrontier.png')
    print(f"  fig4 -> {OUT}/hfrontier.png")


# ======================================================================
#  FIG 5 — map of one instance (the conceptual figure)
# ======================================================================
def draw_solution(ax, nodes, sol, cust, title):
    start, finish = nodes[0], nodes[-1]
    vis = visited_ids(sol, finish.ID)
    for n in cust:
        col = '#4C72B0' if n.group == 'urban' else '#C44E52'
        ax.scatter(n.x, n.y, s=22 + 1.4 * n.demand,
                   facecolor=col if n.ID in vis else 'none',
                   edgecolor=col, lw=1.1, zorder=3)
    for r in sol.routes:
        xs = [r.edges[0].origin.x] + [e.end.x for e in r.edges]
        ys = [r.edges[0].origin.y] + [e.end.y for e in r.edges]
        ax.plot(xs, ys, '-', lw=1.1, color='#555555', alpha=.8, zorder=2)
    ax.scatter([start.x], [start.y], marker='s', s=90, color='black', zorder=4)
    ax.scatter([finish.x], [finish.y], marker='D', s=70, color='black', zorder=4)
    ax.set_title(title, fontsize=10)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])


def fig5(name='p3.3.q'):
    # baseline
    nodes, fleet_size, tmax = read_instance(name)
    cust = assign_groups(nodes)
    sol0 = run_pjs(nodes, fleet_size, tmax)
    su0, sr0 = rates(sol0, cust, nodes[-1].ID)
    # regulated: best iterate
    h = regulator_history(name)
    best = min(h, key=lambda d: abs(d['gap']))
    nodes2, fleet_size2, tmax2 = read_instance(name)
    cust2 = assign_groups(nodes2)
    rw = {n.ID: n.demand + (best['lam_u'] if n.group == 'urban'
                            else best['lam_r']) for n in cust2}
    sol1 = run_pjs(nodes2, fleet_size2, tmax2, rewards=rw)
    su1, sr1 = rates(sol1, cust2, nodes2[-1].ID)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.6))
    draw_solution(ax[0], nodes, sol0, cust,
                  f'Baseline   $\\Delta={su0-sr0:+.3f}$')
    draw_solution(ax[1], nodes2, sol1, cust2,
                  f'Regulated   $\\Delta={su1-sr1:+.3f}$')
    from matplotlib.lines import Line2D
    ax[1].legend(handles=[
        Line2D([], [], marker='o', ls='', mfc='#4C72B0', mec='#4C72B0',
               label='Urban, visited'),
        Line2D([], [], marker='o', ls='', mfc='none', mec='#4C72B0',
               label='Urban, unvisited'),
        Line2D([], [], marker='o', ls='', mfc='#C44E52', mec='#C44E52',
               label='Rural, visited'),
        Line2D([], [], marker='o', ls='', mfc='none', mec='#C44E52',
               label='Rural, unvisited'),
        Line2D([], [], marker='s', ls='', color='black', label='Depots')],
        fontsize=7, loc='best')
    fig.suptitle(f'Instance {name}: routing plan before and after regulation',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{OUT}/instance_map.png')
    print(f"  fig5 -> {OUT}/instance_map.png")


# ======================================================================
def main():
    global BASELINE_FILE
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('figures', nargs='*', choices=['1', '2', '3', '4', '5'],
                        help='figure numbers to build (default: all)')
    parser.add_argument('--results-dir',
                        default=os.path.join(pjs_core.RESULTS_DIR, 'alpha_linesearch'),
                        help='folder with all_instances_results.txt, used by '
                             'fig1 and fig2 (default: results/alpha_linesearch)')
    args = parser.parse_args()
    BASELINE_FILE = os.path.join(args.results_dir, 'all_instances_results.txt')
    pjs_core.figures_dir()

    which = args.figures or ['1', '2', '3', '4', '5']
    for k in which:
        try:
            {'1': fig1, '2': fig2, '3': fig3, '4': fig4, '5': fig5}[k]()
        except FileNotFoundError as e:
            print(f"  fig{k}: missing input file -> {e}")
        except Exception as e:
            print(f"  fig{k}: ERROR -> {type(e).__name__}: {e}")
    print("\nDone.")


if __name__ == '__main__':
    main()
