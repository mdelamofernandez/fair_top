#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_frontiers_overlay.py — Marginal vs. intersectional efficiency-fairness
frontiers.

What it does
    Reproduces for the Ethical TOP the central figure of Kearns, Neel,
    Roth & Wu (2019), "An Empirical Study of Rich Subgroup Fairness for
    Machine Learning": overlay the Pareto frontier of the MARGINAL audit
    (two groups, regulator.py) and that of the SUBGROUP audit (four groups,
    regulator_subgroups.py) to see whether they are disjoint. In their
    paper the two frontiers are clearly separated; in routing the
    prediction is the opposite because of the spatial contiguity of routes,
    and this figure tests it.

    Each instance contributes one point (reward cost %, final |gap|).
    Columns are located by reading the table header, so the script does
    not depend on a fixed column order.

Input
    <results-dir>/regulator_results.txt             (from regulator.py)
    <results-dir>/regulator_subgroups_results.txt   (from regulator_subgroups.py)

Output
    figures/frontiers_overlay.png   (summary numbers printed to stdout)

Usage (from the repository root)
    python3 plot_frontiers_overlay.py                              # results/alpha_linesearch
    python3 plot_frontiers_overlay.py --results-dir results/fixed_alpha
"""

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pjs_core

EPS = 0.10

TWO_GROUP_FILE = "regulator_results.txt"
FOUR_GROUP_FILE = "regulator_subgroups_results.txt"

# Accepted column names for each quantity, tried in order.
GAP_FINAL_ALIASES = ["GapB", "GapF", "SF_gap", "gapF", "Gap_f", "MaxGapF",
                     "GapFin", "final_gap", "CF_gap"]
COST_ALIASES = ["Rew%", "RewPct", "Cost%", "cost", "Rew_pct"]
GAP_BASE_ALIASES = ["Gap0", "S0_gap", "gap0", "MaxGap0", "base_gap",
                    "C0_gap"]
# If there is no percentage column, the cost is computed from these:
REW0_ALIASES = ["Rew0", "R0", "reward0"]
REWF_ALIASES = ["RewF", "RF", "rewardF"]


def find_header(path):
    """Return (line_index, list_of_columns) of the table header."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.strip().startswith("Instance"):
                return i, line.split()
    raise SystemExit(f"[ERROR] No 'Instance...' header found in {path}")


def pick(cols, aliases, path):
    for a in aliases:
        if a in cols:
            return cols.index(a)
    raise SystemExit(
        f"[ERROR] None of {aliases} found in {path}.\n"
        f"        Available columns: {cols}"
    )


def load(path):
    """Return a list of (cost_pct, final_gap, baseline_gap)."""
    if not os.path.exists(path):
        raise SystemExit(f"[ERROR] {path} does not exist")

    _, cols = find_header(path)
    i_gapf = pick(cols, GAP_FINAL_ALIASES, path)
    i_gap0 = pick(cols, GAP_BASE_ALIASES, path)

    # The cost may already be a percentage column, or must be computed.
    i_cost = i_r0 = i_rf = None
    try:
        i_cost = pick(cols, COST_ALIASES, path)
        mode = f"column '{cols[i_cost]}'"
    except SystemExit:
        i_r0 = pick(cols, REW0_ALIASES, path)
        i_rf = pick(cols, REWF_ALIASES, path)
        mode = (f"computed as ({cols[i_r0]} - {cols[i_rf]}) "
                f"/ {cols[i_r0]} x 100")

    print(f"  {os.path.basename(path)}")
    print(f"    final gap    -> column '{cols[i_gapf]}'")
    print(f"    baseline gap -> column '{cols[i_gap0]}'")
    print(f"    cost         -> {mode}")

    rows, skipped = [], 0
    pat = re.compile(r"^p\d+\.\d+\.[a-z]+\s")
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not pat.match(line):
                continue
            f = line.split()
            try:
                gapf = abs(float(f[i_gapf]))
                gap0 = abs(float(f[i_gap0]))
                if i_cost is not None:
                    cost = float(f[i_cost].rstrip("%"))
                else:
                    r0 = float(f[i_r0])
                    rf = float(f[i_rf])
                    if r0 <= 0.0:      # degenerate instance
                        skipped += 1
                        continue
                    cost = (r0 - rf) / r0 * 100.0
            except (ValueError, IndexError):
                continue
            # Degenerate: no reward and no gap at any point
            if gap0 == 0.0 and gapf == 0.0 and cost == 0.0:
                skipped += 1
                continue
            rows.append((cost, gapf, gap0))
    print(f"    instances used: {len(rows)}  (degenerate skipped: {skipped})")
    return rows


def staircase(points):
    """Lower-left envelope: smallest gap for non-decreasing cost."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    front, best = [], float("inf")
    for c, g in pts:
        if g < best - 1e-12:
            front.append((c, g))
            best = g
    return front


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir',
                        default=os.path.join(pjs_core.RESULTS_DIR, 'alpha_linesearch'),
                        help='folder with the regulator result files '
                             '(default: results/alpha_linesearch)')
    folder = parser.parse_args().results_dir
    two_path = os.path.join(folder, TWO_GROUP_FILE)
    four_path = os.path.join(folder, FOUR_GROUP_FILE)

    print("Reading files and detecting columns:")
    two = load(two_path)
    four = load(four_path)

    two_pts = [(c, g) for c, g, _ in two]
    four_pts = [(c, g) for c, g, _ in four]

    fig, ax = plt.subplots(figsize=(8.2, 5.4))

    ax.scatter([p[0] for p in two_pts], [p[1] for p in two_pts],
               s=13, alpha=0.28, color="#1f77b4",
               label="Two-group audit (marginal)")
    ax.scatter([p[0] for p in four_pts], [p[1] for p in four_pts],
               s=13, alpha=0.28, color="#d62728", marker="^",
               label="Four-group audit (intersectional)")

    f2 = staircase(two_pts)
    f4 = staircase(four_pts)
    if f2:
        ax.step([p[0] for p in f2], [p[1] for p in f2], where="post",
                color="#1f77b4", lw=2.1, label="Marginal frontier")
    if f4:
        ax.step([p[0] for p in f4], [p[1] for p in f4], where="post",
                color="#d62728", lw=2.1, ls="--",
                label="Intersectional frontier")

    ax.axhline(EPS, color="green", ls=":", lw=1.6,
               label=fr"$\epsilon = {EPS:.2f}$")

    ax.set_xlabel("Reward cost (% of baseline reward)")
    ax.set_ylabel(r"Remaining gap  $|\Delta_f|$")
    ax.set_title("Marginal vs intersectional fairness frontiers")
    ax.legend(fontsize=9, framealpha=0.92)
    ax.grid(alpha=0.25)
    ax.set_ylim(bottom=-0.02)

    out = os.path.join(pjs_core.figures_dir(), "frontiers_overlay.png")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    print(f"\nSaved: {out}")

    # ---- Summary numbers --------------------------------------------
    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("\nSummary:")
    print(f"  mean final gap, two groups    : {mean([g for _, g in two_pts]):.4f}")
    print(f"  mean final gap, four groups   : {mean([g for _, g in four_pts]):.4f}")
    print(f"  mean cost, two groups         : {mean([c for c, _ in two_pts]):.2f}%")
    print(f"  mean cost, four groups        : {mean([c for c, _ in four_pts]):.2f}%")
    print(f"  below epsilon, two groups     : "
          f"{sum(1 for _, g in two_pts if g <= EPS)}/{len(two_pts)}")
    print(f"  below epsilon, four groups    : "
          f"{sum(1 for _, g in four_pts if g <= EPS)}/{len(four_pts)}")


if __name__ == "__main__":
    main()
