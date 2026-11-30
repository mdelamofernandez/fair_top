#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_cross_audit.py — Figure of the cross-audit (cross_audit.py).

What it does
    Plots three ECDFs of the maximum gap across the four subgroups, always
    measured with THE SAME metric, under three regimes:

      - unregulated
      - two-group regulator  (marginal parity)
      - four-group regulator (subgroup parity)

    The vertical line at epsilon cuts each curve at the fraction of
    instances that reach subgroup parity under that regime. The reading:
    regulating on two groups is almost never enough.

Input
    <results-dir>/cross_audit_results.txt   (from cross_audit.py)

Output
    figures/cross_audit.png   (shares below epsilon printed to stdout)

Usage (from the repository root)
    python3 plot_cross_audit.py                              # results/alpha_linesearch
    python3 plot_cross_audit.py --results-dir results/fixed_alpha
"""

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pjs_core

EPS = 0.10
INFILE = "cross_audit_results.txt"

SERIES = [
    ("Sub0",   "Unregulated",                    "#7f7f7f", ":"),
    ("SubB|2", "Two-group regulator (marginal)",  "#1f77b4", "-"),
    ("SubB|4", "Four-group regulator (subgroup)", "#d62728", "--"),
]


def load(path):
    hdr, cols = None, {}
    lines = open(path, encoding="utf-8", errors="replace").readlines()
    for line in lines:
        if line.strip().startswith("Instance"):
            hdr = line.split()
            break
    if hdr is None:
        raise SystemExit(f"[ERROR] no header found in {path}")
    for key, _, _, _ in SERIES:
        if key not in hdr:
            raise SystemExit(f"[ERROR] column {key} is missing. Found: {hdr}")
        cols[key] = hdr.index(key)

    data = {k: [] for k in cols}
    pat = re.compile(r"^p\d+\.\d+\.[a-z]+\s")
    for line in lines:
        if not pat.match(line):
            continue
        f = line.split()
        try:
            vals = {k: abs(float(f[i])) for k, i in cols.items()}
        except (ValueError, IndexError):
            continue
        for k, v in vals.items():
            data[k].append(v)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir',
                        default=os.path.join(pjs_core.RESULTS_DIR, 'alpha_linesearch'),
                        help='folder with cross_audit_results.txt '
                             '(default: results/alpha_linesearch)')
    folder = parser.parse_args().results_dir

    data = load(os.path.join(folder, INFILE))
    fig, ax = plt.subplots(figsize=(7.8, 5.1))

    print("Share of instances reaching subgroup parity:")
    for key, label, colour, style in SERIES:
        xs = sorted(data[key])
        n = len(xs)
        ys = [(i + 1) / n for i in range(n)]
        ax.step(xs, ys, where="post", color=colour, ls=style, lw=2.2,
                label=label)

        below = sum(1 for v in xs if v <= EPS)
        frac = below / n
        ax.plot([EPS], [frac], "o", color=colour, ms=8, zorder=5)
        ax.annotate(f"{frac*100:.1f}%", xy=(EPS, frac),
                    xytext=(EPS + 0.04, frac + 0.03),
                    color=colour, fontsize=11, fontweight="bold")
        print(f"  {label:36s} {below:>4}/{n}  = {frac*100:5.1f}%"
              f"   (mean {sum(xs)/n:.4f})")

    ax.axvline(EPS, color="green", ls=":", lw=1.8,
               label=fr"tolerance $\epsilon = {EPS:.2f}$")

    ax.set_xlabel(r"Maximum gap across the four subgroups")
    ax.set_ylabel("Cumulative fraction of instances")
    ax.set_title("Does marginal parity imply subgroup parity?")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
    ax.grid(alpha=0.25)

    out = os.path.join(pjs_core.figures_dir(), "cross_audit.png")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
