#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_audit_ecdf.py — ECDF comparison of the marginal and intersectional
audits.

What it does
    A scatter of the two clouds (plot_frontiers_overlay.py) is hard to
    read: they overlap, there is a dense band at zero cost, and the two
    envelopes almost coincide. What really differs between the two audits
    is not the envelope but the DISTRIBUTION. This figure plots, for each
    value of the final gap, the fraction of instances at or below it. The
    vertical line at epsilon cuts each curve at the share of instances that
    meet the parity criterion under that audit.

Input
    <results-dir>/regulator_results.txt             (from regulator.py)
    <results-dir>/regulator_subgroups_results.txt   (from regulator_subgroups.py)

Output
    figures/audit_ecdf.png   (shares below epsilon printed to stdout)

Usage (from the repository root)
    python3 plot_audit_ecdf.py                              # results/alpha_linesearch
    python3 plot_audit_ecdf.py --results-dir results/fixed_alpha
"""

import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pjs_core

EPS = 0.10

FILES = [
    ("regulator_results.txt", "Two-group audit (marginal)",
     "#1f77b4", "-"),
    ("regulator_subgroups_results.txt", "Four-group audit (intersectional)",
     "#d62728", "--"),
]

GAP_ALIASES = ["GapB", "GapF", "SF_gap", "gapF", "MaxGapF", "CF_gap"]
GAP0_ALIASES = ["Gap0", "S0_gap", "gap0", "MaxGap0", "C0_gap"]
REW0_ALIASES = ["Rew0", "R0"]


def load_gaps(path):
    hdr = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    for line in lines:
        if line.strip().startswith("Instance"):
            hdr = line.split()
            break
    if hdr is None:
        raise SystemExit(f"[ERROR] no header found in {path}")

    def pick(aliases):
        for a in aliases:
            if a in hdr:
                return hdr.index(a)
        raise SystemExit(f"[ERROR] none of {aliases} found in {hdr}")

    ig, i0, ir = pick(GAP_ALIASES), pick(GAP0_ALIASES), pick(REW0_ALIASES)
    pat = re.compile(r"^p\d+\.\d+\.[a-z]+\s")
    gaps = []
    for line in lines:
        if not pat.match(line):
            continue
        f = line.split()
        try:
            if float(f[ir]) <= 0.0:      # degenerate instance
                continue
            gaps.append(abs(float(f[ig])))
        except (ValueError, IndexError):
            continue
    return gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results-dir',
                        default=os.path.join(pjs_core.RESULTS_DIR, 'alpha_linesearch'),
                        help='folder with the regulator result files '
                             '(default: results/alpha_linesearch)')
    folder = parser.parse_args().results_dir
    fig, ax = plt.subplots(figsize=(7.6, 5.0))

    print("Share of instances within the tolerance:")
    for fname, label, colour, style in FILES:
        gaps = sorted(load_gaps(os.path.join(folder, fname)))
        n = len(gaps)
        ys = [(i + 1) / n for i in range(n)]
        ax.step(gaps, ys, where="post", color=colour, ls=style, lw=2.2,
                label=label)

        below = sum(1 for g in gaps if g <= EPS)
        frac = below / n
        ax.plot([EPS], [frac], "o", color=colour, ms=8, zorder=5)
        ax.annotate(f"{frac*100:.1f}%", xy=(EPS, frac),
                    xytext=(EPS + 0.045, frac - 0.055),
                    color=colour, fontsize=11, fontweight="bold")
        print(f"  {label:38s} {below}/{n} = {frac*100:.1f}%"
              f"   (mean {sum(gaps)/n:.3f})")

    ax.axvline(EPS, color="green", ls=":", lw=1.8,
               label=fr"tolerance $\epsilon = {EPS:.2f}$")

    ax.set_xlabel(r"Residual service-rate gap  $|\Delta_f|$")
    ax.set_ylabel("Cumulative fraction of instances")
    ax.set_title("Attainability of parity under two audit regimes")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
    ax.grid(alpha=0.25)

    out = os.path.join(pjs_core.figures_dir(), "audit_ecdf.png")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
