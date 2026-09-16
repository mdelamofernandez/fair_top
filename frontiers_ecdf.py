#!/usr/bin/env python3
"""
frontiers_ecdf.py — Version legible de la comparacion marginal vs
interseccional.

El scatter con las dos nubes no comunica: se solapan, hay una franja
densa en coste cero, y las dos envolventes quedan casi pegadas. Lo que
de verdad difiere entre las dos auditorias no es la envolvente (el
record) sino la DISTRIBUCION (la masa).

Una ECDF lo enseña sin ambiguedad: para cada valor del gap final, que
fraccion de instancias queda por debajo. La vertical en epsilon corta
cada curva en el porcentaje de instancias que cumplen el criterio.

USO
    cd ~/THESIS_TEST
    source .venv/bin/activate
    python3 frontiers_ecdf.py figura_fronteras

SALIDA
    pareto_plots/audit_ecdf.png
"""

import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 0.10

FILES = [
    ("regulator_results_v3.txt", "Two-group audit (marginal)",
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
        raise SystemExit(f"[ERROR] sin cabecera en {path}")

    def pick(aliases):
        for a in aliases:
            if a in hdr:
                return hdr.index(a)
        raise SystemExit(f"[ERROR] {aliases} no estan en {hdr}")

    ig, i0, ir = pick(GAP_ALIASES), pick(GAP0_ALIASES), pick(REW0_ALIASES)
    pat = re.compile(r"^p\d+\.\d+\.[a-z]+\s")
    gaps = []
    for line in lines:
        if not pat.match(line):
            continue
        f = line.split()
        try:
            if float(f[ir]) <= 0.0:      # degenerada
                continue
            gaps.append(abs(float(f[ig])))
        except (ValueError, IndexError):
            continue
    return gaps


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    fig, ax = plt.subplots(figsize=(7.6, 5.0))

    print("Fraccion de instancias que alcanzan la tolerancia:")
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
              f"   (media {sum(gaps)/n:.3f})")

    ax.axvline(EPS, color="green", ls=":", lw=1.8,
               label=fr"tolerance $\epsilon = {EPS:.2f}$")

    ax.set_xlabel(r"Residual service-rate gap  $|\Delta_f|$")
    ax.set_ylabel("Cumulative fraction of instances")
    ax.set_title("Attainability of parity under two audit regimes")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
    ax.grid(alpha=0.25)

    os.makedirs("pareto_plots", exist_ok=True)
    out = "pareto_plots/audit_ecdf.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    print(f"\nGuardado: {out}")


if __name__ == "__main__":
    main()
