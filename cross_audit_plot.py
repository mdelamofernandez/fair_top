#!/usr/bin/env python3
"""
cross_audit_plot.py — Figura del cross-audit.

Tres ECDFs del gap maximo entre los cuatro subgrupos, medido siempre
con LA MISMA metrica, bajo tres regimenes:

  - sin regular
  - regulador de dos grupos  (paridad marginal)
  - regulador de cuatro grupos (paridad de subgrupo)

La vertical en epsilon corta cada curva en la fraccion de instancias
que alcanzan paridad de subgrupo bajo ese regimen. Esa es la lectura:
regular sobre dos grupos casi nunca basta.

USO
    cd ~/THESIS_TEST
    source .venv/bin/activate
    python3 cross_audit_plot.py

SALIDA
    pareto_plots/cross_audit.png
"""

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 0.10
INFILE = "cross_audit_results.txt"

SERIES = [
    ("Sub0",   "Unregulated",                    "#7f7f7f", ":"),
    ("SubB|2", "Two-group regulator (marginal)",  "#1f77b4", "-"),
    ("SubB|4", "Four-group regulator (subgroup)", "#d62728", "--"),
]


def load():
    hdr, cols = None, {}
    lines = open(INFILE, encoding="utf-8", errors="replace").readlines()
    for line in lines:
        if line.strip().startswith("Instance"):
            hdr = line.split()
            break
    if hdr is None:
        raise SystemExit(f"[ERROR] sin cabecera en {INFILE}")
    for key, _, _, _ in SERIES:
        if key not in hdr:
            raise SystemExit(f"[ERROR] falta la columna {key}. Hay: {hdr}")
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
    data = load()
    fig, ax = plt.subplots(figsize=(7.8, 5.1))

    print("Fraccion que alcanza paridad de subgrupo:")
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
              f"   (media {sum(xs)/n:.4f})")

    ax.axvline(EPS, color="green", ls=":", lw=1.8,
               label=fr"tolerance $\epsilon = {EPS:.2f}$")

    ax.set_xlabel(r"Maximum gap across the four subgroups")
    ax.set_ylabel("Cumulative fraction of instances")
    ax.set_title("Does marginal parity imply subgroup parity?")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.95)
    ax.grid(alpha=0.25)

    os.makedirs("pareto_plots", exist_ok=True)
    out = "pareto_plots/cross_audit.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    print(f"\nGuardado: {out}")


if __name__ == "__main__":
    main()
