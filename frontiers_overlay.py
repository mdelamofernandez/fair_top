#!/usr/bin/env python3
"""
frontiers_overlay.py — Marginal vs intersectional Pareto frontiers.

Reproduce, para el Ethical TOP, la figura central de
Kearns, Neel, Roth & Wu (2018), "An Empirical Study of Rich Subgroup
Fairness for Machine Learning": superponer la frontera de Pareto del
audit MARGINAL (dos grupos) y la del audit SUBGROUP (cuatro grupos)
para ver si estan disjuntas.

En su paper las dos fronteras salen claramente separadas: imponer solo
equidad marginal deja injusticia de subgrupo sustancial. En routing la
prediccion es la contraria, por la contiguidad espacial de las rutas,
y esta figura la contrasta.

USO
    cd ~/THESIS_TEST
    source .venv/bin/activate
    python3 frontiers_overlay.py

    # si los ficheros estan en otra carpeta:
    python3 frontiers_overlay.py resultados/alpha_linesearch

SALIDA
    pareto_plots/frontiers_overlay.png

El script detecta las columnas leyendo la cabecera, asi que no depende
de que el orden sea uno concreto. Si no encuentra una columna, te dice
cuales ha visto y paras ahi.
"""

import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 0.10

TWO_GROUP_FILE = "regulator_results_v3.txt"
FOUR_GROUP_FILE = "regulator_subgroups_results.txt"

# Nombres alternativos aceptados para cada magnitud. Se prueban en orden.
GAP_FINAL_ALIASES = ["GapB", "GapF", "SF_gap", "gapF", "Gap_f", "MaxGapF",
                     "GapFin", "final_gap", "CF_gap"]
COST_ALIASES = ["Rew%", "RewPct", "Cost%", "cost", "Rew_pct"]
GAP_BASE_ALIASES = ["Gap0", "S0_gap", "gap0", "MaxGap0", "base_gap",
                    "C0_gap"]
# Si no hay columna de porcentaje, el coste se calcula a partir de estas:
REW0_ALIASES = ["Rew0", "R0", "reward0"]
REWF_ALIASES = ["RewF", "RF", "rewardF"]


def find_header(path):
    """Devuelve (indice_de_linea, lista_de_columnas) de la cabecera."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.strip().startswith("Instance"):
                return i, line.split()
    raise SystemExit(f"[ERROR] No encuentro cabecera 'Instance...' en {path}")


def pick(cols, aliases, path):
    for a in aliases:
        if a in cols:
            return cols.index(a)
    raise SystemExit(
        f"[ERROR] En {path} no encuentro ninguna de {aliases}.\n"
        f"        Columnas disponibles: {cols}\n"
        f"        Anade el nombre correcto a la lista de alias arriba."
    )


def load(path):
    """Devuelve lista de (coste_pct, gap_final, gap_base)."""
    if not os.path.exists(path):
        raise SystemExit(f"[ERROR] No existe {path}")

    _, cols = find_header(path)
    i_gapf = pick(cols, GAP_FINAL_ALIASES, path)
    i_gap0 = pick(cols, GAP_BASE_ALIASES, path)

    # El coste puede venir ya en porcentaje, o haber que calcularlo.
    i_cost = i_r0 = i_rf = None
    try:
        i_cost = pick(cols, COST_ALIASES, path)
        modo = f"columna '{cols[i_cost]}'"
    except SystemExit:
        i_r0 = pick(cols, REW0_ALIASES, path)
        i_rf = pick(cols, REWF_ALIASES, path)
        modo = (f"calculado como ({cols[i_r0]} - {cols[i_rf]}) "
                f"/ {cols[i_r0]} x 100")

    print(f"  {os.path.basename(path)}")
    print(f"    gap final -> columna '{cols[i_gapf]}'")
    print(f"    gap base  -> columna '{cols[i_gap0]}'")
    print(f"    coste     -> {modo}")

    rows, saltadas = [], 0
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
                    if r0 <= 0.0:      # instancia degenerada
                        saltadas += 1
                        continue
                    cost = (r0 - rf) / r0 * 100.0
            except (ValueError, IndexError):
                continue
            # Degeneradas: sin recompensa y sin brecha en ningun momento
            if gap0 == 0.0 and gapf == 0.0 and cost == 0.0:
                saltadas += 1
                continue
            rows.append((cost, gapf, gap0))
    print(f"    instancias usadas: {len(rows)}  (degeneradas descartadas: {saltadas})")
    return rows


def staircase(points):
    """Envolvente inferior-izquierda: menor gap por coste no decreciente."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    front, best = [], float("inf")
    for c, g in pts:
        if g < best - 1e-12:
            front.append((c, g))
            best = g
    return front


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    two_path = os.path.join(folder, TWO_GROUP_FILE)
    four_path = os.path.join(folder, FOUR_GROUP_FILE)

    print("Leyendo ficheros y detectando columnas:")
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

    os.makedirs("pareto_plots", exist_ok=True)
    out = "pareto_plots/frontiers_overlay.png"
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    print(f"\nGuardado: {out}")

    # ---- Numeros para el texto de la memoria -------------------------
    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    print("\nPara el parrafo que acompana a la figura:")
    print(f"  gap final medio, dos grupos    : {mean([g for _, g in two_pts]):.4f}")
    print(f"  gap final medio, cuatro grupos : {mean([g for _, g in four_pts]):.4f}")
    print(f"  coste medio, dos grupos        : {mean([c for c, _ in two_pts]):.2f}%")
    print(f"  coste medio, cuatro grupos     : {mean([c for c, _ in four_pts]):.2f}%")
    print(f"  bajo epsilon, dos grupos       : "
          f"{sum(1 for _, g in two_pts if g <= EPS)}/{len(two_pts)}")
    print(f"  bajo epsilon, cuatro grupos    : "
          f"{sum(1 for _, g in four_pts if g <= EPS)}/{len(four_pts)}")


if __name__ == "__main__":
    main()
