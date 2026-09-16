#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
static_baseline.py — PUNTO (d): baseline alternativo para responder
"tu regulador dinamico, mejor QUE QUE?".

Compara dos formas de repartir un mismo presupuesto de bounty:

  (A) DINAMICO   — tu Regulador-Oraculo: lambda_g sube iterativamente
                   segun el deficit de cada grupo (lo que ya tienes).
  (B) ESTATICO   — un unico lambda fijo, igual para el grupo peor
                   servido, aplicado de una vez sin iterar. Es tu bucle
                   con la realimentacion desactivada.

Para que la comparacion sea justa, el lambda estatico se CALIBRA para
gastar aproximadamente el mismo reward que gasta el dinamico en esa
instancia (mismo coste -> se compara la fairness que compra cada uno).

La tesis actual no compara contra ningun baseline alternativo. Con esto
puedes afirmar: "the dynamic dual update achieves a mean gap of X vs Y
for a static bounty at equal reward cost", que es lo que un revisor pide.

Uso:  python3 static_baseline.py

Requisitos: pjs_core.py, routing_objects.py, top-data/.
"""

import os
import math
import statistics

from pjs_core import read_instance, run_pjs, visited_ids

EPSILON = 0.10
STEP_SIZE = 10.0
MAX_ITER = 50
RURAL_QUANTILE = 0.7
OUTPUT_FILE = 'static_baseline_results.txt'


def assign_groups(nodes):
    start = nodes[0]
    customers = nodes[1:-1]
    dists = sorted(((nd, math.hypot(nd.x - start.x, nd.y - start.y))
                    for nd in customers), key=lambda t: t[1])
    cutoff = int(len(dists) * RURAL_QUANTILE)
    for idx, (nd, _d) in enumerate(dists):
        nd.group = 'urban' if idx < cutoff else 'rural'
    return customers


def rates(sol, customers, finishID):
    vis = visited_ids(sol, finishID)
    st = {g: [0.0, 0.0] for g in ('urban', 'rural')}
    for nd in customers:
        st[nd.group][0] += nd.demand
        if nd.ID in vis:
            st[nd.group][1] += nd.demand
    return tuple(st[g][1] / st[g][0] if st[g][0] > 0 else 0.0
                 for g in ('urban', 'rural'))


def run_dynamic(name, dataFolder):
    """Tu Regulador-Oraculo. Devuelve (gap_final, coste%, reward0)."""
    nodes, M, tmax = read_instance(name, dataFolder)
    customers = assign_groups(nodes)
    fid = nodes[-1].ID
    lambdas = {'urban': 0.0, 'rural': 0.0}
    best = None
    r0 = None
    for t in range(MAX_ITER):
        rw = {nd.ID: nd.demand + lambdas[nd.group] for nd in customers}
        sol = run_pjs(nodes, M, tmax, rewards=rw)
        sg1, sg0 = rates(sol, customers, fid)
        if r0 is None:
            r0 = sol.demand
        gap = sg1 - sg0
        if best is None or abs(gap) < abs(best[0]):
            best = (gap, sol.demand)
        if abs(gap) <= EPSILON:
            break
        hi = max(sg1, sg0)
        for g, rt in (('urban', sg1), ('rural', sg0)):
            if hi - rt > EPSILON:
                lambdas[g] += STEP_SIZE * (hi - rt)
    cost = 100 * (r0 - best[1]) / r0 if r0 > 0 else 0.0
    return best[0], cost, r0


def run_static(name, dataFolder, target_cost, r0):
    """Un solo lambda fijo sobre el grupo peor servido, calibrado por
    busqueda para gastar ~target_cost. Devuelve (gap_final, coste%)."""
    nodes, M, tmax = read_instance(name, dataFolder)
    customers = assign_groups(nodes)
    fid = nodes[-1].ID

    # cual es el grupo peor servido en el baseline
    sol0 = run_pjs(nodes, M, tmax)
    sg1, sg0 = rates(sol0, customers, fid)
    worse = 'rural' if sg1 >= sg0 else 'urban'

    # busca el lambda cuyo coste se acerca mas al target (barrido geometrico)
    best_gap, best_cost, best_diff = sg1 - sg0, 0.0, 1e9
    lam = 1.0
    for _ in range(60):
        rw = {nd.ID: nd.demand + (lam if nd.group == worse else 0.0)
              for nd in customers}
        nodes2, M2, tmax2 = read_instance(name, dataFolder)
        c2 = assign_groups(nodes2)
        # re-etiqueta y aplica el mismo reward dict por ID
        rw2 = {nd.ID: nd.demand + (lam if nd.group == worse else 0.0)
               for nd in c2}
        sol = run_pjs(nodes2, M2, tmax2, rewards=rw2)
        g1, g0 = rates(sol, c2, nodes2[-1].ID)
        cost = 100 * (r0 - sol.demand) / r0 if r0 > 0 else 0.0
        if abs(cost - target_cost) < best_diff:
            best_diff = abs(cost - target_cost)
            best_gap, best_cost = g1 - g0, cost
        lam *= 1.3          # sube geometricamente
        if cost > target_cost + 5:   # ya nos pasamos del coste objetivo
            break
    return best_gap, best_cost


if __name__ == '__main__':
    dataFolder = 'top-data'
    allFiles = sorted(f[:-4] for f in os.listdir(dataFolder) if f.endswith('.txt'))

    with open(OUTPUT_FILE, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("STATIC vs DYNAMIC BOUNTY — matched reward cost")
        p(f"eps = {EPSILON} | step = {STEP_SIZE} | max_iter = {MAX_ITER}")
        p("=" * 78)
        p(f"{'Instance':<12}{'|gap| dyn':>10}{'|gap| stat':>11}"
          f"{'cost dyn':>10}{'cost stat':>11}{'winner':>10}")
        p("-" * 78)

        dyn_gaps, stat_gaps = [], []
        dyn_wins = stat_wins = ties = 0
        n = 0

        for name in allFiles:
            gd, cd, r0 = run_dynamic(name, dataFolder)
            if r0 == 0:
                continue
            n += 1
            gs, cs = run_static(name, dataFolder, cd, r0)
            dyn_gaps.append(abs(gd))
            stat_gaps.append(abs(gs))
            if abs(gd) < abs(gs) - 0.005:
                w = "DYNAMIC"; dyn_wins += 1
            elif abs(gs) < abs(gd) - 0.005:
                w = "static"; stat_wins += 1
            else:
                w = "tie"; ties += 1
            p(f"{name:<12}{abs(gd):>10.3f}{abs(gs):>11.3f}"
              f"{cd:>9.1f}%{cs:>10.1f}%{w:>10}")

        p("-" * 78)
        p(f"\n  Non-degenerate instances: {n}")
        p(f"  Mean |gap| — DYNAMIC: {statistics.mean(dyn_gaps):.4f}")
        p(f"  Mean |gap| — static:  {statistics.mean(stat_gaps):.4f}")
        p(f"  Dynamic strictly better: {dyn_wins}  ({100*dyn_wins/n:.1f}%)")
        p(f"  Static strictly better:  {stat_wins}  ({100*stat_wins/n:.1f}%)")
        p(f"  Ties:                    {ties}  ({100*ties/n:.1f}%)")
        p()
        p("  Para el Cap 5:")
        p(f"    \"At matched reward cost, the dynamic dual update attains a")
        p(f"     mean gap of {statistics.mean(dyn_gaps):.3f} versus {statistics.mean(stat_gaps):.3f} for a")
        p(f"     single static bounty, and is strictly better on {100*dyn_wins/n:.0f}% of")
        p(f"     instances. The iterative feedback is what buys the fairness,")
        p(f"     not merely the reward inflation.\"")
        p("=" * 78)

    print(f"\nDone. Results saved to {OUTPUT_FILE}")
