#!/usr/bin/env python3
"""
cross_audit.py — ¿La paridad marginal implica paridad de subgrupo?

Transpone al enrutamiento el experimento central de Kearns, Neel, Roth
y Wu (2018), "An Empirical Study of Rich Subgroup Fairness for Machine
Learning". Ellos toman los modelos entrenados por el algoritmo MARGINAL
y los evaluan con la metrica de SUBGRUPO, sobre los mismos ejes. Su
conclusion: "marginal fairness is not just theoretically, but also
empirically a weaker notion, and generally will not imply subgroup
fairness for free".

Aqui: se corre el regulador de DOS grupos (urban/rural), se toma su
mejor iterado, y sobre ESA MISMA SOLUCION se mide el gap maximo entre
los CUATRO subgrupos. Se compara contra el gap de cuatro subgrupos que
consigue el regulador de cuatro. Misma metrica, dos mecanismos.

Esto es lo que la ECDF actual NO hace: alli cada regulador se mide con
su propia metrica, y por eso hacia falta el caveat de que parte de la
diferencia es definicional. Aqui no hace falta.

USO
    cd ~/THESIS_TEST
    source .venv/bin/activate
    TFG_LINESEARCH=1 python3 cross_audit.py

    # Si el fichero del regulador de 4 grupos esta en otra carpeta:
    TFG_LINESEARCH=1 python3 cross_audit.py resultados/alpha_linesearch

SALIDA
    cross_audit_results.txt

TIEMPO: ~30-40 min (misma carga que regulator.py: 9 alphas + 50 iteraciones).
NO sobrescribe ningun fichero existente.
"""

import math
import os
import random
import re
import statistics
import sys

from pjs_core import read_instance, run_pjs, assert_feasible, visited_ids
from pjs_core import LINESEARCH, pick_alpha_star

OUTPUT_FILE = 'cross_audit_results.txt'
FOURGROUP_FILE = 'regulator_subgroups_results.txt'

EPSILON = 0.10
STEP_SIZE = 10.0
MAX_ITER = 50
RURAL_QUANTILE = 0.7
SEED = 42                      # misma semilla que gerry_detec.py

SUBGROUPS = ['urban_nonpoor', 'urban_poor', 'rural_nonpoor', 'rural_poor']


# ── Asignacion de grupos y subgrupos ──────────────────────────────
# Replica exactamente la de gerry_detec.py: mismo corte al 0.7, mismo
# stream por instancia, mismas probabilidades condicionales.

def assign_groups_and_subgroups(nodes, seed=SEED):
    start = nodes[0]
    customers = nodes[1:-1]
    dists = sorted(((n, math.hypot(n.x - start.x, n.y - start.y))
                    for n in customers), key=lambda t: t[1])
    cutoff = int(len(dists) * RURAL_QUANTILE)
    rng = random.Random(seed)
    for idx, (n, _d) in enumerate(dists):
        n.group = 'urban' if idx < cutoff else 'rural'
        n.income = ('poor' if rng.random() <
                    (0.6 if n.group == 'rural' else 0.3) else 'nonpoor')
        n.subgroup = f"{n.group}_{n.income}"
    return customers


def two_group_rates(sol, customers, finishID):
    vis = visited_ids(sol, finishID)
    st = {g: [0.0, 0.0] for g in ('urban', 'rural')}
    for n in customers:
        st[n.group][0] += n.demand
        if n.ID in vis:
            st[n.group][1] += n.demand
    return tuple(st[g][1] / st[g][0] if st[g][0] > 0 else 0.0
                 for g in ('urban', 'rural'))


def four_group_rates(sol, customers, finishID):
    """Tasas de los cuatro subgrupos sobre una solucion YA construida."""
    vis = visited_ids(sol, finishID)
    st = {sg: [0.0, 0.0] for sg in SUBGROUPS}
    for n in customers:
        st[n.subgroup][0] += n.demand
        if n.ID in vis:
            st[n.subgroup][1] += n.demand
    rates = {sg: (st[sg][1] / st[sg][0] if st[sg][0] > 0 else 0.0)
             for sg in SUBGROUPS}
    present = [sg for sg in SUBGROUPS if st[sg][0] > 0]
    max_gap = (max(rates[a] - rates[b] for a in present for b in present)
               if len(present) > 1 else 0.0)
    return rates, max_gap


def run_two_group(instanceName, dataFolder='top-data'):
    """Bucle de dos grupos, identico a regulator.py, guardando soluciones."""
    nodes, fleetSize, routeMaxCost = read_instance(instanceName, dataFolder)
    customers = assign_groups_and_subgroups(nodes)
    finishID = nodes[-1].ID

    alpha_star = pick_alpha_star(instanceName, dataFolder) if LINESEARCH else None
    lambdas = {'urban': 0.0, 'rural': 0.0}
    history = []

    for t in range(MAX_ITER):
        rewards = {n.ID: n.demand + lambdas[n.group] for n in customers}
        sol = run_pjs(nodes, fleetSize, routeMaxCost,
                      alpha=alpha_star, rewards=rewards)
        assert_feasible(sol, routeMaxCost, tag=f'{instanceName} t={t}')

        su, sr = two_group_rates(sol, customers, finishID)
        history.append({'iter': t, 'gap': su - sr, 'reward': sol.demand,
                        'sol': sol})

        if abs(su - sr) <= EPSILON:
            break
        best = max(su, sr)
        for g, rate in (('urban', su), ('rural', sr)):
            shortfall = best - rate
            if shortfall > EPSILON:
                lambdas[g] += STEP_SIZE * shortfall

    best_it = min(history, key=lambda h: (abs(h['gap']), -h['reward']))
    _rates, max_sub = four_group_rates(best_it['sol'], customers, finishID)
    return {
        'gap0_two': history[0]['gap'],
        'gapB_two': best_it['gap'],
        'reward0': history[0]['reward'],
        'rewardB': best_it['reward'],
        'max_sub_under_two': max_sub,
        'sub0': four_group_rates(history[0]['sol'], customers, finishID)[1],
    }


def read_fourgroup(path):
    """Lee GapF del regulador de cuatro grupos, para comparar."""
    if not os.path.exists(path):
        return {}
    hdr, out = None, {}
    for line in open(path, encoding='utf-8', errors='replace'):
        if line.strip().startswith('Instance'):
            hdr = line.split()
            continue
        if hdr and re.match(r'^p\d+\.\d+\.[a-z]+\s', line):
            f = line.split()
            try:
                out[f[0]] = abs(float(f[hdr.index('GapF')]))
            except (ValueError, IndexError):
                pass
    return out


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else '.'
    four = read_fourgroup(os.path.join(folder, FOURGROUP_FILE))
    print(f"Regulador de 4 grupos leido: {len(four)} instancias")

    files = sorted(f for f in os.listdir('top-data') if f.startswith('p'))
    rows = []

    with open(OUTPUT_FILE, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("CROSS-AUDIT — does marginal parity imply subgroup parity?")
        p(f"eps={EPSILON} | step={STEP_SIZE} | max_iter={MAX_ITER} | seed={SEED}")
        p(f"alpha: {'per-instance line search' if LINESEARCH else 'default 0.7'}")
        p('')
        p(f"{'Instance':<12}{'Gap0_2':>9}{'GapB_2':>9}"
          f"{'Sub0':>9}{'SubB|2':>9}{'SubB|4':>9}{'Rew0':>9}{'RewB':>9}")
        p('-' * 78)

        for fn in files:
            name = fn.replace('.txt', '')
            try:
                r = run_two_group(name)
            except Exception as e:
                print(f"  [skip] {name}: {e}")
                continue
            if r['reward0'] <= 0:          # degenerada
                continue
            s4 = four.get(name)
            rows.append((name, r, s4))
            p(f"{name:<12}{r['gap0_two']:>9.3f}{r['gapB_two']:>9.3f}"
              f"{r['sub0']:>9.3f}{r['max_sub_under_two']:>9.3f}"
              f"{(s4 if s4 is not None else float('nan')):>9.3f}"
              f"{r['reward0']:>9.1f}{r['rewardB']:>9.1f}")

        # ── Resumen ────────────────────────────────────────────
        n = len(rows)
        sub_two = [r['max_sub_under_two'] for _, r, _ in rows]
        sub_bas = [r['sub0'] for _, r, _ in rows]
        paired = [(r['max_sub_under_two'], s4)
                  for _, r, s4 in rows if s4 is not None]

        p('')
        p('=' * 78)
        p('SUMMARY — subgroup gap measured on the SAME metric')
        p('=' * 78)
        p(f"  Instances:                                  {n}")
        p('')
        p(f"  Mean max subgroup gap, unregulated:         {statistics.mean(sub_bas):.4f}")
        p(f"  Mean max subgroup gap, TWO-group regulator: {statistics.mean(sub_two):.4f}")
        if paired:
            a = [x for x, _ in paired]
            b = [y for _, y in paired]
            p(f"  Mean max subgroup gap, FOUR-group regulator:{statistics.mean(b):.4f}")
            p('')
            p(f"  Paired instances:                           {len(paired)}")
            p(f"  Four-group strictly better (>0.01):         "
              f"{sum(1 for x, y in paired if x - y > 0.01)}")
            p(f"  Two-group strictly better (>0.01):          "
              f"{sum(1 for x, y in paired if y - x > 0.01)}")
            p(f"  Comparable (<=0.01):                        "
              f"{sum(1 for x, y in paired if abs(x - y) <= 0.01)}")
            p('')
            p(f"  Below eps under TWO-group regulation:       "
              f"{sum(1 for x in a if x <= EPSILON)}/{len(a)}")
            p(f"  Below eps under FOUR-group regulation:      "
              f"{sum(1 for y in b if y <= EPSILON)}/{len(b)}")
        p('')
        p(f"  Below eps, two-group gap itself:             "
          f"{sum(1 for _, r, _ in rows if abs(r['gapB_two']) <= EPSILON)}/{n}")
        p('=' * 78)

    print(f"\nGuardado: {OUTPUT_FILE}")


if __name__ == '__main__':
    main()
