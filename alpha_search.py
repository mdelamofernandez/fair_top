#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
alpha_search.py — PUNTO (b): line search del parametro alpha del
enriched savings.

Tu tesis fija alpha = 0.7 y lo atribuye a la literatura. Pero Panadero
et al. (2021), Seccion 4, NO da un valor: dice que alpha se ajusta
empiricamente y depende de la heterogeneidad de los premios ("alpha is
set close to zero in problems with high heterogeneity rewards and one in
problems with homogeneous customer rewards"). Este script hace ese
ajuste: barre alpha en {0.1, ..., 0.9} sobre TODAS las instancias y
reporta, para cada una, el alpha que maximiza el reward del baseline PJS.

Esto tapa el unico flanco de OR que te queda en la parte determinista:
en vez de "alpha = 0.7 consistent with the literature" (que la cita no
respalda), pasas a "alpha = X* selected by line search per the empirical
tuning prescribed by Panadero et al. (2021)".

Uso:  python3 alpha_search.py

Requisitos: pjs_core.py, routing_objects.py, top-data/ en el mismo
            directorio. Solo usa el baseline (sin regulador), asi que es
            rapido: 9 alphas x 387 instancias.
"""

import os
import statistics
from collections import Counter

from pjs_core import read_instance, run_pjs

ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
OUTPUT_FILE = 'alpha_search_results.txt'


def best_alpha_for(instanceName, dataFolder='top-data'):
    """Devuelve (rewards_por_alpha, alpha*, reward*). None si degenerada."""
    rewards = {}
    for a in ALPHAS:
        nodes, M, tmax = read_instance(instanceName, dataFolder)
        sol = run_pjs(nodes, M, tmax, alpha=a)
        rewards[a] = sol.demand
    best_r = max(rewards.values())
    if best_r == 0:
        return None
    # alpha* = el menor alpha que alcanza el maximo (desempate estable)
    best_a = min(a for a in ALPHAS if abs(rewards[a] - best_r) < 1e-9)
    return rewards, best_a, best_r


if __name__ == '__main__':
    dataFolder = 'top-data'
    allFiles = sorted(f[:-4] for f in os.listdir(dataFolder) if f.endswith('.txt'))

    with open(OUTPUT_FILE, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("ALPHA LINE SEARCH — baseline PJS reward per instance")
        p(f"alphas = {ALPHAS}")
        p("=" * 90)
        p(f"{'Instance':<12}" + "".join(f"a={a:<4}" for a in ALPHAS)
          + f"{'a*':>5}{'R*':>8}{'R(0.7)':>8}{'gain%':>7}")
        p("-" * 90)

        best_counter = Counter()
        gains = []          # cuanto mejora a* sobre 0.7, por instancia
        n = 0
        vs_07_wins = 0

        for name in allFiles:
            res = best_alpha_for(name, dataFolder)
            if res is None:
                continue
            rewards, best_a, best_r = res
            n += 1
            best_counter[best_a] += 1
            r07 = rewards[0.7]
            gain = 100 * (best_r - r07) / r07 if r07 > 0 else 0.0
            gains.append(gain)
            if best_r > r07 + 1e-9:
                vs_07_wins += 1
            row = "".join(f"{rewards[a]:<6.0f}" for a in ALPHAS)
            p(f"{name:<12}{row}{best_a:>5.1f}{best_r:>8.0f}{r07:>8.0f}{gain:>6.1f}%")

        p("-" * 90)
        p(f"\nInstances (non-degenerate): {n}")
        p()
        p("  -- Distribution of the reward-maximising alpha --")
        for a in ALPHAS:
            c = best_counter[a]
            bar = "#" * int(40 * c / n) if n else ""
            star = "  <- your fixed value" if abs(a - 0.7) < 1e-9 else ""
            p(f"    alpha = {a}:  {c:>4}  ({100*c/n:>5.1f}%)  {bar}{star}")
        p()
        p("  -- alpha = 0.7 vs per-instance best --")
        p(f"    Instances where some alpha beats 0.7:  {vs_07_wins}  "
          f"({100*vs_07_wins/n:.1f}%)")
        p(f"    Mean reward gain of best over 0.7:     {statistics.mean(gains):.2f}%")
        p(f"    Max reward gain:                       {max(gains):.2f}%")
        p(f"    Median gain:                           {statistics.median(gains):.2f}%")
        p()
        # cual alpha unico es mejor EN PROMEDIO (si tuvieras que fijar uno)
        p("  -- If a single alpha had to be fixed for the whole benchmark --")
        avg_by_alpha = {}
        # recomputa suma de rewards por alpha (para elegir el mejor global)
        sums = {a: 0.0 for a in ALPHAS}
        cnt = 0
        for name in allFiles:
            res = best_alpha_for(name, dataFolder)
            if res is None:
                continue
            rewards, _, _ = res
            cnt += 1
            for a in ALPHAS:
                sums[a] += rewards[a]
        best_global = max(sums, key=sums.get)
        for a in ALPHAS:
            star = "  <- best global" if a == best_global else ""
            s07 = "  (your value)" if abs(a - 0.7) < 1e-9 else ""
            p(f"    alpha = {a}:  total reward {sums[a]:>10.0f}{star}{s07}")
        p()
        p(f"  Best single alpha for this benchmark: {best_global}")
        p("=" * 90)

    print(f"\nDone. Results saved to {OUTPUT_FILE}")
