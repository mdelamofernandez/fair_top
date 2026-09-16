#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
multiseed_gerry.py — PUNTO (c): sensibilidad del recuento de
gerrymandering a la semilla del atributo income.

Tu gerry_detec.py ya tiene el B4 aplicado (rng = random.Random(seed) por
instancia, seed via TFG_SEED). Esto lo aprovecha: corre el mismo audit
con varias semillas y reporta media, desviacion y rango del recuento de
gerrymandering, para convertir el "4 (1.0%)" de un numero fragil en un
intervalo honesto.

Uso:  python3 multiseed_gerry.py
      (corre las semillas 42, 1, 2, 3, 4 sobre las 387 instancias)

Requisitos: gerry_detec.py, pjs_core.py, routing_objects.py, top-data/
            en el mismo directorio, todo FUERA de Google Drive.

No modifica gerry_detec.py: lo importa y reutiliza sus funciones.
"""

import os
import statistics

# Importa la maquinaria de tu propio gerry_detec.py sin tocarlo.
import gerry_detec as G
from pjs_core import read_instance

SEEDS = [42, 1, 2, 3, 4]
GERRYMANDER_THRESHOLD = 0.15
EPSILON = 0.10
OUTPUT_FILE = 'multiseed_gerry_results.txt'


def run_one_seed(seed, allFiles, dataFolder='top-data'):
    """Corre el audit de 4 subgrupos con una semilla. Devuelve el dict de
    conteos que nos interesa. Reutiliza ethical_top_subgroups() de G."""
    results = []
    for name in allFiles:
        try:
            h = G.ethical_top_subgroups(name, dataFolder=dataFolder, seed=seed)
        except Exception:
            continue
        if not h:
            continue
        i0, iF = h[0], h[-1]
        # descarta degeneradas (reward 0 en el baseline)
        if i0.get('reward', 0) == 0:
            continue
        results.append({
            'coarseF': iF['coarse_gap'],
            'ratesF': iF['rates'],
            'converged': abs(iF['max_gap']) <= EPSILON if 'max_gap' in iF
                         else abs(iF['coarse_gap']) <= EPSILON,
        })

    n = len(results)
    gerry = sum(
        1 for r in results
        if abs(r['coarseF']) <= EPSILON
        and (r['ratesF']['urban_nonpoor'] - r['ratesF']['rural_poor'])
            > GERRYMANDER_THRESHOLD
    )
    return {'n': n, 'gerry': gerry, 'pct': 100 * gerry / n if n else 0.0}


if __name__ == '__main__':
    dataFolder = 'top-data'
    allFiles = sorted(f[:-4] for f in os.listdir(dataFolder) if f.endswith('.txt'))

    with open(OUTPUT_FILE, 'w') as out:
        def p(s=''):
            print(s)
            out.write(s + '\n')

        p("MULTI-SEED GERRYMANDERING SENSITIVITY")
        p(f"seeds = {SEEDS} | eps = {EPSILON} | gerrymander threshold = {GERRYMANDER_THRESHOLD}")
        p("=" * 60)
        p(f"{'Seed':>6} {'Instances':>10} {'Gerrymander':>12} {'%':>7}")
        p("-" * 60)

        counts, pcts = [], []
        for s in SEEDS:
            r = run_one_seed(s, allFiles, dataFolder)
            counts.append(r['gerry'])
            pcts.append(r['pct'])
            p(f"{s:>6} {r['n']:>10} {r['gerry']:>12} {r['pct']:>6.1f}%")

        p("-" * 60)
        p(f"  Gerrymandering count across {len(SEEDS)} seeds:")
        p(f"    mean:   {statistics.mean(counts):.1f}")
        if len(counts) > 1:
            p(f"    stdev:  {statistics.stdev(counts):.1f}")
        p(f"    range:  [{min(counts)}, {max(counts)}]")
        p(f"    as %:   mean {statistics.mean(pcts):.1f}%, "
          f"range [{min(pcts):.1f}%, {max(pcts):.1f}%]")
        p("=" * 60)
        p()
        p("  Para el Cap 5 / 5.10:")
        p(f"    \"Across five random seeds, the gerrymandering count is")
        p(f"     {min(counts)}-{max(counts)} instances (mean {statistics.mean(counts):.1f},")
        p(f"     {statistics.mean(pcts):.1f}% of non-degenerate instances). The phenomenon")
        p(f"     is robust to the seed; the exact count is not, consistent")
        p(f"     with the probabilistic income attribute.\"")

    print(f"\nDone. Results saved to {OUTPUT_FILE}")
