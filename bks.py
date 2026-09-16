#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 01:48:39 2026

@author: marcosdelamo
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_bks.py — comprueba que el PJS no supera el optimo publicado.

Fuente de los valores: Panadero, Ammouriova, Juan, Agustin, Nogal & Serrat
(2021), Applied Sciences 11(24):12092 — Tabla 2 (optimos exactos de CPLEX)
y Tablas 3-4 (BKS de Ke et al. 2016). Ambas coinciden.

Una heuristica solo puede devolver <= BKS. Si devuelve mas, su solucion es
infactible. Este test debe pasar SIEMPRE.

Uso:  python3 verify_bks.py
"""

import sys

from pjs_core import read_instance, run_pjs, assert_feasible

# instancia : optimo  (Panadero et al. 2021, Tablas 2-4)
BKS = {
    # --- set p1 -----------------------------------------------------
    'p1.2.b': 15,  'p1.2.c': 20,  'p1.2.d': 30,  'p1.2.e': 45,
    'p1.2.f': 80,  'p1.2.g': 90,  'p1.2.h': 110, 'p1.2.i': 135,
    'p1.2.j': 155, 'p1.2.k': 175, 'p1.2.l': 195, 'p1.2.m': 215,
    'p1.2.n': 235, 'p1.2.o': 240, 'p1.2.p': 250, 'p1.2.q': 265,
    'p1.2.r': 280,
    'p1.3.c': 15,  'p1.3.d': 15,  'p1.3.e': 30,  'p1.3.f': 40,
    'p1.3.g': 50,  'p1.3.h': 70,  'p1.3.i': 105, 'p1.3.j': 115,
    'p1.3.k': 135, 'p1.3.l': 155, 'p1.3.m': 175, 'p1.3.n': 190,
    'p1.3.o': 205, 'p1.3.p': 220, 'p1.3.q': 230, 'p1.3.r': 250,
    'p1.4.d': 15,  'p1.4.e': 15,  'p1.4.f': 25,  'p1.4.g': 35,
    'p1.4.h': 45,  'p1.4.i': 60,  'p1.4.j': 75,  'p1.4.k': 100,
    'p1.4.l': 120, 'p1.4.m': 130, 'p1.4.n': 155, 'p1.4.o': 165,
    'p1.4.p': 175, 'p1.4.q': 190, 'p1.4.r': 210,
    # --- set p2 -----------------------------------------------------
    'p2.2.a': 90,  'p2.2.b': 120, 'p2.2.c': 140, 'p2.2.d': 160,
    'p2.2.e': 190, 'p2.2.f': 200, 'p2.2.g': 200, 'p2.2.h': 230,
    'p2.2.i': 230, 'p2.2.j': 260, 'p2.2.k': 275,
    'p2.3.a': 70,  'p2.3.b': 70,  'p2.3.c': 105, 'p2.3.d': 105,
    'p2.3.e': 120, 'p2.3.f': 120, 'p2.3.g': 145, 'p2.3.h': 165,
    'p2.3.i': 200, 'p2.3.j': 200, 'p2.3.k': 200,
    'p2.4.a': 10,  'p2.4.b': 70,  'p2.4.c': 70,  'p2.4.d': 70,
    'p2.4.e': 70,  'p2.4.f': 105, 'p2.4.g': 105, 'p2.4.h': 120,
    'p2.4.i': 120, 'p2.4.j': 120, 'p2.4.k': 180,
}


def main(dataFolder='top-data', alpha=0.7):
    print(f"{'Instancia':<10}{'Tmax':>7}{'M':>3}{'BKS':>6}{'PJS':>8}{'gap %':>8}   estado")
    print("=" * 62)

    violations, gaps, missing = [], [], []

    for name in sorted(BKS):
        try:
            nodes, M, tmax = read_instance(name, dataFolder)
        except FileNotFoundError:
            missing.append(name)
            continue

        sol = run_pjs(nodes, M, tmax, alpha=alpha)
        assert_feasible(sol, tmax, tag=name)

        bks = BKS[name]
        gap = 100.0 * (bks - sol.demand) / bks if bks else 0.0

        if sol.demand > bks + 1e-9:
            estado = f"*** SUPERA EL OPTIMO ({sol.demand/bks:.2f}x) ***"
            violations.append(name)
        else:
            estado = "ok"
            gaps.append(gap)

        print(f"{name:<10}{tmax:>7.1f}{M:>3}{bks:>6}{sol.demand:>8.1f}"
              f"{gap:>8.1f}   {estado}")

    print("=" * 62)
    if missing:
        print(f"  {len(missing)} instancias no encontradas en {dataFolder}/")
    if gaps:
        print(f"  Gap medio vs BKS: {sum(gaps)/len(gaps):.2f} %   "
              f"(Panadero et al. 2021 reportan 2.04 % en p1 y 0.11 % en p2)")

    if violations:
        print(f"\n  FAIL — {len(violations)} instancias superan el optimo:")
        print(f"         {', '.join(violations)}")
        return 1

    print("\n  PASS — ninguna instancia supera el optimo publicado.")
    return 0


if __name__ == '__main__':
    sys.exit(main())