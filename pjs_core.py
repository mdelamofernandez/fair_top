#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pjs_core.py — Panadero & Juan Savings (PJS) heuristic for the TOP.

UNICA implementacion del algoritmo. Todos los scripts la importan:
    from pjs_core import read_instance, run_pjs

Referencias (ambas en la bibliografia del TFG):
  Juan, Freixes, Panadero, Serrat & Estrada-Moreno (2020),
      Transportation Research Procedia 47:243-250, Section 4.
  Panadero, Ammouriova, Juan, Agustin, Nogal & Serrat (2021),
      Applied Sciences 11(24):12092, Section 4.
"""

import math
import operator

from routing_objects import Node, Edge, Route, Solution

import os
# alpha del enriched savings. Se puede fijar sin editar los scripts:
#   TFG_ALPHA=0.4 python3 regulator_v2.py
DEFAULT_ALPHA = float(os.environ.get("TFG_ALPHA", 0.7))

# Line search de alpha (Panadero et al. 2020, EJIE, Algoritmo 2, paso 1):
#   "varying alpha from 0.1 to 0.9 ... select the solution in which alpha
#    maximizes the reward, and this alpha is held fixed"
# Activar con:  TFG_LINESEARCH=1 python3 regulator_v2.py
LINESEARCH = os.environ.get("TFG_LINESEARCH", "0") == "1"
ALPHA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def read_instance(instanceName, dataFolder='top-data'):
    """Lee una instancia Chao-Golden-Wasil. Devuelve (nodes, fleetSize, routeMaxCost)."""
    fileName = f'{dataFolder}/{instanceName}.txt'
    with open(fileName) as instance:
        i = -3
        nodes = []
        fleetSize = None
        routeMaxCost = None
        for line in instance:
            if i == -3:
                pass
            elif i == -2:
                fleetSize = int(line.split(';')[1])
            elif i == -1:
                routeMaxCost = float(line.split(';')[1])
            else:
                data = [float(x) for x in line.split(';')]
                nodes.append(Node(i, data[0], data[1], data[2]))
            i += 1
    return nodes, fleetSize, routeMaxCost


def run_pjs(nodes, fleetSize, routeMaxCost, alpha=None, rewards=None):
    """
    PJS deterministico. Devuelve una Solution.

    rewards: dict {node.ID: reward_modificado}. Lo usa el Regulador para
             inyectar p'_i = p_i + sum(lambda_g) sin tocar node.demand,
             de modo que el audit posterior sigue midiendo el premio REAL.
             Si es None, se usa node.demand.

    Nota: run_pjs muta los nodos (inRoute, isLinkedTo*, dnEdge, ndEdge).
          Llama a read_instance() de nuevo para cada corrida, o resetea.
    """
    if alpha is None:
        alpha = DEFAULT_ALPHA
    start = nodes[0]
    finish = nodes[-1]
    customers = nodes[1:-1]

    def u(node):
        """Premio que ve el Oraculo: p'_i si el Regulador lo inyecta, si no p_i."""
        if rewards is None:
            return node.demand
        return rewards.get(node.ID, node.demand)

    # ---- aristas depot -> i -> depot ------------------------------------
    for node in customers:
        snEdge = Edge(start, node)
        nfEdge = Edge(node, finish)
        snEdge.cost = math.sqrt((node.x - start.x) ** 2 + (node.y - start.y) ** 2)
        nfEdge.cost = math.sqrt((node.x - finish.x) ** 2 + (node.y - finish.y) ** 2)
        node.dnEdge = snEdge
        node.ndEdge = nfEdge
        node.inRoute = None
        node.isLinkedToStart = False
        node.isLinkedToFinish = False

    # ---- PASO 1: solucion dummy CON descarte de infactibles -------------
    #
    # "If any route in this dummy solution does not satisfy the driving-range
    #  constraint, the associated customer is discarded from the problem,
    #  since it cannot be reached with the current fleet of vehicles."
    #      -- Juan et al. (2020), TRP 47, Seccion 4
    #
    # Por desigualdad triangular, D0 -> i -> Dn+1 es la ruta mas barata que
    # visita i. Si esa viola Tmax, NINGUNA ruta factible contiene i. Por
    # tanto el descarte no elimina ninguna solucion factible: el conjunto
    # factible es identico con y sin este filtro.
    #
    sol = Solution()
    discarded = []
    for node in customers:
        if node.dnEdge.cost + node.ndEdge.cost > routeMaxCost:
            discarded.append(node.ID)
            continue                       # <-- ESTA es la linea que faltaba

        snfRoute = Route()
        snfRoute.edges.append(node.dnEdge)
        snfRoute.cost += node.dnEdge.cost
        snfRoute.demand += node.demand     # premio REAL      -> lo mide el Regulador
        snfRoute.reward_mod = u(node)      # premio MODIFICADO -> lo optimiza el Oraculo
        snfRoute.edges.append(node.ndEdge)
        snfRoute.cost += node.ndEdge.cost
        node.inRoute = snfRoute
        node.isLinkedToStart = True
        node.isLinkedToFinish = True
        sol.routes.append(snfRoute)
        sol.cost += snfRoute.cost
        sol.demand += snfRoute.demand

    served = [n for n in customers if n.inRoute is not None]

    # ---- PASO 2: enriched savings (solo entre clientes servibles) -------
    #
    #   s'_ij = alpha * s_ij + (1 - alpha) * (u_i + u_j)
    #   s_ij  = t_i(n+1) + t_0j - t_ij
    #      -- Juan et al. (2020) Sec. 4;  Panadero et al. (2021) Sec. 4
    #
    efficiencyList = []
    for a in range(len(served) - 1):
        iNode = served[a]
        for b in range(a + 1, len(served)):
            jNode = served[b]

            ijEdge = Edge(iNode, jNode)
            jiEdge = Edge(jNode, iNode)
            ijEdge.invEdge = jiEdge
            jiEdge.invEdge = ijEdge

            d = math.sqrt((jNode.x - iNode.x) ** 2 + (jNode.y - iNode.y) ** 2)
            ijEdge.cost = d
            jiEdge.cost = d

            edgeReward = u(iNode) + u(jNode)

            ijEdge.savings = iNode.ndEdge.cost + jNode.dnEdge.cost - ijEdge.cost
            ijEdge.efficiency = alpha * ijEdge.savings + (1 - alpha) * edgeReward

            jiEdge.savings = jNode.ndEdge.cost + iNode.dnEdge.cost - jiEdge.cost
            jiEdge.efficiency = alpha * jiEdge.savings + (1 - alpha) * edgeReward

            efficiencyList.append(ijEdge)
            efficiencyList.append(jiEdge)

    efficiencyList.sort(key=operator.attrgetter("efficiency"), reverse=True)

    # ---- PASO 3: merging -----------------------------------------------
    def checkMerge(iNode, jNode, iRoute, jRoute, ijEdge):
        if iRoute is None or jRoute is None:
            return False
        if iRoute is jRoute:
            return False
        if not iNode.isLinkedToFinish or not jNode.isLinkedToStart:
            return False
        if routeMaxCost < iRoute.cost + jRoute.cost - ijEdge.savings:
            return False
        return True

    while efficiencyList:
        ijEdge = efficiencyList.pop(0)
        iNode, jNode = ijEdge.origin, ijEdge.end
        iRoute, jRoute = iNode.inRoute, jNode.inRoute

        if not checkMerge(iNode, jNode, iRoute, jRoute, ijEdge):
            continue

        jiEdge = ijEdge.invEdge
        if jiEdge in efficiencyList:
            efficiencyList.remove(jiEdge)

        iEdge = iRoute.edges[-1]
        iRoute.edges.remove(iEdge)
        iRoute.cost -= iEdge.cost
        iNode.isLinkedToFinish = False

        jEdge = jRoute.edges[0]
        jRoute.edges.remove(jEdge)
        jRoute.cost -= jEdge.cost
        jNode.isLinkedToStart = False

        iRoute.edges.append(ijEdge)
        iRoute.cost += ijEdge.cost
        iRoute.demand += jNode.demand
        iRoute.reward_mod += u(jNode)
        jNode.inRoute = iRoute

        for edge in jRoute.edges:
            iRoute.edges.append(edge)
            iRoute.cost += edge.cost
            iRoute.demand += edge.end.demand
            iRoute.reward_mod += u(edge.end)
            edge.end.inRoute = iRoute

        sol.cost -= ijEdge.savings
        sol.routes.remove(jRoute)

    # ---- PASO 4: quedarse con las M mejores rutas por premio ------------
    #
    # "the list of routes is decreasingly sorted according to the total
    #  reward. Routes with the highest rewards are selected"
    #      -- Panadero et al. (2021), Applied Sciences, Seccion 4
    #
    # El Oraculo maximiza sum p'_i y_im, asi que ordena por reward_mod (p'),
    # NO por demand (p). Si ordenas por p, el bounty del Regulador solo
    # afecta al orden de los merges y se pierde en la seleccion final:
    # el Oraculo construye la ruta rural y luego la tira.
    sol.routes.sort(key=operator.attrgetter("reward_mod"), reverse=True)
    for route in sol.routes[fleetSize:]:
        sol.demand -= route.demand
        sol.cost -= route.cost
    sol.routes = sol.routes[:fleetSize]

    sol.discarded = discarded
    return sol


def pick_alpha_star(instanceName, dataFolder='top-data', alpha_grid=None):
    """Elige alpha* por line search sobre el BASELINE (rewards reales, sin
    bounties), reproduciendo el paso 1 del Algoritmo 2 de Panadero et al.
    (2020): el alpha que maximiza el reward. Devuelve un float.

    El paper fija este alpha* para el resto del algoritmo, NO lo re-optimiza
    en cada iteracion. Por eso se llama una vez y el valor se pasa a run_pjs.
    """
    grid = alpha_grid if alpha_grid is not None else ALPHA_GRID
    best_alpha, best_reward = grid[0], -1.0
    for a in grid:
        nodes, fleetSize, routeMaxCost = read_instance(instanceName, dataFolder)
        sol = run_pjs(nodes, fleetSize, routeMaxCost, alpha=a)
        if sol.demand > best_reward:
            best_reward = sol.demand
            best_alpha = a
    return best_alpha


def run_pjs_linesearch(instanceName, dataFolder='top-data',
                       rewards_fn=None, alpha_grid=None):
    """Paso 1 del Algoritmo 2 de Panadero et al. (2020): prueba cada alpha de
    la rejilla y devuelve (mejor_solucion, alpha*) donde alpha* maximiza el
    reward. Relee la instancia por cada alpha porque run_pjs muta los nodos.

    rewards_fn: opcional, funcion (customers) -> dict {ID: p'_i} que el
        Regulador usa para inyectar bounties. Se vuelve a evaluar por cada
        alpha sobre nodos frescos. Si es None, se usa el premio real.
    """
    grid = alpha_grid if alpha_grid is not None else ALPHA_GRID
    best_sol, best_alpha, best_reward = None, None, -1.0
    for a in grid:
        nodes, fleetSize, routeMaxCost = read_instance(instanceName, dataFolder)
        rewards = rewards_fn(nodes[1:-1]) if rewards_fn is not None else None
        sol = run_pjs(nodes, fleetSize, routeMaxCost, alpha=a, rewards=rewards)
        if sol.demand > best_reward:
            best_reward = sol.demand
            best_alpha = a
            best_sol = sol
            best_sol.nodes = nodes          # guarda los nodos de ESta corrida
    best_sol.alpha_star = best_alpha
    return best_sol, best_alpha


def assert_feasible(sol, routeMaxCost, tag=''):
    """Aborta si alguna ruta de sol viola Tmax. Llamalo tras cada run_pjs."""
    for k, route in enumerate(sol.routes):
        if route.cost > routeMaxCost + 1e-9:
            raise AssertionError(
                f"{tag}: ruta {k} INFACTIBLE — coste {route.cost:.2f} > Tmax {routeMaxCost:.2f}"
            )
    return True


def visited_ids(sol, finishID):
    """IDs de clientes visitados en sol."""
    out = set()
    for route in sol.routes:
        for edge in route.edges:
            if edge.end.ID != finishID:
                out.add(edge.end.ID)
    return out


def run_pjs_from_modified(nodes, fleetSize, routeMaxCost, alpha=None, tag=''):
    """Shim de compatibilidad para los scripts de experimento.

    Misma firma que el run_pjs local que tenian antes, pero por dentro llama
    al run_pjs correcto de este modulo. Traduce node.modified_demand (p'_i,
    la senal del Regulador) al parametro `rewards`, de modo que:

      - el paso 1 descarta los clientes infactibles,
      - el paso 4 ordena las rutas por p'_i (lo que el Oraculo maximiza),
      - route.demand sigue acumulando p_i real (lo que el audit mide),
      - y se comprueba la factibilidad de toda solucion devuelta.

    Uso en un script existente:
        from pjs_core import run_pjs_from_modified as run_pjs
    y no hace falta tocar ninguna llamada.
    """
    if alpha is None:
        alpha = DEFAULT_ALPHA
    rewards = {n.ID: getattr(n, 'modified_demand', n.demand) for n in nodes[1:-1]}

    if LINESEARCH and alpha is DEFAULT_ALPHA:
        # Line search per-instancia (Panadero et al. 2020, Alg. 2, paso 1).
        # run_pjs resetea dnEdge/inRoute/isLinkedTo* al entrar, asi que es
        # seguro llamarlo varias veces sobre los mismos nodos. node.demand y
        # node.modified_demand no se tocan, de modo que los bounties del
        # Regulador se conservan entre alphas.
        best_sol, best_reward = None, -1.0
        for a in ALPHA_GRID:
            cand = run_pjs(nodes, fleetSize, routeMaxCost, alpha=a, rewards=rewards)
            if cand.demand > best_reward:
                best_reward, best_sol = cand.demand, cand
        assert_feasible(best_sol, routeMaxCost, tag=tag)
        return best_sol

    sol = run_pjs(nodes, fleetSize, routeMaxCost, alpha=alpha, rewards=rewards)
    assert_feasible(sol, routeMaxCost, tag=tag)
    return sol
