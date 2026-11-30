#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pjs_core.py — Panadero & Juan Savings (PJS) heuristic for the Team
Orienteering Problem (TOP).

This module is the single implementation of the routing algorithm (the
"Oracle"). Every experiment script imports it, e.g.

    from pjs_core import read_instance, run_pjs

It also holds the settings shared by all scripts: where the data, results
and figures live, and how the savings parameter alpha is chosen.

Choosing alpha
--------------
The enriched savings use a parameter alpha in [0, 1]. Two modes exist:

* Fixed alpha (default): alpha = 0.7.
* Per-instance alpha line search (the setting used in the theses):
  alpha is swept over {0.1, ..., 0.9} and the value that maximises the
  collected reward is kept (Panadero et al. 2020, Algorithm 2, step 1).

Scripts that support both modes accept the command-line flags

    --alpha-linesearch     enable the per-instance alpha line search
    --alpha VALUE          change the fixed alpha (default 0.7)

The environment variables TFG_LINESEARCH=1 and TFG_ALPHA=<value> are still
honoured as an alternative to the flags.

References
----------
Juan, Freixes, Panadero, Serrat & Estrada-Moreno (2020),
    Transportation Research Procedia 47:243-250, Section 4.
Panadero, Ammouriova, Juan, Agustin, Nogal & Serrat (2021),
    Applied Sciences 11(24):12092, Section 4.
"""

import math
import operator
import os

from routing_objects import Edge, Node, Route, Solution

# ---------------------------------------------------------------------------
#  Repository layout (all paths are relative to the repository root)
# ---------------------------------------------------------------------------
DATA_DIR = 'data'          # Chao-Golden-Wasil benchmark instances
RESULTS_DIR = 'results'    # text outputs, one sub-folder per alpha mode
FIGURES_DIR = 'figures'    # PNG figures

# ---------------------------------------------------------------------------
#  Alpha settings
# ---------------------------------------------------------------------------
# Fixed alpha of the enriched savings (overridable with --alpha / TFG_ALPHA).
DEFAULT_ALPHA = float(os.environ.get("TFG_ALPHA", 0.7))

# Per-instance alpha line search (Panadero et al. 2020, EJIE, Algorithm 2,
# step 1): "varying alpha from 0.1 to 0.9 ... select the solution in which
# alpha maximizes the reward, and this alpha is held fixed".
# Enabled with --alpha-linesearch (or TFG_LINESEARCH=1).
LINESEARCH = os.environ.get("TFG_LINESEARCH", "0") == "1"
ALPHA_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def add_alpha_arguments(parser):
    """Add the --alpha-linesearch and --alpha flags to an argparse parser."""
    parser.add_argument(
        '--alpha-linesearch', action='store_true',
        help='choose alpha per instance by line search over '
             '{0.1, ..., 0.9} (setting used in the theses). '
             'Equivalent to TFG_LINESEARCH=1.')
    parser.add_argument(
        '--alpha', type=float, default=None,
        help=f'fixed alpha used when the line search is off '
             f'(default {DEFAULT_ALPHA}). Equivalent to TFG_ALPHA.')
    return parser


def configure_alpha(args):
    """Apply the parsed --alpha-linesearch / --alpha flags to this module.

    Must be called before running any experiment. Without flags the values
    read from the environment (or the defaults) are kept.
    """
    global LINESEARCH, DEFAULT_ALPHA
    if getattr(args, 'alpha_linesearch', False):
        LINESEARCH = True
    if getattr(args, 'alpha', None) is not None:
        DEFAULT_ALPHA = args.alpha


def alpha_mode():
    """Name of the current alpha mode: 'alpha_linesearch' or 'fixed_alpha'."""
    return 'alpha_linesearch' if LINESEARCH else 'fixed_alpha'


def alpha_description():
    """Human-readable description of the current alpha setting."""
    if LINESEARCH:
        return f'per-instance line search over {ALPHA_GRID}'
    return f'fixed alpha = {DEFAULT_ALPHA}'


def results_dir(mode=None):
    """Return (and create) the results folder for an alpha mode.

    mode: 'alpha_linesearch', 'fixed_alpha', or None for the current mode.
    """
    path = os.path.join(RESULTS_DIR, mode or alpha_mode())
    os.makedirs(path, exist_ok=True)
    return path


def figures_dir():
    """Return (and create) the figures folder."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return FIGURES_DIR


def list_instances(data_folder=DATA_DIR):
    """Sorted names (without .txt) of every instance file in data_folder."""
    return sorted(f[:-4] for f in os.listdir(data_folder) if f.endswith('.txt'))


# ---------------------------------------------------------------------------
#  Instance reader
# ---------------------------------------------------------------------------
def read_instance(instance_name, data_folder=DATA_DIR):
    """Read a Chao-Golden-Wasil instance.

    Returns (nodes, fleet_size, route_max_cost). nodes[0] is the start depot,
    nodes[-1] the finish depot and nodes[1:-1] the customers. Each node's
    `demand` attribute holds its reward p_i.
    """
    file_name = f'{data_folder}/{instance_name}.txt'
    with open(file_name) as instance:
        i = -3
        nodes = []
        fleet_size = None
        route_max_cost = None
        for line in instance:
            if i == -3:
                pass
            elif i == -2:
                fleet_size = int(line.split(';')[1])
            elif i == -1:
                route_max_cost = float(line.split(';')[1])
            else:
                data = [float(x) for x in line.split(';')]
                nodes.append(Node(i, data[0], data[1], data[2]))
            i += 1
    return nodes, fleet_size, route_max_cost


# ---------------------------------------------------------------------------
#  PJS heuristic
# ---------------------------------------------------------------------------
def run_pjs(nodes, fleet_size, route_max_cost, alpha=None, rewards=None):
    """Deterministic PJS heuristic. Returns a Solution.

    alpha:   savings parameter. None -> DEFAULT_ALPHA.
    rewards: optional dict {node.ID: modified reward}. The Regulator uses it
             to inject p'_i = p_i + sum(lambda_g) without touching
             node.demand, so the subsequent audit still measures the TRUE
             reward. If None, node.demand is used.

    Note: run_pjs mutates the nodes (inRoute, isLinkedTo*, dnEdge, ndEdge).
          It resets that state on entry, so it can be called repeatedly on
          the same nodes.
    """
    if alpha is None:
        alpha = DEFAULT_ALPHA
    start = nodes[0]
    finish = nodes[-1]
    customers = nodes[1:-1]

    def u(node):
        """Reward seen by the Oracle: p'_i if the Regulator injects it, else p_i."""
        if rewards is None:
            return node.demand
        return rewards.get(node.ID, node.demand)

    # ---- depot -> i -> depot edges ---------------------------------------
    for node in customers:
        sn_edge = Edge(start, node)
        nf_edge = Edge(node, finish)
        sn_edge.cost = math.sqrt((node.x - start.x) ** 2 + (node.y - start.y) ** 2)
        nf_edge.cost = math.sqrt((node.x - finish.x) ** 2 + (node.y - finish.y) ** 2)
        node.dnEdge = sn_edge
        node.ndEdge = nf_edge
        node.inRoute = None
        node.isLinkedToStart = False
        node.isLinkedToFinish = False

    # ---- STEP 1: dummy solution, discarding unreachable customers -------
    #
    # "If any route in this dummy solution does not satisfy the driving-range
    #  constraint, the associated customer is discarded from the problem,
    #  since it cannot be reached with the current fleet of vehicles."
    #      -- Juan et al. (2020), TRP 47, Section 4
    #
    # By the triangle inequality, D0 -> i -> Dn+1 is the cheapest route that
    # visits i. If it violates Tmax, NO feasible route contains i, so the
    # filter removes no feasible solution: the feasible set is identical with
    # and without it.
    #
    sol = Solution()
    discarded = []
    for node in customers:
        if node.dnEdge.cost + node.ndEdge.cost > route_max_cost:
            discarded.append(node.ID)
            continue

        snf_route = Route()
        snf_route.edges.append(node.dnEdge)
        snf_route.cost += node.dnEdge.cost
        snf_route.demand += node.demand     # TRUE reward     -> audited by the Regulator
        snf_route.reward_mod = u(node)      # MODIFIED reward -> optimised by the Oracle
        snf_route.edges.append(node.ndEdge)
        snf_route.cost += node.ndEdge.cost
        node.inRoute = snf_route
        node.isLinkedToStart = True
        node.isLinkedToFinish = True
        sol.routes.append(snf_route)
        sol.cost += snf_route.cost
        sol.demand += snf_route.demand

    served = [n for n in customers if n.inRoute is not None]

    # ---- STEP 2: enriched savings (only between reachable customers) ----
    #
    #   s'_ij = alpha * s_ij + (1 - alpha) * (u_i + u_j)
    #   s_ij  = t_i(n+1) + t_0j - t_ij
    #      -- Juan et al. (2020) Sec. 4;  Panadero et al. (2021) Sec. 4
    #
    efficiency_list = []
    for a in range(len(served) - 1):
        i_node = served[a]
        for b in range(a + 1, len(served)):
            j_node = served[b]

            ij_edge = Edge(i_node, j_node)
            ji_edge = Edge(j_node, i_node)
            ij_edge.invEdge = ji_edge
            ji_edge.invEdge = ij_edge

            d = math.sqrt((j_node.x - i_node.x) ** 2 + (j_node.y - i_node.y) ** 2)
            ij_edge.cost = d
            ji_edge.cost = d

            edge_reward = u(i_node) + u(j_node)

            ij_edge.savings = i_node.ndEdge.cost + j_node.dnEdge.cost - ij_edge.cost
            ij_edge.efficiency = alpha * ij_edge.savings + (1 - alpha) * edge_reward

            ji_edge.savings = j_node.ndEdge.cost + i_node.dnEdge.cost - ji_edge.cost
            ji_edge.efficiency = alpha * ji_edge.savings + (1 - alpha) * edge_reward

            efficiency_list.append(ij_edge)
            efficiency_list.append(ji_edge)

    efficiency_list.sort(key=operator.attrgetter("efficiency"), reverse=True)

    # ---- STEP 3: merging -------------------------------------------------
    def check_merge(i_node, j_node, i_route, j_route, ij_edge):
        if i_route is None or j_route is None:
            return False
        if i_route is j_route:
            return False
        if not i_node.isLinkedToFinish or not j_node.isLinkedToStart:
            return False
        if route_max_cost < i_route.cost + j_route.cost - ij_edge.savings:
            return False
        return True

    while efficiency_list:
        ij_edge = efficiency_list.pop(0)
        i_node, j_node = ij_edge.origin, ij_edge.end
        i_route, j_route = i_node.inRoute, j_node.inRoute

        if not check_merge(i_node, j_node, i_route, j_route, ij_edge):
            continue

        ji_edge = ij_edge.invEdge
        if ji_edge in efficiency_list:
            efficiency_list.remove(ji_edge)

        i_edge = i_route.edges[-1]
        i_route.edges.remove(i_edge)
        i_route.cost -= i_edge.cost
        i_node.isLinkedToFinish = False

        j_edge = j_route.edges[0]
        j_route.edges.remove(j_edge)
        j_route.cost -= j_edge.cost
        j_node.isLinkedToStart = False

        i_route.edges.append(ij_edge)
        i_route.cost += ij_edge.cost
        i_route.demand += j_node.demand
        i_route.reward_mod += u(j_node)
        j_node.inRoute = i_route

        for edge in j_route.edges:
            i_route.edges.append(edge)
            i_route.cost += edge.cost
            i_route.demand += edge.end.demand
            i_route.reward_mod += u(edge.end)
            edge.end.inRoute = i_route

        sol.cost -= ij_edge.savings
        sol.routes.remove(j_route)

    # ---- STEP 4: keep the M best routes by reward ------------------------
    #
    # "the list of routes is decreasingly sorted according to the total
    #  reward. Routes with the highest rewards are selected"
    #      -- Panadero et al. (2021), Applied Sciences, Section 4
    #
    # The Oracle maximises sum p'_i y_im, so routes are sorted by reward_mod
    # (p'), NOT by demand (p). Sorting by p would let the Regulator's bounty
    # affect only the merge order and be lost in the final selection: the
    # Oracle would build the rural route and then discard it.
    sol.routes.sort(key=operator.attrgetter("reward_mod"), reverse=True)
    for route in sol.routes[fleet_size:]:
        sol.demand -= route.demand
        sol.cost -= route.cost
    sol.routes = sol.routes[:fleet_size]

    sol.discarded = discarded
    return sol


# ---------------------------------------------------------------------------
#  Alpha line search
# ---------------------------------------------------------------------------
def pick_alpha_star(instance_name, data_folder=DATA_DIR, alpha_grid=None):
    """Choose alpha* by line search on the BASELINE (true rewards, no
    bounties), reproducing step 1 of Algorithm 2 in Panadero et al. (2020):
    the alpha that maximises the reward. Returns a float.

    The paper keeps this alpha* fixed for the rest of the algorithm; it is
    NOT re-optimised at every iteration. It is therefore computed once and
    passed to run_pjs.
    """
    grid = alpha_grid if alpha_grid is not None else ALPHA_GRID
    best_alpha, best_reward = grid[0], -1.0
    for a in grid:
        nodes, fleet_size, route_max_cost = read_instance(instance_name, data_folder)
        sol = run_pjs(nodes, fleet_size, route_max_cost, alpha=a)
        if sol.demand > best_reward:
            best_reward = sol.demand
            best_alpha = a
    return best_alpha


def run_pjs_linesearch(instance_name, data_folder=DATA_DIR,
                       rewards_fn=None, alpha_grid=None):
    """Step 1 of Algorithm 2 in Panadero et al. (2020): try every alpha in
    the grid and return (best_solution, alpha*), where alpha* maximises the
    reward. The instance is re-read for each alpha because run_pjs mutates
    the nodes.

    rewards_fn: optional function (customers) -> dict {ID: p'_i} used by the
        Regulator to inject bounties. It is re-evaluated for each alpha on
        fresh nodes. If None, the true reward is used.
    """
    grid = alpha_grid if alpha_grid is not None else ALPHA_GRID
    best_sol, best_alpha, best_reward = None, None, -1.0
    for a in grid:
        nodes, fleet_size, route_max_cost = read_instance(instance_name, data_folder)
        rewards = rewards_fn(nodes[1:-1]) if rewards_fn is not None else None
        sol = run_pjs(nodes, fleet_size, route_max_cost, alpha=a, rewards=rewards)
        if sol.demand > best_reward:
            best_reward = sol.demand
            best_alpha = a
            best_sol = sol
            best_sol.nodes = nodes          # keep the nodes of THIS run
    best_sol.alpha_star = best_alpha
    return best_sol, best_alpha


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------
def assert_feasible(sol, route_max_cost, tag=''):
    """Raise AssertionError if any route of sol exceeds Tmax."""
    for k, route in enumerate(sol.routes):
        if route.cost > route_max_cost + 1e-9:
            raise AssertionError(
                f"{tag}: route {k} INFEASIBLE — cost {route.cost:.2f} > Tmax {route_max_cost:.2f}"
            )
    return True


def visited_ids(sol, finish_id):
    """IDs of the customers visited in sol."""
    out = set()
    for route in sol.routes:
        for edge in route.edges:
            if edge.end.ID != finish_id:
                out.add(edge.end.ID)
    return out


def run_pjs_from_modified(nodes, fleet_size, route_max_cost, alpha=None, tag=''):
    """Run PJS using each node's `modified_demand` as the Oracle's reward.

    Used by the experiment scripts that store the Regulator's signal
    p'_i = p_i + lambda_g in node.modified_demand. It translates that
    attribute into the `rewards` argument of run_pjs, so that:

      - step 1 discards unreachable customers,
      - step 4 sorts routes by p'_i (what the Oracle maximises),
      - route.demand still accumulates the true p_i (what the audit measures),
      - every returned solution is checked for feasibility.

    When the alpha line search is enabled (and no explicit alpha is given),
    every alpha in ALPHA_GRID is tried on the current modified rewards and
    the solution with the highest true reward is returned. Note that this
    re-selects alpha at every call (i.e. at every Regulator iteration),
    unlike regulator.py, which fixes alpha* once on the baseline.
    """
    if alpha is None:
        alpha = DEFAULT_ALPHA
    rewards = {n.ID: getattr(n, 'modified_demand', n.demand) for n in nodes[1:-1]}

    if LINESEARCH and alpha is DEFAULT_ALPHA:
        # Per-instance line search (Panadero et al. 2020, Alg. 2, step 1).
        # run_pjs resets dnEdge/inRoute/isLinkedTo* on entry, so it is safe
        # to call it several times on the same nodes. node.demand and
        # node.modified_demand are not modified, so the Regulator's bounties
        # are preserved across alphas.
        best_sol, best_reward = None, -1.0
        for a in ALPHA_GRID:
            cand = run_pjs(nodes, fleet_size, route_max_cost, alpha=a, rewards=rewards)
            if cand.demand > best_reward:
                best_reward, best_sol = cand.demand, cand
        assert_feasible(best_sol, route_max_cost, tag=tag)
        return best_sol

    sol = run_pjs(nodes, fleet_size, route_max_cost, alpha=alpha, rewards=rewards)
    assert_feasible(sol, route_max_cost, tag=tag)
    return sol
