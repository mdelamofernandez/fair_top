#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
routing_objects.py — Data classes used by the PJS heuristic (pjs_core.py).

Attribute names follow the reference PJS implementation of Juan et al.
Note that `demand` stores the customer's REWARD p_i (the TOP has no
capacity constraint); for routes and solutions it is the collected reward.
"""


class Node:
    def __init__(self, ID, x, y, demand):
        self.ID = ID                    # node id (start depot = 0)
        self.x = x                      # Euclidean x coordinate
        self.y = y                      # Euclidean y coordinate
        self.demand = demand            # reward p_i (0 for the depots)
        self.inRoute = None             # route the node currently belongs to
        self.isInterior = False         # True if not adjacent to a depot
        self.dnEdge = None              # edge start depot -> node
        self.ndEdge = None              # edge node -> finish depot
        self.isLinkedToStart = False    # node is adjacent to the start depot
        self.isLinkedToFinish = False   # node is adjacent to the finish depot


class Edge:
    def __init__(self, origin, end):
        self.origin = origin            # origin node
        self.end = end                  # destination node
        self.cost = 0.0                 # Euclidean travel time
        self.savings = 0.0              # classic savings s_ij
        self.invEdge = None             # reverse edge (j -> i)
        self.efficiency = 0.0           # enriched savings s'_ij


class Route:
    def __init__(self):
        self.cost = 0.0                 # total travel time
        self.edges = []                 # ordered list of edges
        self.demand = 0.0               # collected (true) reward

    def reverse(self):
        size = len(self.edges)
        for i in range(size):
            edge = self.edges[i]
            inv_edge = edge.invEdge
            self.edges.remove(edge)
            self.edges.insert(0, inv_edge)


class Solution:
    last_ID = -1

    def __init__(self):
        Solution.last_ID += 1
        self.ID = Solution.last_ID
        self.routes = []                # selected routes
        self.cost = 0.0                 # total travel time
        self.demand = 0.0               # total collected (true) reward
