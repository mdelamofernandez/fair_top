#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 24 01:04:41 2026

@author: marcosdelamo
"""






class Node:
    def __init__(self, ID, x, y, demand):
        self.ID = ID #node id, depot id = 0
        self.x = x #euclidean x coordinate 
        self.y = y #euclidean y coordinate 
        self.demand = demand # demand (0 for depot and positive for others)
        self.inRoute = None #route to which node belongs 
        self.isInterior = False #interior node is not connected to depot 
        self.dnEdge = None #edge from depot to this node 
        self.ndEdge = None #edge from this node to depot 
        self.isLinkedToStart = False #whether linked to start or finish depot 
        self.isLinkedToFinish = False
        
class Edge:
    def __init__(self, origin, end):
        self.origin = origin
        self.end = end
        self.cost = 0.0
        self.savings = 0.0
        self.invEdge = None
        self.efficiency = 0.0
        
class Route:
    def __init__(self):
        self.cost = 0.0
        self.edges = []
        self.demand = 0.0
        
    def reverse(self):
        size = len(self.edges)
        for i in range (size):
            edge = self.edges[i]
            invEdge = edge.invEdge
            self.edges.remove(edge)
            self.edges.insert(0, invEdge)
            
class Solution:
    last_ID = -1
    
    def __init__(self):
        Solution.last_ID += 1
        self.ID = Solution.last_ID
        self.routes = []
        self.cost = 0.0
        self.demand = 0.0
        
            
        