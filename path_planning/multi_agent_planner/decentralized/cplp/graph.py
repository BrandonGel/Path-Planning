"""A ``GraphSampler`` roadmap as CPLP's graph: a ``networkx.DiGraph`` whose vertices are the roadmap's node
indices (with ``pos``) and whose edges (both ways) weigh their traversal time (length / speed)."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np


class RoadmapGraph:
    """``graph`` (the DiGraph), ``vertex_of(point)`` (the roadmap node at or nearest a point) and
    ``point_of(vertex)``, for ``graph_map``'s roadmap (2D) and agents moving at ``speed``."""

    def __init__(self, graph_map, speed: float = 1.0):
        if speed is None or speed <= 0:
            raise ValueError(f"CPLP: the agents' speed must be > 0, got {speed!r}")
        nodes = graph_map.nodes
        if not nodes or len(nodes[0].current) != 2:
            raise ValueError("CPLP plans on a 2D roadmap with nodes")
        self.points = [tuple(float(c) for c in n.current) for n in nodes]
        self.graph = nx.DiGraph()
        for i, p in enumerate(self.points):
            self.graph.add_node(i, pos=p)
        for e in graph_map.edges:
            a, b = int(e[0]), int(e[1])
            if a == b:
                continue
            w = math.dist(self.points[a], self.points[b]) / float(speed)
            self.graph.add_edge(a, b, weight=w, opposite_edge=(b, a))
            self.graph.add_edge(b, a, weight=w, opposite_edge=(a, b))
        self._index = {p: i for i, p in enumerate(self.points)}
        self._tree = None

    def vertex_of(self, point) -> int:
        point = tuple(float(c) for c in point)
        i = self._index.get(point)
        if i is not None:
            return i
        if self._tree is None:
            from scipy.spatial import KDTree

            self._tree = KDTree(np.asarray(self.points))
        return int(self._tree.query(np.asarray(point))[1])

    def point_of(self, v) -> tuple:
        return self.points[v]
