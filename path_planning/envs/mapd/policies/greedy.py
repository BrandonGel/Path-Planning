"""A baseline policy without coordination: every idle agent claims the nearest open task it may take and
follows the roadmap's shortest path through the task's waypoints; agents never plan around each other
(the environment's collision mode decides what happens when they meet). Idle agents wait."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np


class GreedyPolicy:
    name = "greedy"

    def __init__(self, graph_map):
        self.points = np.array([tuple(float(c) for c in n.current) for n in graph_map.nodes], dtype=float)
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(range(len(self.points)))
        for (u, v), w in zip(graph_map.edges, graph_map.edge_weights):
            self.graph.add_edge(int(u), int(v), weight=float(w))

    def _node(self, p) -> int:
        return int(np.argmin(np.linalg.norm(self.points - np.asarray(p, dtype=float), axis=1)))

    def route(self, agent_pos, waypoints) -> list | None:
        """Roadmap path ``agent_pos -> waypoints[0] -> ...`` (the exact waypoints included), None if unreachable."""
        path, at = [tuple(agent_pos)], self._node(agent_pos)
        for waypoint in waypoints:
            goal = self._node(waypoint)
            try:
                nodes = nx.shortest_path(self.graph, at, goal, weight="weight")
            except nx.NetworkXNoPath:
                return None
            for k in nodes:
                q = tuple(self.points[k])
                if q != path[-1]:
                    path.append(q)
            if tuple(waypoint) != path[-1]:
                path.append(tuple(waypoint))
            at = goal
        return path

    def act(self, obs, infos, world) -> dict:
        actions, taken = {}, set()                               # tasks claimed in this call
        for name in infos:
            agent = world["agents"][name]
            if agent["claim"] is not None and (agent["path"] or agent["delayed"]):
                continue                                         # keep going
            if agent["claim"] is not None:                       # lost its path (blocked): re-route
                task = world["tasks"][agent["claim"]]
                route = self.route(agent["pose"], task["waypoints"][task["next_wp"]:])
                actions[name] = {"path": route} if route else {"stop": True}
                continue
            best = None
            for task_name, task in world["tasks"].items():
                if task_name in taken or task["claimed_by"] is not None:
                    continue
                if task["agent"] is not None and task["agent"] != name:
                    continue
                if task["types"] is not None and agent["type"] not in task["types"]:
                    continue
                d = math.dist(agent["pose"], task["waypoints"][task["next_wp"]])
                if best is None or d < best[0]:
                    best = (d, task_name, task)
            if best is None:
                continue
            route = self.route(agent["pose"], best[2]["waypoints"][best[2]["next_wp"]:])
            if route:
                taken.add(best[1])
                actions[name] = {"claim": best[1], "path": route}
        return actions
