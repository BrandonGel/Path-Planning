"""Space-time A* of Lodz97's Token Passing (``Simulation/CBS/a_star.py``; MIT, (c) 2021 Giacomo Lodigiani,
see ``LICENSE_Lodz97``), on the grid ``Environment`` of ``neural_attf/CBS/cbs.py``.

States are ``(point, t)``; the open list is ordered by ``(f, h, insertion)``, so among equal ``f`` the state
nearer the goal goes first; the closed set holds whole states, so a point may be revisited later in time.
"""
from __future__ import annotations

import heapq
from itertools import count


def search(env, agent_name: str, max_iterations: int = 4000):
    """The point path ``start -> goal`` of ``env``'s agent ``agent_name`` (one entry per step, waits
    repeated), or None (no path within ``max_iterations`` expansions; <= 0: unbounded)."""
    start = env.agent_dict[agent_name]["start"]
    h0 = env.admissible_heuristic(start, agent_name)
    heap = [(h0, h0, 0, start)]
    index = count(1)
    open_set, closed = {start}, set()
    came_from, g = {}, {start: 0.0}
    iterations = 0
    while heap and open_set and (max_iterations <= 0 or iterations < max_iterations):
        iterations += 1
        current = heapq.heappop(heap)[3]
        if env.is_at_goal(current, agent_name):
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return [s.location.point for s in reversed(path)]
        open_set.discard(current)
        closed.add(current)
        for neighbor in env.get_neighbors(current):
            if neighbor in closed:
                continue
            tentative = g[current] + env.get_step_cost(current, neighbor)
            if neighbor not in open_set:
                open_set.add(neighbor)
            elif tentative >= g.get(neighbor, float("inf")):
                continue
            came_from[neighbor] = current
            g[neighbor] = tentative
            h = env.admissible_heuristic(neighbor, agent_name)
            heapq.heappush(heap, (tentative + h, h, next(index), neighbor))
    return None
