"""Fixed-size observations and the Gymnasium spaces of the MAPD environment.

Per agent (``D`` = 2 or 3, the map's dimension; relative positions are ``other - own``):

- ``self``    (D + 6): position, cos / sin of the yaw, max speed (0: unit moves), reach, held this tick
  (0 / 1), holds a claim (0 / 1);
- ``task``    (D + 2): the claimed task's next waypoint (relative), waypoints left, valid (0 / 1);
- ``tasks``   (K, 2D + 3): the K nearest unclaimed tasks this agent may take: first waypoint and last
  waypoint (relative), number of waypoints, time since release, valid;
- ``agents``  (M, D + 4): the M nearest other agents: position (relative), cos / sin of the yaw, reach, valid.

``claim`` index ``i`` of the action (1..K) refers to row ``i - 1`` of ``tasks``.
"""
from __future__ import annotations

import math

import numpy as np


def _spaces():
    try:
        from gymnasium import spaces
    except ImportError as e:                                      # pragma: no cover
        raise ImportError("the MAPD environment needs gymnasium and pettingzoo: "
                          "pip install 'path-planning[marl]' (or gymnasium pettingzoo)") from e
    return spaces


def observation_space(dim, k_tasks, m_agents):
    spaces = _spaces()
    box = lambda *shape: spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
    return spaces.Dict({"self": box(dim + 6), "task": box(dim + 2), "tasks": box(k_tasks, 2 * dim + 3),
                        "agents": box(m_agents, dim + 4)})


def action_space(dim, k_tasks, max_speed, bounds):
    spaces = _spaces()
    lo = np.array([b[0] for b in bounds], dtype=np.float32)
    hi = np.array([b[1] for b in bounds], dtype=np.float32)
    v = np.float32(max_speed if max_speed else max(float(np.max(hi - lo)), 1.0))
    return spaces.Dict({"mode": spaces.Discrete(4), "target": spaces.Box(lo, hi, dtype=np.float32),
                        "velocity": spaces.Box(-v, v, shape=(dim,), dtype=np.float32),
                        "claim": spaces.Discrete(k_tasks + 1)})


def yaw_of(heading) -> float:
    """A schedule heading (degrees; ``(yaw, pitch)`` in 3D; None) as the yaw in radians (None: 0)."""
    if heading is None:
        return 0.0
    return math.radians(heading[0] if isinstance(heading, tuple) else heading)


def build(env, name, unclaimed=None):
    """``(observation, visible task names)`` of agent ``name``. ``unclaimed``: ``env.book.unclaimed()``,
    when the caller builds every agent's observation of one tick (it is the same for all)."""
    dim, K, M = env.dim, env.k_tasks, env.m_agents
    here = np.asarray(env.poses[name], dtype=float)
    body = env.bodies[name]
    yaw = yaw_of(env.headings.get(name))
    book = env.book
    own = np.zeros(dim + 6, dtype=np.float32)
    own[:dim] = here
    own[dim:dim + 6] = [math.cos(yaw), math.sin(yaw), (body.max_speed or 0.0) if body else 0.0,
                        body.reach if body else 0.0, float(name in env.last_held),
                        float(name in book.claim_of)]

    task = np.zeros(dim + 2, dtype=np.float32)
    wp, left = book.target(name)
    if wp is not None:
        task[:dim] = np.asarray(wp) - here
        task[dim:] = [left, 1.0]

    candidates = [n for n in (book.unclaimed() if unclaimed is None else unclaimed) if book.allowed(n, name, env.types[name])]
    candidates.sort(key=lambda n: math.dist(book.tasks[n]["waypoints"][0], here))
    visible = candidates[:K]
    tasks = np.zeros((K, 2 * dim + 3), dtype=np.float32)
    for row, n in enumerate(visible):
        wps = book.tasks[n]["waypoints"]
        tasks[row, :dim] = np.asarray(wps[0]) - here
        tasks[row, dim:2 * dim] = np.asarray(wps[-1]) - here
        tasks[row, 2 * dim:] = [len(wps), env.t - book.released_at[n], 1.0]

    others = sorted((n for n in env.possible_agents if n != name), key=lambda n: math.dist(env.poses[n], here))[:M]
    agents = np.zeros((M, dim + 4), dtype=np.float32)
    for row, n in enumerate(others):
        b = env.bodies[n]
        y = yaw_of(env.headings.get(n))
        agents[row, :dim] = np.asarray(env.poses[n]) - here
        agents[row, dim:] = [math.cos(y), math.sin(y), b.reach if b else 0.0, 1.0]
    return {"self": own, "task": task, "tasks": tasks, "agents": agents}, visible
