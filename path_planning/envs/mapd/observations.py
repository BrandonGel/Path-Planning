"""Fixed-size observations and the Gymnasium spaces of the MAPD environment.

Per agent (``D`` = 2 or 3, the map's dimension; relative positions are ``other - the agent's position``):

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
    """``(observation, visible task names)`` of agent ``name``. ``unclaimed``: ``env.task_book.unclaimed()``,
    when the caller builds every agent's observation of one tick (it is the same for all)."""
    dim, K, M = env.dim, env.k_tasks, env.m_agents
    agent_pos = np.asarray(env.poses[name], dtype=float)
    agent_body = env.bodies[name]                       # None: a point particle
    yaw = yaw_of(env.headings.get(name))
    task_book = env.task_book

    # "self": position, cos / sin of the yaw, max speed, reach, held this tick, holds a claim
    agent_obs = np.zeros(dim + 6, dtype=np.float32)
    agent_obs[:dim] = agent_pos
    agent_obs[dim:] = [math.cos(yaw), math.sin(yaw),
                       (agent_body.max_speed or 0.0) if agent_body else 0.0,
                       agent_body.reach if agent_body else 0.0,
                       float(name in env.last_held), float(name in task_book.claim_of)]

    # "task": the claimed task's next waypoint (relative), waypoints left (counting it), valid
    task_obs = np.zeros(dim + 2, dtype=np.float32)
    waypoint, left = task_book.target(name)
    if waypoint is not None:
        task_obs[:dim] = np.asarray(waypoint) - agent_pos
        task_obs[dim:] = [left, 1.0]

    # "tasks": the K nearest (by first waypoint) unclaimed tasks this agent may take: first and last
    # waypoint (relative), number of waypoints, ticks since release, valid
    open_unclaimed = task_book.unclaimed() if unclaimed is None else unclaimed
    candidates = [n for n in open_unclaimed if task_book.allowed(n, name, env.types[name])]
    candidates.sort(key=lambda n: math.dist(task_book.tasks[n]["waypoints"][0], agent_pos))
    visible = candidates[:K]
    tasks_obs = np.zeros((K, 2 * dim + 3), dtype=np.float32)
    for row, n in enumerate(visible):
        waypoints = task_book.tasks[n]["waypoints"]
        tasks_obs[row, :dim] = np.asarray(waypoints[0]) - agent_pos
        tasks_obs[row, dim:2 * dim] = np.asarray(waypoints[-1]) - agent_pos
        tasks_obs[row, 2 * dim:] = [len(waypoints), env.t - task_book.released_at[n], 1.0]

    # "agents": the M nearest other agents: position (relative), cos / sin of the yaw, reach, valid
    others = sorted((n for n in env.possible_agents if n != name),
                    key=lambda n: math.dist(env.poses[n], agent_pos))[:M]
    other_agents_obs = np.zeros((M, dim + 4), dtype=np.float32)
    for row, n in enumerate(others):
        other_body = env.bodies[n]
        other_yaw = yaw_of(env.headings.get(n))
        other_agents_obs[row, :dim] = np.asarray(env.poses[n]) - agent_pos
        other_agents_obs[row, dim:] = [math.cos(other_yaw), math.sin(other_yaw),
                                       other_body.reach if other_body else 0.0, 1.0]
    return {"self": agent_obs, "task": task_obs, "tasks": tasks_obs, "agents": other_agents_obs}, visible


class ObservationBuilder:
    """Every agent's observation of one tick at once, vectorized: the same values as ``build`` (which stays
    the readable definition) in a few numpy calls instead of a Python sort per agent. Squared distances are
    sorted (stable), so ties keep ``build``'s order: other agents in ``possible_agents`` order, tasks in
    release order. Per-agent constants and per-task arrays are cached (tasks never change once released)."""

    def __init__(self, env):
        self.names = list(env.possible_agents)
        self.index = {name: i for i, name in enumerate(self.names)}
        bodies = [env.bodies[n] for n in self.names]
        self.speed = np.array([(b.max_speed or 0.0) if b else 0.0 for b in bodies])
        self.reach = np.array([b.reach if b else 0.0 for b in bodies])
        self.types = [env.types[n] for n in self.names]
        self._task = {}        # task name -> (first waypoint, last waypoint, n waypoints, allowed mask over agents)

    def _task_arrays(self, task_book, task_name):
        cached = self._task.get(task_name)
        if cached is None:
            waypoints = task_book.tasks[task_name]["waypoints"]
            allowed = np.array([task_book.allowed(task_name, n, t) for n, t in zip(self.names, self.types)])
            cached = self._task[task_name] = (np.asarray(waypoints[0], dtype=float),
                                              np.asarray(waypoints[-1], dtype=float), len(waypoints), allowed)
        return cached

    def build_all(self, env, unclaimed):
        """``({name: observation}, {name: visible task names})`` for the agents in ``env.agents``."""
        dim, K, M = env.dim, env.k_tasks, env.m_agents
        task_book = env.task_book
        N = len(self.names)
        pos = np.array([env.poses[n] for n in self.names], dtype=float)                  # (N, D)
        yaw = np.array([yaw_of(env.headings.get(n)) for n in self.names])
        cos, sin = np.cos(yaw), np.sin(yaw)
        held = np.array([n in env.last_held for n in self.names], dtype=float)
        claimed = np.array([n in task_book.claim_of for n in self.names], dtype=float)

        # "agents": the M nearest others (self excluded), stable by squared distance
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)                          # (N, N)
        np.fill_diagonal(d2, np.inf)
        m = min(M, N - 1)
        near = np.argsort(d2, axis=1, kind="stable")[:, :m]                              # (N, m)

        # "tasks": the K nearest allowed unclaimed tasks, stable by squared distance to the first waypoint
        T = len(unclaimed)
        if T:
            arrays = [self._task_arrays(task_book, n) for n in unclaimed]
            first = np.stack([a[0] for a in arrays])                                     # (T, D)
            last = np.stack([a[1] for a in arrays])
            n_wp = np.array([a[2] for a in arrays], dtype=float)
            waited = np.array([env.t - task_book.released_at[n] for n in unclaimed], dtype=float)
            allowed = np.stack([a[3] for a in arrays], axis=1)                           # (N, T)
            t2 = ((pos[:, None, :] - first[None, :, :]) ** 2).sum(-1)
            t2[~allowed] = np.inf
            k = min(K, T)
            best = np.argsort(t2, axis=1, kind="stable")[:, :k]                          # (N, k)

        obs, visible = {}, {}
        for name in env.agents:
            i = self.index[name]
            here = pos[i]
            agent_obs = np.zeros(dim + 6, dtype=np.float32)
            agent_obs[:dim] = here
            agent_obs[dim:] = [cos[i], sin[i], self.speed[i], self.reach[i], held[i], claimed[i]]

            task_obs = np.zeros(dim + 2, dtype=np.float32)
            waypoint, left = task_book.target(name)
            if waypoint is not None:
                task_obs[:dim] = np.asarray(waypoint) - here
                task_obs[dim:] = [left, 1.0]

            tasks_obs = np.zeros((K, 2 * dim + 3), dtype=np.float32)
            names_i = []
            if T:
                rows = best[i][np.isfinite(t2[i, best[i]])]
                r = len(rows)
                tasks_obs[:r, :dim] = first[rows] - here
                tasks_obs[:r, dim:2 * dim] = last[rows] - here
                tasks_obs[:r, 2 * dim] = n_wp[rows]
                tasks_obs[:r, 2 * dim + 1] = waited[rows]
                tasks_obs[:r, 2 * dim + 2] = 1.0
                names_i = [unclaimed[j] for j in rows]

            others = near[i]
            other_agents_obs = np.zeros((M, dim + 4), dtype=np.float32)
            other_agents_obs[:m, :dim] = pos[others] - here
            other_agents_obs[:m, dim] = cos[others]
            other_agents_obs[:m, dim + 1] = sin[others]
            other_agents_obs[:m, dim + 2] = self.reach[others]
            other_agents_obs[:m, dim + 3] = 1.0
            obs[name] = {"self": agent_obs, "task": task_obs, "tasks": tasks_obs, "agents": other_agents_obs}
            visible[name] = names_i
        return obs, visible
