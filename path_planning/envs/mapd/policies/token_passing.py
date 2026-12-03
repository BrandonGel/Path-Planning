"""Token Passing (TP / k-TP / p-TP, ``decentralized/token_passing``) as a policy of ``MAPDParallelEnv``.

The environment plays the part of Lodz97's ``SimulationNewRecovery``: it moves the agents along their
committed paths, delays some (``delay_probability`` or scheduled ``delay_times``) and holds the ones that
would collide. Each step the planner re-plans the agents the environment **held**; an agent that was only
delayed keeps its path (k-TP paths absorb up to k delays), unless ``replan_every_k_delays`` is set: then
every k-th delay of an agent (counted while it moves) re-plans it too.
"""
from __future__ import annotations

import time

from path_planning.multi_agent_planner.decentralized.token_passing import TokenPassing


class TokenPassingPolicy:
    """``graph_map``, ``agents`` (the env's ``fleet``) and ``parking`` as for ``TokenPassing``; the other
    keyword arguments go to it (``k``, ``p_max``, ``pd``, ``p_iter``, ``task_swaps`` (TPTS), ``a_star_max_iter``,
    ``seed``)."""

    name = "token_passing"

    def __init__(self, graph_map, agents, parking, replan_every_k_delays: bool = False, **planner_kwargs):
        self.planner = TokenPassing(graph_map, agents, parking, **planner_kwargs)
        self.replan_every_k_delays = bool(replan_every_k_delays) and self.planner.k > 0
        self.times_delayed = {a["name"]: 0 for a in agents}
        self.algo_time = 0.0
        self.paths_sent = 0
        self._synced = set()

    def act(self, obs, infos, world) -> dict:
        token = self.planner.get_token()
        for name, info in infos.items():          # the entries the agents used up last tick
            n = info.get("consumed", 0)
            if n:
                token["agents"][name] = token["agents"][name][n:]
        t = world["t"]
        if world["new_tasks"]:
            self.planner.update_tasks(t, world["new_tasks"])
        agents = world["agents"]
        replan = [name for name in world["delayed"] if agents[name]["held"]]
        if self.replan_every_k_delays:
            for name in infos:
                if len(token["agents"][name]) <= 1 or agents[name]["held"]:
                    self.times_delayed[name] = 0
                elif agents[name]["delayed"]:
                    self.times_delayed[name] += 1
                    if self.times_delayed[name] >= self.planner.k:
                        self.times_delayed[name] = 0
                        replan.append(name)
        positions = {name: agent["pose"] for name, agent in agents.items()}
        before = {name: token["agents"][name] for name in infos}
        t0 = time.perf_counter()
        self.planner.time_forward(t + 1, positions, replan)
        self.algo_time += time.perf_counter() - t0
        actions = {}
        for name in infos:
            path = token["agents"][name]
            action = {}
            if path is not before[name] or name not in self._synced:
                action["path"] = list(path)
                self.paths_sent += 1
            entry = token["agents_to_tasks"].get(name)
            want = entry["task_name"] if entry and entry.get("task_name") in world["tasks"] else None
            if agents[name].get("claim") not in (None, want):     # the task went to another agent (TPTS)
                action["release"] = True
            if want is not None:
                action["claim"] = want
            actions[name] = action
        self._synced = set(infos)
        return actions

    def stats(self) -> dict:
        p = self.planner
        return {"policy": self.name, "algo_time": self.algo_time, "paths_sent": self.paths_sent,
                "n_replans": p.get_n_replans(), "n_swaps": p.get_n_swaps(), "planner_completed_tasks": p.get_completed_tasks(),
                "k": p.k, "p_max": p.p_max, "pd": p.pd}
