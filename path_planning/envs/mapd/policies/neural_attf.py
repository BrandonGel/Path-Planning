"""Neural-ATTF (token passing; SIPP or grid low level) as a policy of ``MAPDParallelEnv``.

The planner sees only what the environment hands out: newly released tasks, where every agent stands and
who was delayed. Each step it re-plans (``NeuralATTF.time_forward``) and an agent is sent its committed path
(time-sampled waypoints) only when the planner changed it (otherwise the environment keeps following the
path it holds, which is the same), and the task the planner gave it. The environment judges progress and
completion; the planner's own bookkeeping keeps running alongside, as in ``solve_mapd``.
"""
from __future__ import annotations

import time

from path_planning.multi_agent_planner.decentralized.neural_attf.neural_attf import NeuralATTF


class NeuralATTFPolicy:
    """``graph_map``, ``agents`` (the env's ``fleet``) and ``parking`` as for ``NeuralATTF``; the other
    keyword arguments go to it (``heuristic_type``, ``low_level``, ``timestep_duration``, ...)."""

    name = "neural_attf"

    def __init__(self, graph_map, agents, parking, **planner_kwargs):
        self.planner = NeuralATTF(graph_map, agents, parking, **planner_kwargs)
        self.algo_time = 0.0
        self.paths_sent = 0
        self._synced = set()      # agents whose kept path in the env is their token path (trimmed alike)

    def act(self, obs, infos, world) -> dict:
        token = self.planner.get_token()
        for name, info in infos.items():          # the entries the agents used up last tick
            n = info.get("consumed", 0)
            if n:
                token["agents"][name] = token["agents"][name][n:]
        t = world["t"]
        if world["new_tasks"]:
            self.planner.update_tasks(t, world["new_tasks"])
        positions = {name: agent["pose"] for name, agent in world["agents"].items()}
        delayed = set(world["delayed"])       # a set, iterated as Simulation's list(self.delayed_agents)
        # The planner never edits a token path in place, it assigns a new list: a path that is still the
        # same object after time_forward is unchanged, and the env's kept path (cut by the same "consumed"
        # entries as the token's above) already equals it, so it is not sent (nor parsed) again.
        before = {name: token["agents"][name] for name in infos}
        t0 = time.time()
        self.planner.time_forward(t + 1, positions, list(delayed))
        self.algo_time += time.time() - t0
        actions = {}
        for name in infos:
            path = token["agents"][name]
            action = {}
            if path is not before[name] or name not in self._synced:
                action["path"] = path                      # parse_action copies it
                self.paths_sent += 1
            entry = token["agents_to_tasks"].get(name)
            if entry and entry.get("task_name") in world["tasks"]:
                action["claim"] = entry["task_name"]
            actions[name] = action
        self._synced = set(infos)
        return actions

    def stats(self) -> dict:
        p = self.planner
        return {"policy": self.name, "algo_time": self.algo_time, "paths_sent": self.paths_sent,
                "n_replans": p.get_n_replans(),
                "low_level_iterations": p.get_sipp_iterations(), "low_level_calls": p.get_sipp_calls(),
                "planner_completed_tasks": p.get_completed_tasks()}
