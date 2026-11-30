"""Neural-ATTF (token passing; SIPP or grid low level) as a policy of ``MAPDParallelEnv``.

The planner sees only what the environment hands out: newly released tasks, where every agent stands and
who was delayed. Each step it re-plans (``NeuralATTF.time_forward``) and every agent is sent its committed
path (time-sampled waypoints) and the task the planner gave it. The environment judges progress and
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
        t0 = time.time()
        self.planner.time_forward(t + 1, positions, list(delayed))
        self.algo_time += time.time() - t0
        actions = {}
        for name in infos:
            action = {"path": token["agents"][name]}       # parse_action copies it
            entry = token["agents_to_tasks"].get(name)
            if entry and entry.get("task_name") in world["tasks"]:
                action["claim"] = entry["task_name"]
            actions[name] = action
        return actions

    def stats(self) -> dict:
        p = self.planner
        return {"policy": self.name, "algo_time": self.algo_time, "n_replans": p.get_n_replans(),
                "low_level_iterations": p.get_sipp_iterations(), "low_level_calls": p.get_sipp_calls(),
                "planner_completed_tasks": p.get_completed_tasks()}
