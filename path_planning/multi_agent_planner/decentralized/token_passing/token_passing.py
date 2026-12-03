"""Token Passing for lifelong MAPD with delays: TP, k-TP and p-TP, ported from Lodz97's
``Simulation/TP_with_recovery.py`` (``TokenPassingRecovery`` with ``new_recovery=True``; MIT, (c) 2021
Giacomo Lodigiani, see ``LICENSE_Lodz97``). Lodigiani et al., "Robust Multi-Agent Pickup and Delivery
with Delays" (k-TP / p-TP).

The token holds every agent's committed path (index i = i steps from now). Each step, agents that were
held back are cut to where they stand and re-planned; every idle agent (path of length 1) takes, in
random order, the nearest free task (Manhattan distance to its first waypoint) and plans to each of its
waypoints in turn with space-time A* around the other agents' paths; an agent with nothing to do parks at
the nearest free non-task endpoint unless it may idle where it is. Robustness:

- ``k`` (k-TP): each point of another agent's path is blocked from ``k`` steps before to ``k`` steps after
  the agent is due there, so a path survives up to ``k`` delays of the others without a conflict;
- ``p_max`` < 1 with ``pd`` (p-TP): a planned path whose probability of a conflict (each agent delayed with
  probability ``pd`` per step, see ``MarkovChains``) exceeds ``p_max`` is re-planned (up to ``p_iter``
  times) with its likeliest conflict point blocked.

``task_swaps`` (TPTS, Token Passing with Task Swaps; Ma et al., "Lifelong Multi-Agent Path Finding for
Online Pickup and Delivery Tasks", AAMAS 2017): an idle agent also considers, nearest first, the tasks of
agents still on their way to the pickup; it takes one if it reaches the pickup sooner than that agent
would, which then gives the task up (stops where it is) and looks for a task at once itself.

Point agents on a grid only (unit moves on cell centres), as in the original. Differences from it:
points are the map's cell centres (``resolution`` apart); a task may have more than two waypoints (planned
leg by leg); ``get_closest_task_name`` takes the nearest task (the original never updated its running
best distance, so it took the last task nearer than a random first one); the random cell of a deadlock
recovery is drawn a bounded number of times.
"""
from __future__ import annotations

import random
from collections import defaultdict

from path_planning.multi_agent_planner.decentralized.neural_attf.CBS.cbs import Environment
from path_planning.multi_agent_planner.decentralized.token_passing import a_star
from path_planning.multi_agent_planner.decentralized.token_passing.markov_chains import MarkovChains


def _pt(p) -> tuple:
    return tuple(float(c) for c in p)


class TokenPassing:
    def __init__(self, graph_map, agents, non_task_endpoints, k: int = 0, p_max: float = 1.0, pd=None,
                 p_iter: int = 1, a_star_max_iter: int = 4000, deadlock_patience: int = 5,
                 deadlock_radius: int = 4, task_swaps: bool = False, seed: int = 0):
        """``graph_map``: a grid ``GraphSampler``; ``agents``: dicts with ``name`` and ``start`` (roadmap frame;
        no ``"agent"`` body); ``non_task_endpoints``: the parking points (at least one per agent)."""
        if not getattr(graph_map, "use_discrete_space", False):
            raise ValueError("Token Passing plans on grid maps only (use_discrete_space)")
        if any(a.get("agent") is not None for a in agents):
            raise ValueError("Token Passing plans point agents only (no agent bodies)")
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k!r}")
        if not 0.0 <= p_max <= 1.0:
            raise ValueError(f"p_max must be in [0, 1], got {p_max!r}")
        if k and p_max < 1.0:
            raise ValueError("k-robustness (k > 0) and p-robustness (p_max < 1) cannot be combined")
        if p_max < 1.0 and pd is None:
            raise ValueError("p-robustness (p_max < 1) needs pd, the delay probability")
        if pd is not None and not 0.0 <= pd < 1.0:
            raise ValueError(f"pd must be in [0, 1), got {pd!r}")
        if p_iter < 1:
            raise ValueError(f"p_iter must be >= 1, got {p_iter!r}")
        if len(agents) > len(non_task_endpoints):
            raise ValueError("more agents than non-task endpoints: the instance is not well-formed")
        self.graph_map = graph_map
        self.agents = agents
        self.non_task_endpoints = [_pt(p) for p in non_task_endpoints]
        self._endpoint_set = set(self.non_task_endpoints)
        self.k = int(k)
        self.p_max = float(p_max)
        self.pd = pd if p_max < 1.0 else None
        self.p_iter = int(p_iter) if p_max < 1.0 else 1
        self.a_star_max_iter = int(a_star_max_iter)
        self.deadlock_patience = int(deadlock_patience)
        self.deadlock_radius = int(deadlock_radius)
        self.task_swaps = bool(task_swaps)
        self.rng = random.Random(seed)
        self.resolution = float(getattr(graph_map, "resolution", 1.0))
        self._static_blocked = {}
        self.token = {}
        self.init_token()

    # ------------------------------------------------------------------ token
    def init_token(self):
        t = self.token
        t["agents"] = {}
        t["tasks"] = {}
        t["task_agent"] = {}                 # task -> the one agent that may take it (tasks limited to one)
        t["start_tasks_times"] = {}
        t["completed_tasks_times"] = {}
        t["agents_to_tasks"] = {}
        t["completed_tasks"] = 0
        t["n_replans"] = 0
        t["n_swaps"] = 0
        t["path_ends"] = set()
        t["occupied_non_task_endpoints"] = set()
        t["delayed_agents"] = []
        t["delayed_agents_to_reach_task_start"] = []
        t["prob_exceeded"] = False
        t["deadlock_count_per_agent"] = defaultdict(int)
        for a in self.agents:
            start = _pt(a["start"])
            t["agents"][a["name"]] = [start]
            t["path_ends"].add(start)

    def update_tasks(self, t: int, new_tasks) -> None:
        """Add tasks released at step ``t``: dicts with ``task_name`` and ``waypoints`` (>= 1 point; the
        original's ``start`` / ``goal`` too), optionally ``agent`` (the one agent that may take it)."""
        for task in new_tasks:
            wps = task["waypoints"] if "waypoints" in task else [task["start"], task["goal"]]
            self.token["tasks"][task["task_name"]] = [_pt(p) for p in wps]
            self.token["start_tasks_times"][task["task_name"]] = t
            if task.get("agent") is not None:
                self.token["task_agent"][task["task_name"]] = task["agent"]

    # ------------------------------------------------------------- getters
    def get_token(self):
        return self.token

    def get_completed_tasks(self):
        return self.token["completed_tasks"]

    def get_completed_tasks_times(self):
        return self.token["completed_tasks_times"]

    def get_n_replans(self):
        return self.token["n_replans"]

    def get_k(self):
        return self.k

    def get_n_swaps(self):
        return self.token["n_swaps"]

    def get_idle_agents(self) -> dict:
        return {name: path for name, path in self.token["agents"].items() if len(path) == 1}

    # ------------------------------------------------------------- helpers
    @staticmethod
    def admissible_heuristic(a, b) -> float:
        return sum(abs(x - y) for x, y in zip(a, b))

    def get_closest_task_name(self, available_tasks: dict, agent_pos):
        """The task whose first waypoint is nearest ``agent_pos`` (the first such one)."""
        return min(available_tasks, key=lambda name: self.admissible_heuristic(available_tasks[name][0], agent_pos))

    def get_moving_obstacles_agents(self, time_start: int):
        """``(moving, rest)``: ``moving[(x, y, s)]`` = the agent at ``(x, y)`` ``s`` steps after ``time_start``
        (each point of a moving path held from ``k`` steps before to ``k`` steps after), ``rest[(x, y)]`` =
        the first step it is blocked for good (where a moving path ends)."""
        moving, rest = {}, {}
        for name, path in self.token["agents"].items():
            if len(path) > time_start and len(path) > 1:
                for i in range(time_start, len(path)):
                    s = i - time_start
                    x, y = path[i][0], path[i][1]
                    moving[(x, y, s)] = name
                    for j in range(1, self.k + 1):
                        if i - j >= time_start:
                            moving[(x, y, s - j)] = name
                        moving[(x, y, s + j)] = name
                    if i == len(path) - 1:
                        key = _pt(path[i])
                        rest[key] = min(rest.get(key, s), s)
        return moving, rest

    def get_idle_obstacles_agents(self, agents_paths, delayed_agents, time_start: int) -> set:
        obstacles = set()
        for path in agents_paths:
            if len(path) == 1:
                obstacles.add(_pt(path[0]))
            if 1 < len(path) <= time_start:
                obstacles.add(_pt(path[-1]))
        for name in delayed_agents:
            obstacles.add(_pt(self.token["agents"][name][0]))
        return obstacles

    def check_safe_idle(self, agent_pos) -> bool:
        """An agent may idle where it is unless that is a waypoint of a pending task or a start / goal of
        an assigned one."""
        for task in self.token["tasks"].values():
            if agent_pos in task:
                return False
        return agent_pos not in self.get_agents_to_tasks_starts_goals()

    def get_closest_non_task_endpoint(self, agent_pos):
        free = [ep for ep in self.non_task_endpoints if ep not in self.token["occupied_non_task_endpoints"]]
        if not free:
            raise RuntimeError("no free non-task endpoint: is the instance well-formed?")
        return min(free, key=lambda ep: self.admissible_heuristic(ep, agent_pos))

    def update_ends(self, agent_pos) -> None:
        agent_pos = _pt(agent_pos)
        if agent_pos in self.token["path_ends"]:
            self.token["path_ends"].remove(agent_pos)
        elif agent_pos in self.token["occupied_non_task_endpoints"]:
            self.token["occupied_non_task_endpoints"].remove(agent_pos)

    def get_agents_to_tasks_goals(self) -> set:
        return {e["goal"] for e in self.token["agents_to_tasks"].values()}

    def get_agents_to_tasks_starts_goals(self) -> set:
        out = set()
        for e in self.token["agents_to_tasks"].values():
            out.add(e["start"])
            out.add(e["goal"])
        return out

    # ------------------------------------------------------------- planning
    def _plan_leg(self, agent_name, start, goal, all_idle_agents, all_delayed_agents, time_start):
        """One A* leg ``start -> goal`` starting ``time_start`` steps from now (point list, or None)."""
        moving, rest = self.get_moving_obstacles_agents(time_start)
        idle = self.get_idle_obstacles_agents(all_idle_agents.values(), all_delayed_agents, time_start)
        env = Environment(self.graph_map, [{"name": agent_name, "start": start, "goal": goal}], obstacles=idle,
                          moving_obstacles=moving, astar_max_iterations=self.a_star_max_iter,
                          heuristic_type="manhattan", static_blocked=self._static_blocked, rest_obstacles=rest)
        return self.search(env, agent_name, rest)

    def search(self, env, agent_name, rest):
        """A* in ``env``; with p-robustness, re-planned (up to ``p_iter`` times) while the conflict
        probability of the path exceeds ``p_max``, blocking its likeliest conflict point from step 1 on."""
        if self.p_max >= 1.0:
            return a_star.search(env, agent_name, self.a_star_max_iter)
        self.token["prob_exceeded"] = False
        chains = MarkovChains(self.token["agents"], self.pd)
        path = None
        for _ in range(self.p_iter):
            path = a_star.search(env, agent_name, self.a_star_max_iter)
            if not path or len(path) <= 1:
                break
            conflict = chains.conflict_prob(path)
            if conflict["prob"] <= self.p_max:
                break
            self.token["prob_exceeded"] = True
            path = None
            if conflict["pos_max_conf"] is not None:
                pos = _pt(conflict["pos_max_conf"])
                rest[pos] = min(rest.get(pos, 1), 1)
        return path

    def _plan_route(self, agent_name, agent_pos, waypoints, all_idle_agents, all_delayed_agents):
        """``agent_pos -> waypoints[0] -> ...``, each leg from where (and when) the last one ended, as one
        point list; None if a leg fails."""
        route, at, offset = [agent_pos], agent_pos, 0
        for wp in waypoints:
            leg = self._plan_leg(agent_name, at, wp, all_idle_agents, all_delayed_agents, offset)
            if not leg:
                return None
            route += leg[1:]
            offset += len(leg) - 1
            at = wp
        return route

    def go_to_closest_non_task_endpoint(self, agent_name, agent_pos, all_idle_agents, all_delayed_agents):
        endpoint = self.get_closest_non_task_endpoint(agent_pos)
        path = self._plan_leg(agent_name, agent_pos, endpoint, all_idle_agents, all_delayed_agents, 0)
        if not path:
            self.deadlock_recovery(agent_name, agent_pos, all_idle_agents, all_delayed_agents)
            return
        self.update_ends(agent_pos)
        self.token["occupied_non_task_endpoints"].add(endpoint)
        self.token["agents_to_tasks"][agent_name] = {"task_name": "safe_idle", "start": agent_pos, "goal": endpoint,
                                                     "waypoints": [endpoint], "predicted_cost": 0}
        self.token["agents"][agent_name] = path

    def get_random_close_cell(self, agent_pos, r: int, tries: int = 1000):
        """A random free roadmap node within ``r`` cells (per axis) of ``agent_pos`` that is no path end,
        occupied endpoint or assigned goal; None if ``tries`` draws find none."""
        nodes = self.graph_map.pos_index_dict
        goals = self.get_agents_to_tasks_goals()
        offsets = range(-r - 1, r + 1)
        for _ in range(tries):
            cell = (agent_pos[0] + self.rng.choice(offsets) * self.resolution,
                    agent_pos[1] + self.rng.choice(offsets) * self.resolution)
            if cell not in nodes:                 # off the map
                continue
            if (cell not in self.token["path_ends"] and cell not in self.token["occupied_non_task_endpoints"]
                    and cell not in goals and not self.graph_map.in_collision(cell)):
                return cell
        return None

    def deadlock_recovery(self, agent_name, agent_pos, all_idle_agents, all_delayed_agents) -> None:
        """After ``deadlock_patience`` failed plans in a row, move the agent to a random nearby cell."""
        self.token["deadlock_count_per_agent"][agent_name] += 1
        if self.token["deadlock_count_per_agent"][agent_name] < self.deadlock_patience:
            return
        self.token["deadlock_count_per_agent"][agent_name] = 0
        cell = self.get_random_close_cell(agent_pos, self.deadlock_radius)
        if cell is None:
            return
        path = self._plan_leg(agent_name, agent_pos, cell, all_idle_agents, all_delayed_agents, 0)
        if path:
            self.update_ends(agent_pos)
            self.token["agents"][agent_name] = path

    # ------------------------------------------------------------- one step
    def time_forward(self, t: int, positions: dict, delayed_agents) -> None:
        """Plan step ``t``: ``positions`` = ``{agent: point}`` now, ``delayed_agents`` = the agents to
        re-plan (held back, or delayed ``k`` times with ``replan_every_k_delays``)."""
        token = self.token
        # 1) completions, and how far along its waypoints each busy agent is
        for name in token["agents"]:
            pos = _pt(positions[name])
            entry = token["agents_to_tasks"].get(name)
            if entry is None:
                continue
            wps, k = entry["waypoints"], entry.get("next_wp", 0)
            while k < len(wps) and pos == wps[k]:
                k += 1
            entry["next_wp"] = k
            if pos == entry["goal"] and len(token["agents"][name]) == 1:
                if entry["task_name"] != "safe_idle":
                    token["completed_tasks"] += 1
                    token["completed_tasks_times"][entry["task_name"]] = t
                token["agents_to_tasks"].pop(name)

        # 2) agents held back: cut to where they stand, re-planned below
        token["delayed_agents"] = list(delayed_agents)
        for name in token["delayed_agents"]:
            path = token["agents"][name]
            token["n_replans"] += 1
            self.update_ends(path[-1])
            if path[0] in self._endpoint_set:
                token["occupied_non_task_endpoints"].add(path[0])
            else:
                token["path_ends"].add(path[0])
            entry = token["agents_to_tasks"].get(name)
            if entry is not None and entry["start"] not in path:
                token["delayed_agents_to_reach_task_start"].append(name)
            token["agents"][name] = [path[0]]

        # 3) idle agents, in random order: resume their task, take the nearest free one, idle or park
        idle_agents = self.get_idle_agents()
        while idle_agents:
            name = self.rng.choice(list(idle_agents))
            self._get_task(name, _pt(idle_agents.pop(name)[0]))

    def _others(self, name):
        """The token paths and delayed agents other than ``name``'s, as the planner of ``name`` sees them."""
        return ({n: p for n, p in self.token["agents"].items() if n != name},
                [n for n in self.token["delayed_agents"] if n != name])

    def _free_tasks(self, name, agent_pos) -> dict:
        """The pending tasks ``name`` may take: neither end on another path's end or an assigned goal."""
        token = self.token
        ends = token["path_ends"] - {agent_pos}
        goals = self.get_agents_to_tasks_goals()
        out = {}
        for task_name, task in token["tasks"].items():
            if token["task_agent"].get(task_name, name) != name:
                continue
            if task[0] in ends or task[-1] in ends or task[0] in goals or task[-1] in goals:
                continue
            out[task_name] = task
        return out

    def _swappable_tasks(self, name, agent_pos) -> dict:
        """TPTS: ``{task: owner}`` for the tasks of other agents still on their way to the pickup (a path
        that is not just where they stand), that ``name`` may take: neither end on a path end or an
        assigned goal other than the owner's."""
        token = self.token
        out = {}
        for owner, entry in token["agents_to_tasks"].items():
            if owner == name or entry["task_name"] == "safe_idle" or entry.get("next_wp", 0) != 0:
                continue
            path = token["agents"][owner]
            if len(path) <= 1 or entry["start"] not in path:
                continue
            if token["task_agent"].get(entry["task_name"], name) != name:
                continue
            ends = token["path_ends"] - {agent_pos, path[-1]}
            goals = {e["goal"] for n, e in token["agents_to_tasks"].items() if n != owner}
            task = entry["waypoints"]
            if task[0] in ends or task[-1] in ends or task[0] in goals or task[-1] in goals:
                continue
            out[entry["task_name"]] = owner
        return out

    def _commit(self, name, agent_pos, entry, route) -> None:
        token = self.token
        if name in token["delayed_agents_to_reach_task_start"]:
            token["delayed_agents_to_reach_task_start"].remove(name)
        self.update_ends(agent_pos)
        token["path_ends"].add(route[-1])
        entry["predicted_cost"] = len(route)
        token["agents_to_tasks"][name] = entry
        token["agents"][name] = route

    def _get_task(self, name, agent_pos, depth: int = 0) -> None:
        """Token for idle agent ``name`` at ``agent_pos``: resume its task, take one (with ``task_swaps``,
        possibly another agent's), or idle / park."""
        token = self.token
        all_idle_agents, all_delayed_agents = self._others(name)
        entry = token["agents_to_tasks"].get(name)
        if entry is not None:
            remaining = entry["waypoints"][entry.get("next_wp", 0):] or [entry["goal"]]
            route = self._plan_route(name, agent_pos, remaining, all_idle_agents, all_delayed_agents)
            if route is None:
                if not token["delayed_agents"] and not token["prob_exceeded"]:
                    self.deadlock_recovery(name, agent_pos, all_idle_agents, all_delayed_agents)
                return
            self._commit(name, agent_pos, entry, route)
            return
        available = self._free_tasks(name, agent_pos)
        owners = self._swappable_tasks(name, agent_pos) if self.task_swaps and depth <= len(self.agents) else {}
        if not available and not owners:
            if not self.check_safe_idle(agent_pos):
                self.go_to_closest_non_task_endpoint(name, agent_pos, all_idle_agents, all_delayed_agents)
            return
        # nearest first; a free task is planned (its failure ends the search, as in TP), another agent's
        # is taken only if this agent gets to its pickup sooner
        tasks = dict(available)
        for task_name, owner in owners.items():
            tasks[task_name] = token["agents_to_tasks"][owner]["waypoints"]
        order = sorted(tasks, key=lambda n: self.admissible_heuristic(tasks[n][0], agent_pos))
        for task_name in order:
            owner = owners.get(task_name)
            if owner is None:
                task = available[task_name]
                route = self._plan_route(name, agent_pos, task, all_idle_agents, all_delayed_agents)
                if route is None:
                    if not token["delayed_agents"] and not token["prob_exceeded"]:
                        self.deadlock_recovery(name, agent_pos, all_idle_agents, all_delayed_agents)
                    return
                token["tasks"].pop(task_name)
                self._commit(name, agent_pos, {"task_name": task_name, "start": task[0], "goal": task[-1],
                                               "waypoints": list(task), "next_wp": 0}, route)
                return
            if self._swap(name, agent_pos, owner, depth):
                return
        if not available and not self.check_safe_idle(agent_pos):
            self.go_to_closest_non_task_endpoint(name, agent_pos, *self._others(name))

    def _swap(self, name, agent_pos, owner, depth) -> bool:
        """TPTS: take ``owner``'s task if ``name`` reaches its pickup sooner; ``owner`` then stops where it
        is and gets a task itself. False (nothing changed) otherwise."""
        token = self.token
        old_path, old_entry = token["agents"][owner], token["agents_to_tasks"][owner]
        task = old_entry["waypoints"]
        owner_arrives = old_path.index(task[0])
        # one cell per step: no path gets there sooner than the grid distance (skips hopeless plans)
        if self.admissible_heuristic(agent_pos, task[0]) / self.resolution >= owner_arrives - 1e-9:
            return False
        token["agents"][owner] = [old_path[0]]          # plan as if the owner had stopped
        all_idle_agents, all_delayed_agents = self._others(name)
        route = self._plan_route(name, agent_pos, task, all_idle_agents, all_delayed_agents)
        if route is None or route.index(task[0]) >= owner_arrives:
            token["agents"][owner] = old_path
            return False
        # the owner gives the task up where it stands
        self.update_ends(old_path[-1])
        if old_path[0] in self._endpoint_set:
            token["occupied_non_task_endpoints"].add(old_path[0])
        else:
            token["path_ends"].add(old_path[0])
        token["agents_to_tasks"].pop(owner)
        if owner in token["delayed_agents_to_reach_task_start"]:
            token["delayed_agents_to_reach_task_start"].remove(owner)
        self._commit(name, agent_pos, {**old_entry, "next_wp": 0}, route)
        token["n_swaps"] += 1
        self._get_task(owner, _pt(old_path[0]), depth + 1)
        return True
