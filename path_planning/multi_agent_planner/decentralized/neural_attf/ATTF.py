"""
Neural-ATTF (Adaptive Token-Passing for Task assignment + Neural STA*): grid space, point particles.

The planner of https://github.com/BrandonGel/Neural-ATTF (``Simulation/ATTF.py``), on our maps: token
passing, with a time-stepped A* (``CBS/cbs.py``, ``CBS/a_star.py``) around the other agents' committed paths,
optionally guided by the U-Net encoder's cost maps (Neural STA*, ``encoder.py``). The grid is a
``GraphSampler`` in discrete space: cells are its nodes (``Node.current`` point tuples), obstacles are
checked through ``graph_map.in_collision``, and ``GridOverlay`` gives the encoder its image of the map.
Upstream's ``Simulation`` is not here: the MAPD environment (``path_planning.envs.mapd``) executes the plans
(``NeuralATTFPolicy``).

On top of upstream: tasks with any number of waypoints, tasks limited to an agent or agent types, parking
rules, a deterministic deadlock recovery, idle agents moved off other agents' paths, and a shared step table
of the committed paths (``_ShiftedMoving``).

Agents with bodies and continuous roadmaps: ``continuous_neural_attf`` (SIPP low level).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from path_planning.common.environment.map.graph_sampler import GraphSampler
from path_planning.multi_agent_planner.decentralized.neural_attf.CBS.cbs import Environment
from path_planning.multi_agent_planner.decentralized.neural_attf.grid_overlay import GridOverlay
from path_planning.multi_agent_planner.centralized.cbs.data_types import _ori_between, start_heading

try:
    import torch  # type: ignore
except ImportError:  # torch is only required when encoder is supplied
    torch = None  # type: ignore


def _as_point(p) -> Tuple[float, ...]:
    if isinstance(p, dict):
        if "z" in p:
            return (float(p["x"]), float(p["y"]), float(p["z"]))
        return (float(p["x"]), float(p["y"]))
    return tuple(float(c) for c in p)


class _Waypoint(tuple):
    """A committed per-tick waypoint: a position tuple (equality, hashing, indexing as one) that also carries
    ``yaw``, the heading the agent faces there (a ``State.ori``, degrees): that of its last move, None when
    unknown (see :func:`_with_headings`). ``via`` / ``via_t`` (the vertices passed within the tick) are
    always empty on a grid, where a tick is one cell; they are kept for the environment's path format."""

    def __new__(cls, pos, via=(), via_t=None, yaw=None):
        obj = super().__new__(cls, tuple(float(c) for c in pos))
        obj.via, obj.via_t, obj.yaw = (), None, yaw
        return obj


def _with_headings(points, heading) -> list:
    """``points`` as :class:`_Waypoint` s carrying ``yaw``: the direction of the last move made up to each
    one, ``heading`` before the first move (an agent keeps its heading while waiting)."""
    out, prev = [], None
    for p in points:
        if prev is not None and prev != tuple(p):
            heading = _ori_between(prev, tuple(p))
        out.append(_Waypoint(p, yaw=heading))
        prev = tuple(out[-1])
    return out


_SAME_CELL = 1e-9          # two points this close are the same cell


class _ShiftedMoving:
    """The low level's moving-obstacle lookup, ``(x, y, k) -> owner``: who is at ``(x, y)`` ``k`` steps after
    step ``offset`` of the committed paths, an agent holding its last cell for one more step (upstream's
    ``get_moving_obstacles_agents`` for ``time_start=offset``). Read from a table kept by path index (see
    ``NeuralATTF._point_moving_table``) instead of being built for every plan."""

    __slots__ = ("cells", "rests", "offset")

    def __init__(self, cells, rests, offset):
        self.cells, self.rests, self.offset = cells, rests, int(offset)

    def _owner(self, key):
        x, y, k = key
        i = k + self.offset
        owners = self.cells.get((x, y, i))
        if owners:
            return owners[-1]
        for owner, n in reversed(self.rests.get((x, y, i), ())):
            if n > self.offset:          # a path no longer than the offset is not moving any more
                return owner
        return None

    def __contains__(self, key):
        return self._owner(key) is not None

    def __getitem__(self, key):
        owner = self._owner(key)
        if owner is None:
            raise KeyError(key)
        return owner


class NeuralATTF:
    def __init__(
        self,
        graph_map: GraphSampler,
        agents: List[dict],
        non_task_endpoints: Sequence[Sequence[float]],
        a_star_max_iter: int = 4000,
        encoder=None,
        grid_overlay: Optional[GridOverlay] = None,
        alpha: float = 0.001,
        num_goal_wait_steps: int = 0,
        heuristic_type: str = "euclidean",
        deadlock_radius: float = 2.0,
        device: str = "cpu",
        park_retry_cooldown: int = 3,
        parking_goal_clearance: float = 0.0,
    ):
        """Token passing over the grid ``graph_map`` for ``agents``: dicts with ``name`` and ``start``
        (optionally a start ``yaw``, degrees), all point particles moving one cell per step.

        - ``non_task_endpoints``: the parking cells.
        - ``a_star_max_iter``: the low level's expansion budget (at least 10 per node).
        - ``encoder`` + ``grid_overlay`` (+ ``device``): the U-Net and its image of the map, for Neural STA*
          (None: plain space-time A*).
        - ``alpha``: weight of the Euclidean tie-break in the A* heuristic.
        - ``num_goal_wait_steps``: steps an agent stays on each task waypoint.
        - ``deadlock_radius``: how far a stuck agent may step aside.
        - ``park_retry_cooldown``, ``parking_goal_clearance``: see where they are set below.

        Raises for agents with a body or a map that is not a grid: use ``continuous_neural_attf``."""
        if any(a.get("agent") is not None for a in agents):
            raise ValueError("neural_attf plans point particles on a grid: for agents with bodies use "
                             "continuous_neural_attf")
        if not getattr(graph_map, "use_discrete_space", False):
            raise ValueError("neural_attf plans on a grid (a GraphSampler in discrete space): for a continuous "
                             "roadmap use continuous_neural_attf")
        self.graph_map = graph_map
        self.agents = agents
        self.assigned_tasks = set()
        self.encoder = encoder
        self.grid_overlay = grid_overlay
        self.encoder_time = 0.0            # wall seconds in the encoder (cost maps), over the run
        self.alpha = alpha
        self.num_goal_wait_steps = num_goal_wait_steps
        self.heuristic_type = heuristic_type
        self.a_star_max_iter = a_star_max_iter
        self.deadlock_radius = float(deadlock_radius)
        # An agent's type, for tasks limited to some types (its dict's "type").
        self._agent_type = {a["name"]: a.get("type") for a in agents}
        self.device = device
        self.park_retry_cooldown = int(park_retry_cooldown)
        # Idle agents avoid parking within this distance of an ACTIVE (pending/assigned)
        # delivery goal, so finished agents leave congested destination regions instead of
        # resting there and walling off the corridor for later tasks. 0 disables the rule.
        self.parking_goal_clearance = float(parking_goal_clearance)
        self._node_kdtree = None       # over graph_map.nodes (see _node_tree)
        self._node_kdtree_n = -1

        non_task_endpoints = [tuple(p) for p in non_task_endpoints]
        if len(agents) > len(non_task_endpoints):
            print(
                "There are more agents than non task endpoints, instance is not well-formed; "
                "padding with agent starts."
            )
            non_task_endpoints = non_task_endpoints + [tuple(a["start"]) for a in agents]
        self.non_task_endpoints = set(non_task_endpoints)

        # Cached extent for fallback "idle" cost used in find_closest_agent.
        bounds = np.asarray(graph_map.bounds, dtype=float)
        self._extent = float(np.sum(bounds[:, 1] - bounds[:, 0]))

        # Every committed path by step, kept up to date path by path (see _point_moving_table), and the
        # map's static collision answers per point.
        self._mv_cells, self._mv_rests, self._mv_paths = {}, {}, {}
        self._static_blocked, self._static_key = {}, None

        self.token: dict = {}
        self.init_token()

    def init_token(self):
        self.token["agents"] = {}
        self.token["agents_size"] = {}
        self.token["tasks"] = {}
        self.token["start_tasks_times"] = {}
        self.token["completed_tasks_times"] = {}
        self.token["agents_to_tasks"] = {}
        self.token["completed_tasks"] = 0
        self.token["n_replans"] = 0
        self.token["path_ends"] = set()
        self.token["occupied_non_task_endpoints"] = set()
        self.token["delayed_agents"] = []
        self.token["delayed_agents_to_reach_task_start"] = []
        # task name -> time first assigned / owning agent at assignment.
        self.token["assigned_tasks_times"] = {}
        self.token["assigned_tasks_agent"] = {}
        # agent name -> earliest step its parking dispatch may run again (back-off).
        self.token["park_retry_after"] = {}
        for a in self.agents:
            start = _Waypoint(a["start"], yaw=start_heading(a))   # given yaw, else 0
            self.token["agents"][a["name"]] = [start]
            self.token["path_ends"].add(start)
            if start in self.non_task_endpoints:
                self.token["occupied_non_task_endpoints"].add(start)
        self.token["deadlock_count_per_agent"] = defaultdict(lambda: 0)
        self.token["assigned_task_pairs"] = {}
        self.token["task_types"] = {}        # task name -> the agent types that may take it (absent: any)

    # ------------------------------------------------------------------ tasks

    def update_tasks(self, t: int, new_tasks: Iterable[dict], assigned_task_pairs: Optional[dict] = None):
        """Add tasks at tick ``t``. A task may limit who takes it: ``agent`` (one agent's name; the same
        as an ``assigned_task_pairs`` entry) or ``types`` (agent types, see the agents' ``type``)."""
        if assigned_task_pairs:
            self.token["assigned_task_pairs"].update(assigned_task_pairs)
        for new_task in new_tasks:
            if new_task.get("agent") is not None:
                self.token["assigned_task_pairs"][new_task["task_name"]] = new_task["agent"]
            if new_task.get("types") is not None:
                self.token["task_types"][new_task["task_name"]] = set(new_task["types"])
            # A task is stored as an ordered list of >=2 waypoints. A multi-leg
            # (pickup->delivery->pickup->delivery...) task is given as ``waypoints``;
            # legacy single-leg tasks give ``start``/``goal`` (kept as 2 waypoints).
            if "waypoints" in new_task:
                wpts = [tuple(p) for p in new_task["waypoints"]]
            else:
                wpts = [tuple(new_task["start"]), tuple(new_task["goal"])]
            self.token["tasks"][new_task["task_name"]] = wpts
            self.token["start_tasks_times"][new_task["task_name"]] = t

    def get_idle_agents(self) -> dict:
        agents = {}
        for name, path in self.token["agents"].items():
            if (
                name in self.token["agents_to_tasks"]
                and self.token["agents_to_tasks"][name]["task_name"] == "safe_idle"
            ):
                agents[name] = path
            if len(path) == 1:
                agents[name] = path
        return agents

    # -------------------------------------------------------------- heuristic

    def admissible_heuristic(self, task_pos, agent_pos) -> float:
        if self.heuristic_type == "manhattan":
            return sum(abs(a - b) for a, b in zip(task_pos, agent_pos))
        d2 = sum((a - b) ** 2 for a, b in zip(task_pos, agent_pos))
        if self.alpha and self.heuristic_type == "manhattan_euclidean":
            mhd = sum(abs(a - b) for a, b in zip(task_pos, agent_pos))
            return mhd + self.alpha * math.sqrt(d2)
        return math.sqrt(d2)

    # ------------------------------------------------------------ assignment

    def find_closest_agent(self, available_tasks, idle_agents, token, agents_size=None):
        pairs = []
        if agents_size is not None:
            self.token["agents_size"] = agents_size

        for agent in idle_agents.keys():
            if (
                agent in token["agents_to_tasks"]
                and token["agents_to_tasks"][agent]["task_name"] != "safe_idle"
            ):
                task_name = token["agents_to_tasks"][agent]["task_name"]
                entry = token["agents_to_tasks"][agent]
                # Remaining waypoint route of the in-progress task (legacy entries
                # only carried start/goal); ``next_wp`` is advanced in time_forward
                # step 1 as the agent reaches each waypoint, so a mid-route replan
                # resumes from the legs still to do.
                task = self._remaining_waypoints(entry)
                pairs.append((agent, task_name, task, -1))
            elif len(available_tasks) != 0:
                agent_position = idle_agents[agent][0]
                for task_name, task_positions in available_tasks.items():
                    if (
                        task_name in self.token["assigned_task_pairs"]
                        and self.token["assigned_task_pairs"][task_name] != agent
                    ):
                        continue
                    allowed = self.token["task_types"].get(task_name)
                    if allowed is not None and self._agent_type.get(agent) not in allowed:
                        continue
                    task_start = task_positions[0]
                    d = self.admissible_heuristic(task_start, agent_position)
                    pairs.append((agent, task_name, task_positions, d))

            cost = len(token["agents"][agent]) + 2.0 * self._extent
            pairs.append((agent, None, None, cost))

        pairs = sorted(pairs, key=lambda x: x[3])
        assigned_pairs = deque()
        assigned_tasks = set()
        assigned_agents = set()
        valid_pairs = []
        for pair in pairs:
            agent = pair[0]
            task_name = pair[1]
            if task_name:
                if task_name not in assigned_tasks and agent not in assigned_agents:
                    assigned_pairs.append(pair)
                    assigned_tasks.add(task_name)
                    assigned_agents.add(agent)
                    valid_pairs.append(pair)
            else:
                if agent not in assigned_agents:
                    assigned_pairs.append(pair)
                    assigned_agents.add(agent)
        return assigned_pairs, valid_pairs

    # ----------------------------------------------------------------- heading

    def _heading(self, name):
        """The heading ``name`` faces now: that of its current waypoint (0 if it carries none)."""
        here = self.token["agents"][name][0]
        yaw = getattr(here, "yaw", None)
        return start_heading({"start": here}) if yaw is None else yaw

    # ----------------------------------------------------- dynamic obstacles

    def _point_moving_table(self):
        """``(cells, rests)`` for :class:`_ShiftedMoving`: ``cells[(x, y, i)]`` lists the
        agents whose committed path is at ``(x, y)`` at index ``i``, ``rests[(x, y, len(path))]`` the
        ``(agent, len(path))`` resting there after its path ends (moving paths only, len > 1). Updated
        for the paths replaced since the last call: committed paths are only ever replaced, never
        changed in place, so an unchanged path is the same list."""
        cells, rests, seen = self._mv_cells, self._mv_rests, self._mv_paths
        paths = self.token["agents"]

        def entries(path):
            last = path[-1]
            return ([((float(p[0]), float(p[1]), i)) for i, p in enumerate(path)],
                    (float(last[0]), float(last[1]), len(path)))

        def drop(name, path):
            if len(path) > 1:
                keys, rest = entries(path)
                for key in keys:
                    owners = cells[key]
                    owners.remove(name)
                    if not owners:
                        del cells[key]
                kept = [e for e in rests[rest] if e[0] != name]
                if kept:
                    rests[rest] = kept
                else:
                    del rests[rest]

        for name in [n for n in seen if n not in paths]:
            drop(name, seen.pop(name))
        for name, path in paths.items():
            old = seen.get(name)
            if old is path:
                continue
            if old is not None:
                drop(name, old)
            if len(path) > 1:
                keys, rest = entries(path)
                for key in keys:
                    cells.setdefault(key, []).append(name)
                rests.setdefault(rest, []).append((name, len(path)))
            seen[name] = path
        return cells, rests

    def _static_cache(self) -> dict:
        """The ``{point: in_collision}`` cache for the low level (reset if the map's inflation changes)."""
        key = (id(self.graph_map), getattr(self.graph_map, "inflation_radius", None))
        if key != self._static_key:
            self._static_blocked, self._static_key = {}, key
        return self._static_blocked

    def get_idle_obstacles_agents(self, agents_paths, delayed_agents) -> set:
        """The cells of resting agents: idle, parked (or bound for a parking cell) and delayed ones."""
        obstacles: set = set()
        for name, path in agents_paths.items():
            last = path[-1]
            if len(path) == 1 or last in self.non_task_endpoints:
                obstacles.add(_as_point(last))
        for agent_name in delayed_agents:
            obstacles.add(_as_point(self.token["agents"][agent_name][0]))
        return obstacles

    # ------------------------------------------------------------- idle plan

    def check_safe_idle(self, agent_pos, agent_name) -> bool:
        # Never idle on a pending task waypoint: a resting agent there would block that task's
        # pickup / delivery.
        if self._within(agent_pos, [wp for task in self.token["tasks"].values() for wp in task], _SAME_CELL):
            return False
        if len(self.token["agents"][agent_name]) != 1:
            return False
        if self.token["agents"][agent_name][0] not in self.non_task_endpoints:
            return False
        for start_goal in self.get_agents_to_tasks_starts_goals():
            if tuple(start_goal) == tuple(agent_pos):
                return False
        # Resting in a still-active delivery region blocks the corridor for later tasks; force a
        # re-park to an endpoint clear of active goals.
        if self._near_active_goal(agent_pos):
            return False
        return True

    def _blocks_pending_tasks(self, endpoints) -> list:
        """For each of ``endpoints``: whether it is a waypoint of a pending or assigned task. Parking there
        would block that task's pickup / delivery, so such endpoints are avoided."""
        pts = [wp for task in self.token["tasks"].values() for wp in task]
        pts += list(self.get_agents_to_tasks_starts_goals())
        if not pts or not endpoints:
            return [False] * len(endpoints)
        from scipy.spatial import KDTree

        tree = KDTree(np.asarray(pts, dtype=float))
        near = tree.query_ball_point(np.asarray(endpoints, dtype=float), _SAME_CELL)
        return [bool(n) for n in near]

    @staticmethod
    def _within(point, points, radius) -> bool:
        """Whether any of ``points`` lies within ``radius`` of ``point``."""
        if not points:
            return False
        d = np.asarray(points, dtype=float) - np.asarray(point, dtype=float)
        return bool((np.einsum("ij,ij->i", d, d) <= radius * radius).any())

    def _active_task_goals(self) -> list:
        """Delivery goals of currently ACTIVE work: the last waypoint of each pending task plus
        each assigned (non-safe_idle) task's goal. Used to keep idle agents from parking in a
        still-busy destination region."""
        goals = [tuple(task[-1]) for task in self.token["tasks"].values() if len(task)]
        for info in self.token["agents_to_tasks"].values():
            if info.get("task_name") != "safe_idle" and info.get("goal") is not None:
                goals.append(tuple(info["goal"]))
        return goals

    def _near_active_goal(self, pt) -> bool:
        """True if ``pt`` is within ``parking_goal_clearance`` of any active delivery goal.
        Always False when the clearance is disabled (<= 0)."""
        if self.parking_goal_clearance <= 0:
            return False
        p = np.asarray(pt, dtype=float)
        for g in self._active_task_goals():
            if float(np.linalg.norm(p - np.asarray(g, dtype=float))) <= self.parking_goal_clearance:
                return True
        return False

    def get_closest_non_task_endpoint(self, agent_pos):
        occupied = self.token["occupied_non_task_endpoints"].copy()
        for _, path in self.token["agents"].items():
            if path[-1] in occupied:
                occupied.remove(path[-1])
        # Free any endpoints that no agent is currently sitting on.
        for endpoint in occupied:
            self.token["occupied_non_task_endpoints"].discard(endpoint)

        # Prefer endpoints that are (a) clear of active delivery regions, then (b) not on a
        # pending/assigned task waypoint; fall back to any free endpoint if every candidate is
        # blocked (preserve the must-return contract). ``best`` = nearest endpoint clear of both
        # active goals and task waypoints; ``best_clear`` relaxes the task-waypoint rule;
        # ``best_fallback`` = nearest free endpoint regardless.
        best = None
        best_d = float("inf")
        best_clear = None
        best_clear_d = float("inf")
        best_fallback = None
        best_fallback_d = float("inf")
        free = [ep for ep in self.non_task_endpoints if ep not in self.token["occupied_non_task_endpoints"]]
        blocks = dict(zip(free, self._blocks_pending_tasks(free)))
        for endpoint in free:
            d = self.admissible_heuristic(endpoint, agent_pos)
            if d < best_fallback_d:
                best_fallback_d = d
                best_fallback = endpoint
            if self._near_active_goal(endpoint):
                continue
            if d < best_clear_d:
                best_clear_d = d
                best_clear = endpoint
            if blocks[endpoint]:
                continue
            if d < best_d:
                best_d = d
                best = endpoint
        best = best if best is not None else (best_clear if best_clear is not None else best_fallback)
        if best is None:
            raise RuntimeError("No free non-task endpoint available; instance not well-formed.")
        return best

    def update_ends(self, agent_pos, agent_name: Optional[str] = None):
        agent_pos = tuple(agent_pos)
        others = [
            tuple(path[-1])
            for name, path in self.token["agents"].items()
            if name != agent_name
        ]
        if agent_pos not in others:
            self.token["path_ends"].discard(agent_pos)
            self.token["occupied_non_task_endpoints"].discard(agent_pos)

    def get_agents_to_tasks_goals(self):
        return {tuple(el["goal"]) for el in self.token["agents_to_tasks"].values()}

    def get_agents_to_tasks_starts_goals(self):
        out = set()
        for el in self.token["agents_to_tasks"].values():
            for wp in el.get("waypoints", [el["start"], el["goal"]]):
                out.add(tuple(wp))
        return out

    def get_completed_tasks(self):
        return self.token["completed_tasks"]

    def get_completed_tasks_times(self):
        return self.token["completed_tasks_times"]

    def get_n_replans(self):
        return self.token["n_replans"]

    def get_assigned_tasks_times(self):
        """task name -> time first assigned."""
        return self.token["assigned_tasks_times"]

    def get_assigned_tasks_agent(self):
        """task name -> owning agent at assignment."""
        return self.token["assigned_tasks_agent"]

    def get_start_tasks_times(self):
        """task name -> time the task entered the system."""
        return self.token["start_tasks_times"]

    def get_token(self):
        return self.token

    # ------------------------------------------------------------- A* driver

    def plan(self, agent_name, start, goal, all_idle_agents, all_delayed_agents, cost_map, offset_steps: int,
             heading=None):
        """Low-level plan ``start -> goal`` for one agent: ``{agent_name: [_Waypoint, ...]}``, one per step,
        each carrying the heading there (see :func:`_with_headings`), or False.

        ``offset_steps`` is the step at which this leg starts relative to now (0 for a leg starting
        immediately; the running offset for later legs of a multi-waypoint task). ``cost_map``: the
        encoder's guidance for this leg (None: none). ``heading``: the heading the agent faces at ``start``
        (default: the one it faces now)."""
        start = tuple(start)
        goal = tuple(goal)
        if heading is None:
            heading = self._heading(agent_name)
        points = self._plan_grid(agent_name, start, goal, all_idle_agents, all_delayed_agents, cost_map,
                                 offset_steps)
        if not points:
            return False
        return {agent_name: _with_headings(points, heading)}

    def _plan_grid(self, agent_name, start, goal, all_idle_agents, all_delayed_agents, cost_map, offset_steps):
        """The low level (time-stepped A* around the other agents' paths): the path's points, or None."""
        moving = _ShiftedMoving(*self._point_moving_table(), offset_steps)
        idle = self.get_idle_obstacles_agents(all_idle_agents, all_delayed_agents)
        agents = [{"name": agent_name, "start": start, "goal": goal}]
        heur = self.heuristic_type if self.heuristic_type in {"manhattan", "euclidean"} else "euclidean"
        # Scale A* budget with graph size so larger maps still terminate within
        # admissible-heuristic time-expanded search depth.
        budget = max(int(self.a_star_max_iter), 10 * len(self.graph_map.nodes))
        env = Environment(
            self.graph_map,
            agents,
            obstacles=idle,
            moving_obstacles=moving,
            astar_max_iterations=budget,
            heuristic_type=heur,
            cost_map=cost_map,
            alpha=self.alpha,
            static_blocked=self._static_cache(),
        )
        if env.ignore_agent_dict.get(agent_name, False):
            return None
        solution, _ = env.compute_solution()
        return [s.location.point for s in solution[agent_name]] if solution else None

    # ------------------------------------------------------------ the roadmap

    def _node_tree(self):
        """KD-tree over ``graph_map.nodes``, rebuilt when the node count changes (call with nodes present)."""
        nodes = self.graph_map.nodes
        if self._node_kdtree is None or self._node_kdtree_n != len(nodes):
            from scipy.spatial import KDTree

            self._node_kdtree = KDTree([tuple(n.current) for n in nodes])
            self._node_kdtree_n = len(nodes)
        return self._node_kdtree

    # ---------------------------------------------------- safe-idle dispatch

    def go_to_closest_non_task_endpoint(
        self, agent_name, agent_pos, all_idle_agents, all_delayed_agents, _cost_map=None
    ):
        """Route a stuck/idle agent to its nearest free parking endpoint.

        Returns ``True`` when the agent is already parked or a path was committed,
        ``False`` when no endpoint path exists (the agent is stuck) so the caller
        can apply a parking-dispatch back-off.
        """
        cur = tuple(self.token["agents"][agent_name][-1])
        # Already parked counts as done only if the current endpoint is clear of active delivery
        # regions; otherwise relocate it out of the congested corner.
        if cur in self.non_task_endpoints and not self._near_active_goal(cur):
            return True
        target = self.get_closest_non_task_endpoint(agent_pos)
        path = self.plan(agent_name, agent_pos, target, all_idle_agents, all_delayed_agents, None, 0)
        if not path:
            print(f"Solution to non-task endpoint not found for {agent_name}; trying deadlock recovery.")
            self.deadlock_recovery(agent_name, agent_pos, all_idle_agents, all_delayed_agents, self.deadlock_radius)
            return False
        self.update_ends(agent_pos, agent_name)
        self.token["occupied_non_task_endpoints"].add(tuple(target))
        self.token["agents_to_tasks"][agent_name] = {
            "task_name": "safe_idle",
            "start": tuple(agent_pos),
            "goal": tuple(target),
            "predicted_cost": 0,
        }
        self.token["agents"][agent_name] = path[agent_name]
        return True

    # ------------------------------------------------------ deadlock recovery

    def _interference_footprint(self, agent_name) -> set:
        """The cells ``agent_name`` must not rest on: every cell of the other agents' committed paths, all
        path ends, occupied parking cells, every waypoint of pending tasks and of assigned ones. Including
        the task waypoints is what breaks the repeated-deadlock loop: a stuck agent no longer steps aside
        onto a cell some task still needs."""
        footprint: set = set()
        for name, path in self.token["agents"].items():
            if name != agent_name:
                footprint.update(_as_point(p) for p in path)
        footprint |= {tuple(p) for p in self.token["path_ends"]}
        footprint |= {tuple(p) for p in self.token["occupied_non_task_endpoints"]}
        footprint |= {_as_point(wp) for task in self.token["tasks"].values() for wp in task}
        footprint |= {tuple(sg) for sg in self.get_agents_to_tasks_starts_goals()}
        return footprint

    def _close_non_interfering_nodes(self, agent_pos, agent_name, r: float):
        """Free cells within radius ``r`` of ``agent_pos`` that are clear of :meth:`_interference_footprint`,
        nearest first. Local only: an empty list means the agent should stay put."""
        nodes = self.graph_map.nodes
        if not nodes:
            return []
        pt = np.asarray(agent_pos, dtype=float)
        footprint = self._interference_footprint(agent_name)
        candidates = []
        for i in self._node_tree().query_ball_point(pt, r):
            cand = tuple(float(c) for c in nodes[int(i)].current)
            d = float(np.linalg.norm(np.asarray(cand) - pt))
            if d <= 1e-9 or cand in footprint or self.graph_map.in_collision(cand):
                continue
            candidates.append((d, cand))
        candidates.sort(key=lambda x: x[0])
        return [c for _, c in candidates]

    def deadlock_recovery(self, agent_name, agent_pos, all_idle_agents, all_delayed_agents, r: float):
        self.token["deadlock_count_per_agent"][agent_name] += 1
        if self.token["deadlock_count_per_agent"][agent_name] < 2:
            return
        self.token["deadlock_count_per_agent"][agent_name] = 0
        candidates = self._close_non_interfering_nodes(agent_pos, agent_name, r)
        if not candidates:
            print(f"Deadlock recovery: no non-interfering nearby node for {agent_name}; staying put.")
            return
        # Try candidates nearest-first; commit the first that also plans (A* treats the other agents'
        # paths as moving obstacles, so a plan means no interference).
        for target in candidates:
            path = self.plan(agent_name, agent_pos, target, all_idle_agents, all_delayed_agents, None, 0)
            if not path:
                continue
            self.update_ends(agent_pos, agent_name)
            self.token["agents"][agent_name] = path[agent_name]
            return
        print(f"Deadlock recovery: no collision-free escape for {agent_name}.")

    # ----------------------------------------------- neural cost-map (option)

    def _maybe_compute_cost_maps(self, valid_pairs) -> Optional[dict]:
        """Run the U-Net encoder on a 2-channel image (the maze, and one leg's two end cells) per leg of
        every (agent, task) pair: ``agent -> waypoint 0 -> waypoint 1 -> ...``.

        Returns ``{agent: [lookup per leg, in order]}`` (point-callable cost maps), or None when the
        encoder is not configured.
        """
        if self.encoder is None or self.grid_overlay is None or not valid_pairs or torch is None:
            return None

        overlay = self.grid_overlay
        h, w = overlay.shape
        device = self.device
        legs = []                                   # (agent, leg start, leg end)
        for agent_name, _, task, _ in valid_pairs:
            pts = [self.token["agents"][agent_name][0]] + [tuple(p) for p in task]
            legs += [(agent_name, pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        if not legs:
            return None

        # Start from the static obstacle maze; mask out idle-agent occupied cells.
        maze_np = overlay.maze.copy()
        for o in self.get_idle_obstacles_agents(self.token["agents"], self.token["delayed_agents"]):
            ci, cj = overlay.point_to_cell(o)
            maze_np[ci, cj] = 0.0
        maze = torch.tensor(maze_np, device=device).unsqueeze(0).unsqueeze(0).float()

        start_goals = torch.zeros((len(legs), 1, h, w), device=device)
        for k, (_, a, b) in enumerate(legs):
            for p in (a, b):
                ci, cj = overlay.point_to_cell(p)
                start_goals[k, 0, ci, cj] = 1

        batch = torch.cat([maze.expand(len(legs), -1, -1, -1), start_goals], dim=1)
        t0 = time.perf_counter()
        with torch.no_grad():
            cost_maps = self.encoder(batch).squeeze(1).detach().cpu().numpy()
        self.encoder_time += time.perf_counter() - t0
        out = defaultdict(list)
        for k, (agent_name, _, _) in enumerate(legs):
            out[agent_name].append(overlay.make_cost_map_lookup(cost_maps[k]))
        return dict(out)

    # -------------------------------------------------------- main step loop

    @staticmethod
    def _remaining_waypoints(entry: dict) -> list:
        """Waypoints of an in-progress task still to be visited (never empty)."""
        wps = [tuple(p) for p in entry.get("waypoints", [entry["start"], entry["goal"]])]
        rest = wps[int(entry.get("next_wp", 0)):]
        return rest if rest else [tuple(entry["goal"])]

    def _plan_task_route(
        self, agent_name, agent_pos, waypoints, all_idle_agents, all_delayed_agents, cost_maps=None
    ):
        """Plan ``agent_pos -> waypoints[0] -> waypoints[1] -> ...`` as a chain of
        low-level segments and join them into one committed position list.

        ``cum`` is the step each leg starts at (one committed waypoint == one step), so every leg is
        checked against the other agents' paths at the right time; each non-final segment drops its last
        point when joined (it equals the next segment's first point). Returns
        ``(joined_or_None, legs_attempted)``.
        """
        segments = []
        seg_start = agent_pos
        cum = 0
        heading = None   # each leg starts facing the way the previous one ended (the first: as now)
        for i, wp in enumerate(waypoints):
            cost_map = cost_maps[i] if cost_maps is not None and i < len(cost_maps) else None
            seg = self.plan(agent_name, seg_start, wp, all_idle_agents, all_delayed_agents, cost_map, cum,
                            heading=heading)
            if not seg:
                return None, i + 1
            heading = seg[agent_name][-1].yaw
            for _ in range(self.num_goal_wait_steps):
                seg[agent_name].append(_Waypoint(seg[agent_name][-1], yaw=heading))
            segments.append(seg[agent_name])
            cum += len(seg[agent_name]) - 1
            seg_start = wp
        joined = []
        prev_last = None
        for i, seg_pts in enumerate(segments):
            pts = list(seg_pts)
            if prev_last is not None:
                pts[0] = prev_last                  # (the same cell, with the heading it was reached with)
            joined += pts[:-1] if i < len(segments) - 1 else pts
            prev_last = pts[-1]
        return joined, len(waypoints)

    def time_forward(self, t: int, position: dict, delayed_agents: List[str], agents_size=None):
        if agents_size is not None:
            self.token["agents_size"] = agents_size

        # 1) check task completions (and waypoint progress of multi-leg tasks)
        for agent_name in self.token["agents"]:
            pos = _as_point(position[agent_name])
            entry = self.token["agents_to_tasks"].get(agent_name)
            if entry and entry.get("task_name") != "safe_idle" and "waypoints" in entry:
                # Committed paths pass exactly through each leg's waypoint, so "standing on
                # waypoint k" means legs 0..k are done. A later replan (after a delay) then resumes
                # from the remaining legs instead of redoing the whole route.
                wps = entry["waypoints"]
                k = entry.get("next_wp", 0)
                while k < len(wps) and pos == tuple(wps[k]):
                    k += 1
                entry["next_wp"] = k
            if (
                agent_name in self.token["agents_to_tasks"]
                and pos == tuple(self.token["agents_to_tasks"][agent_name]["goal"])
                and len(self.token["agents"][agent_name]) == 1
            ):
                if self.token["agents_to_tasks"][agent_name]["task_name"] != "safe_idle":
                    self.token["completed_tasks"] += 1
                    self.token["completed_tasks_times"][
                        self.token["agents_to_tasks"][agent_name]["task_name"]
                    ] = t
                self.token["agents_to_tasks"].pop(agent_name)

        # 2) replan delayed agents
        self.token["delayed_agents"] = list(delayed_agents)
        for agent_name in self.token["delayed_agents"]:
            path = self.token["agents"][agent_name]
            self.token["n_replans"] += 1
            self.update_ends(path[-1], agent_name)
            if path[0] in self.non_task_endpoints:
                self.token["occupied_non_task_endpoints"].add(tuple(path[0]))
            else:
                self.token["path_ends"].add(tuple(path[0]))
            if agent_name in self.token["agents_to_tasks"]:
                if tuple(self.token["agents_to_tasks"][agent_name]["start"]) not in path:
                    self.token["delayed_agents_to_reach_task_start"].append(agent_name)
            self.token["agents"][agent_name] = [path[0]]

        # 3) assign idle agents -> tasks
        idle_agents = self.get_idle_agents()
        available_tasks = {
            name: task for name, task in self.token["tasks"].items() if name not in self.assigned_tasks
        }
        assigned_pairs, valid_pairs = self.find_closest_agent(available_tasks, idle_agents, self.token)
        cost_lookups = self._maybe_compute_cost_maps(valid_pairs)

        # 4) plan each assigned pair
        while len(idle_agents) > 0:
            agent_name, closest_task_name, closest_task, _ = assigned_pairs.popleft()

            all_idle_agents = {k: v for k, v in self.token["agents"].items() if k != agent_name}
            all_delayed_agents = [a for a in self.token["delayed_agents"] if a != agent_name]
            agent_pos = idle_agents.pop(agent_name)[0]

            if closest_task:
                # Plan the multi-leg route agent_pos -> wp0 -> wp1 -> ... (see
                # _plan_task_route). Cost maps are consumed per segment when an
                # encoder is configured (None otherwise).
                waypoints = [tuple(p) for p in closest_task]
                cost_maps = cost_lookups.get(agent_name) if cost_lookups is not None else None
                joined, _ = self._plan_task_route(
                    agent_name, agent_pos, waypoints, all_idle_agents, all_delayed_agents, cost_maps
                )
                if joined is None:
                    if len(self.token["delayed_agents"]) == 0:
                        self.deadlock_recovery(
                            agent_name, agent_pos, all_idle_agents, all_delayed_agents, self.deadlock_radius
                        )
                    continue
                last_pos = joined[-1]
                self.assigned_tasks.add(closest_task_name)
                # Assignment-time bookkeeping (first-assignment time is sticky; the
                # owning agent reflects the latest assignment).
                if closest_task_name not in self.token["assigned_tasks_times"]:
                    self.token["assigned_tasks_times"][closest_task_name] = t
                self.token["assigned_tasks_agent"][closest_task_name] = agent_name
                if agent_name not in self.token["agents_to_tasks"]:
                    self.token["tasks"].pop(closest_task_name, None)
                    task = available_tasks.pop(closest_task_name, closest_task)
                else:
                    task = closest_task
                if agent_name in self.token["delayed_agents_to_reach_task_start"]:
                    self.token["delayed_agents_to_reach_task_start"].remove(agent_name)
                self.update_ends(agent_pos, agent_name)
                if last_pos in self.non_task_endpoints:
                    self.token["occupied_non_task_endpoints"].add(last_pos)
                if len(self.token["agents"][agent_name]) > 1:
                    self.update_ends(self.token["agents"][agent_name][-1], agent_name)
                self.token["path_ends"].add(last_pos)
                wpts = [tuple(p) for p in task]
                self.token["agents_to_tasks"][agent_name] = {
                    "task_name": closest_task_name,
                    "start": wpts[0],
                    "goal": wpts[-1],
                    "waypoints": wpts,
                    "next_wp": 0,
                    "predicted_cost": len(joined),
                }
                self.token["agents"][agent_name] = joined

            elif self.check_safe_idle(agent_pos, agent_name):
                if agent_name in self.token["delayed_agents"]:
                    if (
                        agent_name in self.token["agents_to_tasks"]
                        and self.token["agents_to_tasks"][agent_name]["task_name"] == "safe_idle"
                    ):
                        goal = tuple(self.token["agents_to_tasks"][agent_name]["goal"])
                        self.token["occupied_non_task_endpoints"].discard(goal)
            else:
                # Parking back-off: a stuck agent's parking dispatch is skipped for
                # ``park_retry_cooldown`` steps after a failure, instead of searching
                # toward an unreachable endpoint every step. A new task
                # assignment still routes through the task branch above, so the agent
                # is never starved.
                if t < self.token["park_retry_after"].get(agent_name, 0):
                    continue
                parked = self.go_to_closest_non_task_endpoint(
                    agent_name, agent_pos, all_idle_agents, all_delayed_agents
                )
                if not parked:
                    self.token["park_retry_after"][agent_name] = t + self.park_retry_cooldown

        # 5) re-route idle / just-finished agents that are blocking a mover: an agent may come to
        #    rest on a cell that another agent's committed path needs; nudge such blockers aside.
        self._reroute_interfering_idle_agents(t)

    def _free_parking_endpoints_sorted(self, agent_pos, exclude):
        """Free (unoccupied), non-task-blocking parking endpoints, nearest-first, excluding
        ``exclude``. Refreshes occupancy first (an endpoint nobody currently rests on is free)."""
        occupied = self.token["occupied_non_task_endpoints"].copy()
        for _, path in self.token["agents"].items():
            occupied.discard(tuple(path[-1]))
        for endpoint in occupied:
            self.token["occupied_non_task_endpoints"].discard(endpoint)
        free = [tuple(ep) for ep in self.non_task_endpoints]
        free = [ep for ep in free if ep not in self.token["occupied_non_task_endpoints"] and ep != tuple(exclude)]
        cands = [(self.admissible_heuristic(ep, agent_pos), ep)
                 for ep, blocked in zip(free, self._blocks_pending_tasks(free)) if not blocked]
        cands.sort(key=lambda x: x[0])
        return [c for _, c in cands]

    def _reroute_interfering_idle_agents(self, t: int) -> None:
        """Move any idle / just-finished agent (committed path of length 1) that is sitting on a cell of
        another agent's *moving* committed path to its nearest free parking endpoint.

        A just-finished agent becomes idle the same step (its task is popped in phase 1, leaving a length-1
        path), so this covers both. Runs after the assignment / parking phase, so every mover's path for
        this step is committed before blockers are looked for. Sending blockers to a free parking endpoint
        (not the nearest open cell) clears them out of the aisles entirely, which avoids oscillating
        mid-aisle. Falls back to the nearest non-interfering cell when no parking endpoint is reachable."""
        # Every cell of a moving path (len > 1). Taken now: the plans made below do not change what
        # counts as interfering.
        on_a_path = {_as_point(p) for path in self.token["agents"].values() if len(path) > 1 for p in path}
        idle = [(name, path) for name, path in self.token["agents"].items() if len(path) == 1]
        if not on_a_path or not idle:
            return
        for name, path in idle:
            pos = tuple(path[0])
            if pos not in on_a_path:
                continue
            all_idle_agents = {k: v for k, v in self.token["agents"].items() if k != name}
            all_delayed_agents = [a for a in self.token["delayed_agents"] if a != name]
            # An idle agent that still owns a task (its route could not be planned this step) keeps that
            # assignment while it is nudged aside; it is re-planned from its remaining legs once it is
            # idle again. Only a parking assignment is replaced by the new parking target.
            entry = self.token["agents_to_tasks"].get(name)
            has_task = bool(entry) and entry.get("task_name") != "safe_idle"

            def targets():
                # Free parking endpoints that are not themselves on a moving path (else the blocker is
                # just nudged again next step), then the nearest non-interfering cells (worked out only
                # if no parking spot works).
                for ep in self._free_parking_endpoints_sorted(pos, exclude=pos):
                    if ep not in on_a_path:
                        yield ep, True
                for node in self._close_non_interfering_nodes(pos, name, self.deadlock_radius):
                    yield node, False

            for target, parking in targets():
                new_path = self.plan(name, pos, target, all_idle_agents, all_delayed_agents, None, 0)
                if not new_path:
                    continue
                self.update_ends(pos, name)
                self.token["occupied_non_task_endpoints"].discard(pos)
                if parking:
                    self.token["occupied_non_task_endpoints"].add(tuple(target))
                if not has_task:
                    if parking:
                        self.token["agents_to_tasks"][name] = {
                            "task_name": "safe_idle", "start": tuple(pos), "goal": tuple(target), "predicted_cost": 0,
                        }
                    else:
                        self.token["agents_to_tasks"].pop(name, None)
                self.token["agents"][name] = new_path[name]
                self.token["n_replans"] += 1
                break
