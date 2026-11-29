"""``MAPDParallelEnv``: lifelong multi-agent pickup and delivery as a PettingZoo ``ParallelEnv``.

The environment owns the world: the agents' poses (through a ``Backend``), the task stream (a
``TaskGenerator``), the task book (claims, progress, completion), collisions, rewards and the executed
schedule. It knows nothing about the planner: Neural-ATTF, a baseline or a learned policy all act through
the same actions (see ``actions``) and read the same observations (``observations``), infos and
``world()``.

::

    env = MAPDParallelEnv(graph_map, TaskGenerator.from_yaml("config/tasks.yaml", "config/agents.yaml"))
    obs, infos = env.reset(seed=0)
    while env.agents:
        actions = policy.act(obs, infos, env.world())
        obs, rewards, terminations, truncations, infos = env.step(actions)
    summary = env.summary()                      # the keys of solve_mapd's summary

Time is counted in ticks (the schedule's ``t``); each tick lasts ``dt`` time units, so an agent covers at
most ``max_speed x dt`` per tick. An episode terminates when the generator's run is finished (its
``mode``), or at the first collision with ``collision_mode="terminate"``; it is truncated at ``horizon``.

Config (``config`` dict; defaults in ``DEFAULTS``): ``dt``, ``horizon``, ``collision_mode`` (hold | report |
terminate), ``delay_probability``, ``seed``, ``goal_tolerance`` (how close counts as on a waypoint),
``static_check`` (check commanded moves against the map's obstacles: "commands" pose / velocity only,
"all" paths too, "off"), ``k_tasks`` / ``m_agents`` (observation sizes) and the reward weights
``task_reward``, ``collision_penalty``, ``hold_penalty``, ``step_penalty``.
"""
from __future__ import annotations

import copy
import math
import random

import numpy as np

try:
    from pettingzoo import ParallelEnv
except ImportError as e:                                   # pragma: no cover
    raise ImportError("the MAPD environment needs pettingzoo and gymnasium: "
                      "pip install 'path-planning[marl]' (or pettingzoo gymnasium)") from e

from path_planning.envs.mapd import observations
from path_planning.envs.mapd.actions import PathFollower, Segment, parse_action, straight_move
from path_planning.envs.mapd.backends.kinematic import KinematicBackend
from path_planning.envs.mapd.tasks import TaskBook
from path_planning.tasks.task_generator import TaskGenerator

DEFAULTS = {
    "dt": 1.0, "horizon": 2000, "collision_mode": "hold", "delay_probability": 0.0, "seed": 0,
    "goal_tolerance": 1e-6, "static_check": "commands", "k_tasks": 8, "m_agents": 8,
    "task_reward": 1.0, "collision_penalty": 1.0, "hold_penalty": 0.0, "step_penalty": 0.0,
}
STATIC_CHECKS = ("commands", "all", "off")


class MAPDParallelEnv(ParallelEnv):
    """See the module docstring.

    - ``graph_map``: the ``GraphSampler`` (its roadmap frame is the environment's frame).
    - ``tasks``: a ``TaskGenerator`` (fleet + task stream) or a list of tasks (``task_name``, ``start_time``,
      ``waypoints``), which then needs ``agents``.
    - ``agents``: agent dicts (``name``, ``start``, optional ``agent`` body, ``type``, ``yaw``); default the
      generator's fleet placed on ``graph_map``.
    - ``parking``: parking spots, passed through to policies in ``world()``.
    - ``backend``: a ``Backend``; default ``KinematicBackend`` with the config's collision mode and delays.
    """

    metadata = {"name": "mapd_v0", "render_modes": ["rgb_array"], "is_parallelizable": True}

    def __init__(self, graph_map, tasks, agents=None, parking=None, config=None, backend=None, render_mode=None):
        cfg = dict(config or {})
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"MAPD env: unknown config keys {sorted(unknown)} (known: {sorted(DEFAULTS)})")
        self.config = {**DEFAULTS, **cfg}
        if self.config["static_check"] not in STATIC_CHECKS:
            raise ValueError(f"static_check must be one of {STATIC_CHECKS}, got {self.config['static_check']!r}")
        self.graph_map = graph_map
        generator = tasks if isinstance(tasks, TaskGenerator) else TaskGenerator.from_list(tasks)
        if agents is None and not generator.fleet:
            raise ValueError("MAPD env: a list of tasks needs the agents")
        self._template = copy.deepcopy(generator)
        self._given_agents = None if agents is None else [dict(a) for a in agents]
        self.parking = [tuple(p) for p in (parking or [])]
        self.render_mode = render_mode
        self.backend = backend or KinematicBackend(graph_map, self.config["collision_mode"],
                                                   self.config["delay_probability"])
        if self.config["collision_mode"] not in self.backend.collision_modes:
            raise ValueError(f"this backend supports collision modes {self.backend.collision_modes}")
        self.dt = float(self.config["dt"])
        self.horizon = int(self.config["horizon"])
        self.k_tasks, self.m_agents = int(self.config["k_tasks"]), int(self.config["m_agents"])

        fleet = self._fleet(copy.deepcopy(self._template))
        self.possible_agents = [a["name"] for a in fleet]
        self.bodies = {a["name"]: a.get("agent") for a in fleet}
        self.types = {a["name"]: a.get("type") or (a["agent"].type if a.get("agent") is not None else None)
                      for a in fleet}
        self.dim = len(fleet[0]["start"])
        self._obs_space = observations.observation_space(self.dim, self.k_tasks, self.m_agents)
        bounds = [tuple(b) for b in graph_map.bounds]
        self._act_space = {name: observations.action_space(self.dim, self.k_tasks,
                                                           body.max_speed if body else None, bounds)
                           for name, body in self.bodies.items()}
        self.agents = []
        self._next_seed = self.config["seed"]

    # ------------------------------------------------------------------ spaces
    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space[agent]

    # ------------------------------------------------------------------ episode
    def _fleet(self, generator):
        if self._given_agents is not None:
            return [dict(a) for a in self._given_agents]
        return generator.agents(self.graph_map)

    def reset(self, seed=None, options=None):
        """``seed``: the backend's random delays (default: the config's seed, then a new one per episode).
        ``options``: ``{"task_seed": n}`` re-seeds the generator (random starts and ``order: random``);
        without it every episode has the generator's own fleet and task order."""
        options = options or {}
        if seed is None:
            seed, self._next_seed = self._next_seed, self._next_seed + 1
        self.generator = copy.deepcopy(self._template)
        if options.get("task_seed") is not None:
            self.generator.rng = random.Random(options["task_seed"])
        self.fleet = self._fleet(self.generator)
        self.book = TaskBook(self.config["goal_tolerance"])
        self.follower = PathFollower()
        self.t = 0
        first = self.backend.reset(self.fleet, random.Random(seed))
        self._schedule = {name: [entry] for name, entry in first.items()}
        self.poses, self.headings = self.backend.poses(), self.backend.headings()
        for name in self.possible_agents:
            self.follower.clear(name, self.poses[name])
        self.agents = list(self.possible_agents)
        self.last_held, self.last_delayed, self.delayed_order = set(), set(), []
        self.n_collisions, self.collisions = 0, []
        self.times_delayed = {name: 0 for name in self.possible_agents}
        self.new_tasks = self.book.add(self.generator.release(0), 0)
        self.done_tasks = []
        obs = self._observe()
        infos = {name: {"consumed": 0, "held": False, "delayed": False, "blocked": False,
                        "claim": None, "claim_error": None, "completed": None, "collided_with": []}
                 for name in self.agents}
        return obs, infos

    def _observe(self):
        out, self.visible = {}, {}
        for name in self.agents:
            out[name], self.visible[name] = observations.build(self, name)
        return out

    def _budget(self, name) -> float:
        body = self.bodies[name]
        return (body.max_speed or 0.0) * self.dt if body is not None else 0.0

    def _blocked(self, legs) -> bool:
        return any(self.graph_map.in_collision(a, b) for a, b in zip(legs, legs[1:]) if a != b)

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("step() after the episode ended: call reset()")
        actions = actions or {}
        claim_error, consumed_n, segments, blocked = {}, {}, {}, set()
        check = self.config["static_check"]
        for name in self.agents:
            here = self.poses[name]
            cmd = parse_action(actions.get(name), self.visible.get(name, []))
            if cmd.release:
                self.book.release(name)
            if cmd.claim is not None:
                claim_error[name] = self.book.claim(name, self.types[name], cmd.claim, self.t)
            elif cmd.error:
                claim_error[name] = cmd.error
            end = None
            if cmd.path is not None:
                self.follower.set(name, cmd.path, here)
            elif cmd.pose is not None:
                self.follower.clear(name, here)
                end = straight_move(here, cmd.pose, self._budget(name))
            elif cmd.velocity is not None:
                self.follower.clear(name, here)
                v = np.asarray(cmd.velocity, dtype=float)
                cap = self.bodies[name].max_speed if self.bodies[name] is not None else None
                if cap and np.linalg.norm(v) > cap:
                    v = v * (cap / np.linalg.norm(v))
                end = tuple(float(h + c * self.dt) for h, c in zip(here, v))
            elif cmd.stop:
                self.follower.clear(name, here)
            if end is not None:
                if check != "off" and self._blocked([here, end]):
                    blocked.add(name)
                    segments[name] = Segment()
                else:
                    segments[name] = Segment([end] if end != here else [here], None, True)
                consumed_n[name] = 0
                continue
            n, pts, fracs = self.follower.peek(name, self._budget(name))
            if n and check == "all" and self._blocked([here] + pts):
                blocked.add(name)
                n, pts, fracs = 0, [], None
            consumed_n[name] = n
            segments[name] = Segment(pts, fracs, active=len(self.follower.paths[name]) > 1 and name not in blocked)

        start = dict(self.poses)
        self.t += 1
        result = self.backend.step(segments, self.t, self.dt)
        self.poses, self.headings = self.backend.poses(), self.backend.headings()
        consumed = {name: self.follower.commit(name, consumed_n.get(name, 0)) if name in result.moved else 0
                    for name in self.agents}
        for name, entries in result.entries.items():
            self._schedule[name].extend(entries)
        self.last_held, self.last_delayed = set(result.held), set(result.delayed)
        self.delayed_order = [name for name in (result.order or self.possible_agents) if name in result.delayed]
        for name in result.delayed:
            self.times_delayed[name] += 1

        completed = {}
        for name in self.agents:
            passed = [start[name]] + [_pos(e) for e in result.entries.get(name, [])]
            done = self.book.advance(name, passed, self.t)
            if done is not None:
                completed[name] = done
                self.done_tasks.append(done)
        self.new_tasks = self.book.add(self.generator.release(self.t), self.t)

        partners = {name: [] for name in self.agents}
        for (a, b), when in result.collisions.items():
            partners[a].append(b)
            partners[b].append(a)
            self.collisions.append({"agents": (a, b), "t": float(when)})
        self.n_collisions += len(result.collisions)

        cfg = self.config
        rewards = {name: cfg["task_reward"] * (name in completed) - cfg["collision_penalty"] * len(partners[name])
                   - cfg["hold_penalty"] * (name in result.held) - cfg["step_penalty"] for name in self.agents}
        finished = self.generator.finished(self.book.completed)
        crashed = cfg["collision_mode"] == "terminate" and bool(result.collisions)
        terminations = {name: finished or crashed for name in self.agents}
        truncations = {name: self.t >= self.horizon and not (finished or crashed) for name in self.agents}
        infos = {name: {"consumed": consumed[name], "held": name in result.held, "delayed": name in result.delayed,
                        "blocked": name in blocked, "claim": self.book.claim_of.get(name),
                        "claim_error": claim_error.get(name), "completed": completed.get(name),
                        "collided_with": partners[name]} for name in self.agents}
        obs = self._observe()
        if finished or crashed or self.t >= self.horizon:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------ for planners
    def world(self) -> dict:
        """The full state, for planners: time, every agent (pose, heading, body, type, claim, delayed /
        held last tick, the rest of its kept path) and every open task (waypoints, next waypoint, who may
        take it, who holds it, release time), the tasks released at this tick (``new_tasks``, as the
        generator made them), the agents delayed last tick (``delayed``, in the order the backend handled
        them), the parking spots and the map."""
        book = self.book
        return {
            "t": self.t, "dt": self.dt, "graph_map": self.graph_map, "parking": list(self.parking),
            "agents": {name: {"pose": self.poses[name], "heading": self.headings.get(name),
                              "body": self.bodies[name], "type": self.types[name],
                              "claim": book.claim_of.get(name), "delayed": name in self.last_delayed,
                              "held": name in self.last_held, "path": self.follower.remaining(name)}
                       for name in self.possible_agents},
            "tasks": {name: {"waypoints": list(book.tasks[name]["waypoints"]), "next_wp": book.next_wp[name],
                             "types": book.tasks[name].get("types"), "agent": book.tasks[name].get("agent"),
                             "claimed_by": book.claimed_by.get(name), "released": book.released_at[name]}
                      for name in book.open_tasks()},
            "new_tasks": [dict(task) for task in self.new_tasks],
            "delayed": list(self.delayed_order),
            "completed": book.completed, "target": self.generator.target,
        }

    def state(self) -> np.ndarray:
        """Global state: every agent's position and yaw (radians), in ``possible_agents`` order."""
        rows = [list(self.poses[n]) + [observations._yaw(self.headings.get(n))] for n in self.possible_agents]
        return np.asarray(rows, dtype=np.float32).ravel()

    def schedule(self) -> dict:
        """The executed paths: agent -> ``[{t, x, y[, z][, yaw[, pitch]]}, ...]`` (``solve_mapd``'s format)."""
        return copy.deepcopy(self._schedule)

    def summary(self, extra: dict | None = None) -> dict:
        """A solution summary with the keys of ``solve_mapd``'s (costs, completed tasks, exact collision
        check of the whole schedule, ...), plus ``task_stats`` and ``collisions_during_run``."""
        from path_planning.multi_agent_planner.mapf_solver import (_bodies_of, check_solution_collision,
                                                                   summarize_solution)
        bodies = _bodies_of(self.fleet)
        info = {
            "success": self.generator.target is None or self.generator.finished(self.book.completed),
            "steps": self.t, "horizon": self.horizon, "completed_tasks": self.book.completed,
            "n_tasks": self.generator.released, "target_tasks": self.generator.target,
            "completed_tasks_times": dict(self.book.done_at), "times_agent_delayed": dict(self.times_delayed),
            "collisions_during_run": self.n_collisions, "task_stats": self.book.stats(),
            "collision_mode": self.config["collision_mode"], **(extra or {}),
        }
        schedule = self.schedule()
        info = check_solution_collision(schedule, 0.0, info, bodies, self.graph_map, require_success=False)
        if info["collision"]:
            info["success"] = False
        config = {"mapf_solver_name": (extra or {}).get("policy", "mapd_env"), "agent_radius": 0.0,
                  "agent_velocity": 0.0, "time_limit": None, "max_iterations": None, "heuristic_type": None}
        return summarize_solution(schedule, info, config, self.graph_map, bodies)

    # ------------------------------------------------------------------ rendering
    def render(self):
        """``render_mode="rgb_array"``: the map, the open tasks' waypoints and the agents (bounding discs)."""
        if self.render_mode != "rgb_array":
            return None
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.patches import Circle

        from path_planning.common.visualizer.visualizer_2d import Visualizer2D
        vis = Visualizer2D()
        vis.plot_grid_map(self.graph_map)
        top = max(vis.zorder.values()) + 1                       # above the map layers
        for name in self.book.open_tasks():
            wps = np.asarray(self.book.tasks[name]["waypoints"])
            vis.ax.plot(wps[:, 0], wps[:, 1], "x--", lw=0.8, ms=5, zorder=top)
        for k, name in enumerate(self.possible_agents):
            p, body = self.poses[name], self.bodies[name]
            color = f"C{k % 10}"
            vis.ax.add_patch(Circle(p[:2], max(body.reach if body else 0.0, 0.2), alpha=0.8, color=color,
                                    zorder=top + 1))
            yaw = observations._yaw(self.headings.get(name))
            vis.ax.arrow(p[0], p[1], 0.4 * math.cos(yaw), 0.4 * math.sin(yaw), width=0.05, color="k",
                         zorder=top + 2)
        vis.ax.set_title(f"t = {self.t}  done {self.book.completed}")
        vis.fig.canvas.draw()
        img = np.asarray(vis.fig.canvas.buffer_rgba())[..., :3].copy()
        vis.close()
        return img

    def save_animation(self, path: str, **kwargs) -> None:
        """The executed schedule as an animation (``Visualizer2D.animate``)."""
        from path_planning.common.visualizer.visualizer_2d import Visualizer2D
        reach = max((b.reach for b in self.bodies.values() if b is not None), default=0.0)
        vis = Visualizer2D()
        vis.animate(path, self.graph_map, {"schedule": self.schedule()}, road_map=kwargs.pop("road_map", None),
                    radius=kwargs.pop("radius", reach), map_frame=False, **kwargs)
        vis.close()

    def close(self):
        self.backend.close()


def _pos(entry) -> tuple:
    return (entry["x"], entry["y"], entry["z"]) if "z" in entry else (entry["x"], entry["y"])


def make_env(graph_map, tasks, **kwargs) -> MAPDParallelEnv:
    """``MAPDParallelEnv(graph_map, tasks, **kwargs)``."""
    return MAPDParallelEnv(graph_map, tasks, **kwargs)
