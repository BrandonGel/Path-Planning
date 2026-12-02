"""``MAPDParallelEnv``: lifelong multi-agent pickup and delivery as a PettingZoo ``ParallelEnv``.

It runs without PettingZoo / Gymnasium too (``solve_mapd`` executes Neural-ATTF through it); only the
Gymnasium spaces need the ``marl`` extra.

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
terminate), ``delay_probability``, scheduled delays (``delay_times``: ``{agent: [ticks]}``, or
``n_delays_per_agent`` ticks drawn per agent at each reset from ``1 .. delay_interval - 1``, default the
horizon, as Lodz97's MAPD code does; a moving agent is held at those ticks), ``seed``, ``goal_tolerance`` (how close counts as on a waypoint),
``static_check`` (check commanded moves against the map's obstacles: "commands" pose / velocity only,
"all" paths too, "off"), ``k_tasks`` / ``m_agents`` (observation sizes), ``observations`` ("full", or "none"
for planners that only read ``world()``: every observation is then None and a numeric ``claim`` names no
task; saves most of a step's time with large fleets) and the reward weights
``task_reward``, ``collision_penalty``, ``hold_penalty``, ``step_penalty``. With a ``backend`` given, the
collision mode and the delays are the backend's (``config["collision_mode"]`` then reports it).
"""
from __future__ import annotations

import copy
import random

import numpy as np

try:
    from pettingzoo import ParallelEnv
except ImportError:                                        # pragma: no cover
    class ParallelEnv:
        """Stand-in for PettingZoo's base class: without the ``marl`` extra the environment still runs
        (``reset`` / ``step`` / ``world`` / ``summary``, as ``solve_mapd`` uses it); only the Gymnasium
        spaces (``observation_space`` / ``action_space``) need ``gymnasium``."""

        @property
        def num_agents(self) -> int:
            return len(self.agents)

        @property
        def max_num_agents(self) -> int:
            return len(self.possible_agents)

        @property
        def unwrapped(self):
            return self

from path_planning.envs.mapd import observations
from path_planning.envs.mapd.actions import PathFollower, Segment, entry_pos, parse_action, straight_move
from path_planning.envs.mapd.backends.kinematic import KinematicBackend
from path_planning.envs.mapd.render import RENDER_MODES
from path_planning.envs.mapd.tasks import TaskBook
from path_planning.tasks.task_generator import TaskGenerator

DEFAULTS = {
    "dt": 1.0, "horizon": 2000, "collision_mode": "hold", "delay_probability": 0.0, "seed": 0,
    "delay_times": None, "n_delays_per_agent": 0, "delay_interval": None,
    "goal_tolerance": 1e-6, "static_check": "commands", "k_tasks": 8, "m_agents": 8, "observations": "full",
    "task_reward": 1.0, "collision_penalty": 1.0, "hold_penalty": 0.0, "step_penalty": 0.0,
}
STATIC_CHECKS = ("commands", "all", "off")
OBSERVATIONS = ("full", "none")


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

    metadata = {"name": "mapd_v0", "render_modes": list(RENDER_MODES), "render_fps": 10,
                "is_parallelizable": True}

    def __init__(self, graph_map, tasks, agents=None, parking=None, config=None, backend=None, render_mode=None,
                 render_kwargs=None):
        cfg = dict(config or {})
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"MAPD env: unknown config keys {sorted(unknown)} (known: {sorted(DEFAULTS)})")
        self.config = {**DEFAULTS, **cfg}
        if self.config["static_check"] not in STATIC_CHECKS:
            raise ValueError(f"static_check must be one of {STATIC_CHECKS}, got {self.config['static_check']!r}")
        if self.config["observations"] not in OBSERVATIONS:
            raise ValueError(f"observations must be one of {OBSERVATIONS}, got {self.config['observations']!r}")
        self.graph_map = graph_map
        generator = tasks if isinstance(tasks, TaskGenerator) else TaskGenerator.from_list(tasks)
        if agents is None and not generator.fleet:
            raise ValueError("MAPD env: a list of tasks needs the agents")
        self._template = copy.deepcopy(generator)       # (the caller's generator is left as it was)
        if graph_map is not None:
            self._template.set_map(graph_map)           # release the tasks in this map's frame
        self._given_agents = None if agents is None else [dict(a) for a in agents]
        self.parking = [tuple(p) for p in (parking or [])]
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}, got {render_mode!r}")
        self.render_mode = render_mode
        self.render_kwargs = dict(render_kwargs or {})
        self._renderer = None
        if backend is None:
            backend = KinematicBackend(graph_map, self.config["collision_mode"], self.config["delay_probability"])
        elif "collision_mode" in cfg and cfg["collision_mode"] != backend.collision_mode:
            raise ValueError(f"config collision_mode {cfg['collision_mode']!r} differs from the backend's "
                             f"{backend.collision_mode!r} (the backend decides it)")
        self.backend = backend
        self.config["collision_mode"] = backend.collision_mode
        self.dt = float(self.config["dt"])
        self.horizon = int(self.config["horizon"])
        self.k_tasks, self.m_agents = int(self.config["k_tasks"]), int(self.config["m_agents"])

        fleet = self._fleet(copy.deepcopy(self._template))
        self.possible_agents = [a["name"] for a in fleet]
        self.bodies = {a["name"]: a.get("agent") for a in fleet}
        self.types = {a["name"]: a.get("type") or (a["agent"].type if a.get("agent") is not None else None)
                      for a in fleet}
        self.dim = len(fleet[0]["start"])
        self._obs_space, self._act_space = None, {}         # built on first use (they need gymnasium)
        self.agents = []
        self._next_seed = self.config["seed"]

    # ------------------------------------------------------------------ spaces
    def observation_space(self, agent):
        if self._obs_space is None:
            self._obs_space = observations.observation_space(self.dim, self.k_tasks, self.m_agents)
        return self._obs_space

    def action_space(self, agent):
        if agent not in self._act_space:
            agent_body = self.bodies[agent]
            self._act_space[agent] = observations.action_space(
                self.dim, self.k_tasks, agent_body.max_speed if agent_body else None,
                [tuple(b) for b in self.graph_map.bounds])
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
        self.task_book = TaskBook(self.config["goal_tolerance"])
        self._observer = observations.ObservationBuilder(self)      # (its task cache is per episode)
        self.follower = PathFollower()
        self.t = 0
        first = self.backend.reset(self.fleet, random.Random(seed))
        self.delay_times = self._delay_times(seed)
        if hasattr(self.backend, "set_delay_times"):
            self.backend.set_delay_times(self.delay_times)
        elif self.delay_times:
            raise ValueError("MAPD env: scheduled delays need a backend with set_delay_times")
        self._schedule = {name: [entry] for name, entry in first.items()}
        self.poses, self.headings = self.backend.poses(), self.backend.headings()
        for name in self.possible_agents:
            self.follower.clear(name, self.poses[name])
        self.agents = list(self.possible_agents)
        self.last_held, self.last_delayed, self.delayed_order = set(), set(), []
        self.n_collisions = 0
        self.last_collided = set()
        self.times_delayed = {name: 0 for name in self.possible_agents}
        self.new_tasks = self.task_book.add(self.generator.release(0), 0)
        obs = self._observe()
        infos = {name: _info() for name in self.agents}
        if self.render_mode == "human":
            self.render()
        return obs, infos

    def _delay_times(self, seed) -> dict:
        """``{agent: sorted ticks}`` of scheduled delays for this episode (empty: none)."""
        cfg = self.config
        if cfg["delay_times"]:
            return {name: sorted(int(t) for t in ticks) for name, ticks in cfg["delay_times"].items()}
        n = int(cfg["n_delays_per_agent"] or 0)
        if n <= 0:
            return {}
        interval = int(cfg["delay_interval"] or self.horizon)
        if n > interval - 1:
            raise ValueError(f"MAPD env: n_delays_per_agent {n} > the {interval - 1} ticks of delay_interval")
        rng = random.Random(f"delays/{seed}")
        return {name: sorted(rng.sample(range(1, interval), n)) for name in self.possible_agents}

    def _observe(self):
        """Every agent's observation (``observations.ObservationBuilder``; ``observations.build`` is the
        per-agent definition) and the task names each one sees, which a numeric claim indexes next step."""
        if self.config["observations"] == "none":
            self.visible = {}
            return {name: None for name in self.agents}
        out, self.visible = self._observer.build_all(self, self.task_book.unclaimed())
        return out

    def _budget(self, name) -> float:
        agent_body = self.bodies[name]
        return (agent_body.max_speed or 0.0) * self.dt if agent_body is not None else 0.0

    def _blocked(self, legs) -> bool:
        return any(self.graph_map.in_collision(a, b) for a, b in zip(legs, legs[1:]) if a != b)

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("step() after the episode ended: call reset()")
        actions = actions or {}
        claim_error, consumed_n, segments, blocked = {}, {}, {}, set()
        check = self.config["static_check"]

        # Phase A: actions -> segments. Every release goes before any claim, so a task handed from one
        # agent to another (one releases, the other claims) changes hands whatever the agents' order.
        cmds = {name: parse_action(actions.get(name), self.visible.get(name, [])) for name in self.agents}
        for name in self.agents:
            if cmds[name].release:
                self.task_book.release(name)
        for name in self.agents:
            agent_pos = self.poses[name]

            # Per agent: apply the claim (a refused claim is reported in infos, not raised)
            cmd = cmds[name]
            if cmd.claim is not None:
                claim_error[name] = self.task_book.claim(name, self.types[name], cmd.claim, self.t)
            elif cmd.error:
                claim_error[name] = cmd.error

            # Turn the motion command into this tick's Segment: a path
            # is kept by the follower and peeked (not consumed yet), pose / velocity become one straight move
            # capped at max_speed x dt, stop clears the kept path, no action keeps following it
            end = None
            if cmd.path is not None:
                self.follower.set(name, cmd.path, agent_pos)
            elif cmd.pose is not None:
                self.follower.clear(name, agent_pos)
                end = straight_move(agent_pos, cmd.pose, self._budget(name))
            elif cmd.velocity is not None:
                self.follower.clear(name, agent_pos)
                v = np.asarray(cmd.velocity, dtype=float)
                cap = self.bodies[name].max_speed if self.bodies[name] is not None else None
                if cap and np.linalg.norm(v) > cap:
                    v = v * (cap / np.linalg.norm(v))
                end = tuple(float(h + c * self.dt) for h, c in zip(agent_pos, v))
            elif cmd.stop:
                self.follower.clear(name, agent_pos)

            # A move into an obstacle (static_check) becomes an empty segment and the agent is flagged blocked 
            if end is not None:
                if check != "off" and self._blocked([agent_pos, end]):
                    blocked.add(name)
                    segments[name] = Segment()
                else:
                    segments[name] = Segment([end], None, True)
                consumed_n[name] = 0
                continue
            n, pts, fracs = self.follower.peek(name, self._budget(name))
            if n and check == "all" and self._blocked([agent_pos] + pts):
                blocked.add(name)
                n, pts, fracs = 0, [], None
            consumed_n[name] = n
            segments[name] = Segment(pts, fracs, active=len(self.follower.paths[name]) > 1 and name not in blocked)

        # Phase B: move. The backend executes the segments (in "hold" mode it may hold agents to avoid
        # collisions; with delay_probability it may delay some), and gives the new poses / headings. Only
        # agents that actually moved use up their peeked path entries; a held agent retries them next tick.
        start = dict(self.poses)
        self.t += 1
        result = self.backend.step(segments, self.t, self.dt)
        self.poses, self.headings = self.backend.poses(), self.backend.headings()
        consumed = {name: self.follower.commit(name, consumed_n[name]) if name in result.moved else 0
                    for name in self.agents}
        for name, entries in result.entries.items():
            self._schedule[name].extend(entries)
        self.last_held, self.last_delayed = set(result.held), set(result.delayed)
        self.delayed_order = [name for name in (result.order or self.possible_agents) if name in result.delayed]
        for name in result.delayed:
            self.times_delayed[name] += 1

        # Phase C: task progress. Every point an agent passed this tick (not only where it ended) advances
        # its claimed task's next waypoint; reaching the last one completes the task. Then this tick's new
        # tasks are released into the book.
        completed = {}
        for name in self.agents:
            passed = [start[name]] + [entry_pos(e) for e in result.entries.get(name, [])]
            done = self.task_book.advance(name, passed, self.t)
            if done is not None:
                completed[name] = done
        self.new_tasks = self.task_book.add(self.generator.release(self.t), self.t) if self.t < self.horizon else []

        # Phase D: collisions and rewards. Per agent: + task_reward for a completed task, - collision_penalty
        # per agent it collided with, - hold_penalty if held, - step_penalty.
        partners = {name: [] for name in self.agents}
        for a, b in result.collisions:
            partners[a].append(b)
            partners[b].append(a)
        self.n_collisions += len(result.collisions)
        self.last_collided = {a for pair in result.collisions for a in pair}

        cfg = self.config
        rewards = {name: cfg["task_reward"] * (name in completed) - cfg["collision_penalty"] * len(partners[name])
                   - cfg["hold_penalty"] * (name in result.held) - cfg["step_penalty"] for name in self.agents}

        # Phase E: episode end, infos, observations. Terminated when the generator's run is finished or on a
        # collision in "terminate" mode; truncated at the horizon (never both). An ended episode empties
        # self.agents (PettingZoo's stop signal).
        finished = self.generator.finished(self.task_book.completed)
        crashed = cfg["collision_mode"] == "terminate" and bool(result.collisions)
        terminations = {name: finished or crashed for name in self.agents}
        truncations = {name: self.t >= self.horizon and not (finished or crashed) for name in self.agents}
        infos = {name: _info(consumed[name], name in result.held, name in result.delayed, name in blocked,
                             self.task_book.claim_of.get(name), claim_error.get(name), completed.get(name),
                             partners[name]) for name in self.agents}
        obs = self._observe()
        if self.render_mode == "human":
            self.render()
        if finished or crashed or self.t >= self.horizon:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------ for planners
    def world(self) -> dict:
        """The full state, for planners: time, every agent (pose, heading, body, type, claim, delayed /
        held / collided last tick, the rest of its kept path) and every open task (waypoints, next waypoint, who may
        take it, who holds it, release time), the tasks released at this tick (``new_tasks``, as the
        generator made them), the agents delayed last tick (``delayed``, in the order the backend handled
        them), the parking spots and the map."""
        task_book = self.task_book
        return {
            "t": self.t, "dt": self.dt, "graph_map": self.graph_map, "parking": list(self.parking),
            "agents": {name: {"pose": self.poses[name], "heading": self.headings.get(name),
                              "body": self.bodies[name], "type": self.types[name],
                              "claim": task_book.claim_of.get(name), "delayed": name in self.last_delayed,
                              "held": name in self.last_held, "collided": name in self.last_collided,
                              "path": self.follower.remaining(name)}
                       for name in self.possible_agents},
            "tasks": {name: {"waypoints": list(task_book.tasks[name]["waypoints"]), "next_wp": task_book.next_wp[name],
                             "types": task_book.tasks[name].get("types"), "agent": task_book.tasks[name].get("agent"),
                             "claimed_by": task_book.claimed_by.get(name), "released": task_book.released_at[name]}
                      for name in task_book.open_tasks()},
            "new_tasks": [dict(task) for task in self.new_tasks],
            "delayed": list(self.delayed_order),
            "completed": task_book.completed, "target": self.generator.target, "n_collisions": self.n_collisions,
        }

    def trail(self, name, n=None) -> list:
        """The last ``n`` positions of agent ``name``'s executed schedule (all with ``n=None``), oldest first."""
        entries = self._schedule[name] if n is None else self._schedule[name][-n:]
        return [entry_pos(e) for e in entries]

    def state(self) -> np.ndarray:
        """Global state: every agent's position and yaw (radians), in ``possible_agents`` order."""
        rows = [list(self.poses[n]) + [observations.yaw_of(self.headings.get(n))] for n in self.possible_agents]
        return np.asarray(rows, dtype=np.float32).ravel()

    def schedule(self) -> dict:
        """The executed paths: agent -> ``[{t, x, y[, z][, yaw[, pitch]]}, ...]`` (``solve_mapd``'s format)."""
        return copy.deepcopy(self._schedule)

    def summary(self, extra: dict | None = None, solver_config: dict | None = None) -> dict:
        """A solution summary with the keys of ``solve_mapd``'s (costs, completed tasks, exact collision
        check of the whole schedule, ...), plus ``task_stats`` and ``collisions_during_run``. ``extra``
        is merged into the run info (e.g. a policy's ``stats()``); ``solver_config`` overrides the solver
        fields (``mapf_solver_name``, ``heuristic_type``, ...)."""
        from path_planning.multi_agent_planner.mapf_solver import (_bodies_of, check_solution_collision,
                                                                   summarize_solution)
        bodies = _bodies_of(self.fleet)
        info = {
            "success": self.generator.target is None or self.generator.finished(self.task_book.completed),
            "steps": self.t, "horizon": self.horizon, "completed_tasks": self.task_book.completed,
            "n_tasks": self.generator.released, "target_tasks": self.generator.target,
            "completed_tasks_times": dict(self.task_book.done_at), "times_agent_delayed": dict(self.times_delayed),
            "collisions_during_run": self.n_collisions, "task_stats": self.task_book.stats(),
            "collision_mode": self.config["collision_mode"], **(extra or {}),
        }
        schedule = self.schedule()
        info = check_solution_collision(schedule, 0.0, info, bodies, self.graph_map, require_success=False)
        if info["collision"]:
            info["success"] = False
        config = {"mapf_solver_name": (extra or {}).get("policy", "mapd_env"), "agent_radius": 0.0,
                  "agent_velocity": 0.0, "time_limit": None, "max_iterations": None, "heuristic_type": None,
                  **(solver_config or {})}
        return summarize_solution(schedule, info, config, self.graph_map, bodies)

    # ------------------------------------------------------------------ rendering
    def render(self):
        """Draw the current state with ``MAPDRenderer`` (see ``render``): ``"rgb_array"`` returns an
        ``(H, W, 3)`` uint8 image, ``"human"`` updates a live window (called by ``reset`` and ``step``),
        no ``render_mode``: None. ``render_kwargs`` (constructor) are passed to the renderer."""
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from path_planning.envs.mapd.render import MAPDRenderer
            kwargs = {"fps": self.metadata["render_fps"], **self.render_kwargs}
            self._renderer = MAPDRenderer(self, self.render_mode, **kwargs)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.backend.close()


def _info(consumed=0, held=False, delayed=False, blocked=False, claim=None, claim_error=None, completed=None,
          collided_with=()) -> dict:
    """One agent's infos entry."""
    return {"consumed": consumed, "held": held, "delayed": delayed, "blocked": blocked, "claim": claim,
            "claim_error": claim_error, "completed": completed, "collided_with": list(collided_with)}


def make_env(graph_map, tasks, **kwargs) -> MAPDParallelEnv:
    """``MAPDParallelEnv(graph_map, tasks, **kwargs)``."""
    return MAPDParallelEnv(graph_map, tasks, **kwargs)
