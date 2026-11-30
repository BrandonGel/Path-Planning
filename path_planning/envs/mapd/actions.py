"""Actions of the MAPD environment and how they become one tick of motion.

An agent's action is a dict (every key optional; ``None`` or a missing agent: keep going):

- ``path``: a list of positions to follow from where the agent stands (high level). Kept between steps
  until it is replaced or used up. An entry may be a point, a dict ``{"pos": p, "via": [...], "via_t":
  [...]}``, or any point tuple carrying ``via`` / ``via_t`` attributes: ``via`` are positions passed
  *within* the tick that ends at the entry, ``via_t`` their tick fractions. An entry with ``via_t`` is
  time-sampled ("here at the end of the tick") and is consumed exactly one per tick; others are followed
  at the body's ``max_speed`` (an agent without a speed takes one entry per tick).
- ``pose``: a target position (low level): the agent moves straight towards it, at most ``max_speed x dt``
  (no speed: the whole way in one tick).
- ``velocity``: a velocity (world units per time unit), capped at ``max_speed``.
- ``stop``: True to drop the kept path and wait.
- ``claim``: a task name to work on (or, with the Gymnasium action space, the index of a task in the
  observation, 1-based; 0 keeps the current claim). ``release``: True drops the current claim.

The Gymnasium form (see ``observations.action_space``) is ``{"mode", "target", "velocity", "claim"}`` with
``mode`` 0 keep, 1 pose, 2 velocity, 3 stop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

GYM_MODES = ("keep", "pose", "velocity", "stop")


class Waypoint(tuple):
    """A path entry: a position tuple (the tuple itself is the position the entry ends at) with
    via   - intermediate positions passed on the way to it, in order (empty: a straight move);
    via_t - the tick fraction, in (0, 1), at which each ``via`` position is reached (the entry itself is
            reached at 1.0). None: not time-sampled. Note ``via_t=()`` with no ``via`` IS time-sampled.
    Cases (see ``advance_plan``):
    1) pos only: a straight move to it.
    2) pos and via: a move along the polyline via[0] -> ... -> pos, timed by arc length.
       In cases 1 and 2 an entry is never split: a tick takes as many whole entries as fit in
       ``max_speed x dt`` but at least one, so a single entry longer than that is still driven in one tick
       (no speed: one entry per tick).
    3) pos, via and via_t: time-sampled; exactly one such entry per tick, at the fractions given,
       whatever the speed budget.
    The fractions are of one tick, whatever ``dt`` is (0.5 = half way through the tick).
    """

    def __new__(cls, pos, via=(), via_t=None):
        obj = super().__new__(cls, tuple(float(c) for c in pos))
        obj.via = tuple(tuple(float(c) for c in v) for v in via)
        obj.via_t = None if via_t is None else tuple(float(f) for f in via_t)
        if obj.via_t is not None and len(obj.via_t) != len(obj.via):
            raise ValueError("path entry: via_t must align with via")
        return obj


def entry_pos(entry) -> tuple:
    """The position of a schedule entry ``{x, y[, z], ...}``."""
    return (entry["x"], entry["y"], entry["z"]) if "z" in entry else (entry["x"], entry["y"])


def points_of(entry) -> list:
    """The positions a path entry passes within its tick: its ``via``, then the entry."""
    return [tuple(v) for v in getattr(entry, "via", ())] + [tuple(entry)]


def as_waypoint(entry):
    """A path entry as something with ``via`` / ``via_t`` (entries that already carry them are kept)."""
    if isinstance(entry, dict):
        if "pos" in entry:
            return Waypoint(entry["pos"], entry.get("via", ()), entry.get("via_t"))
        return Waypoint(entry_pos(entry))
    if hasattr(entry, "via"):
        return entry
    return Waypoint(entry)


@dataclass
class Command:
    """One agent's parsed action."""
    path: list | None = None
    pose: tuple | None = None
    velocity: tuple | None = None
    stop: bool = False
    claim: str | None = None
    release: bool = False
    error: str | None = None          # a claim index that names no task (reported, not raised)


@dataclass
class Segment:
    """One tick of an agent's motion, handed to the backend: the points it passes (not its current
    position; the last is where it ends) and their tick fractions (None: proportional to arc length).
    ``active``: the agent was commanded to do something this tick (an idle agent is never delayed)."""
    points: list = field(default_factory=list)
    fracs: list | None = None
    active: bool = False


def parse_action(action, visible_tasks) -> Command:
    """An action dict (or the Gymnasium form) as a ``Command``. ``visible_tasks``: the task names of the
    agent's last observation, which a numeric ``claim`` indexes (1-based)."""
    if action is None:
        return Command()
    if not isinstance(action, dict):
        raise ValueError(f"an action must be a dict, got {type(action).__name__}")
    cmd = Command()
    claim = action.get("claim")
    if isinstance(claim, (int, np.integer)) and not isinstance(claim, bool):
        claim = int(claim)
        if claim > 0:
            if claim > len(visible_tasks):
                cmd.error = f"claim {claim}: the observation shows {len(visible_tasks)} tasks"
            else:
                cmd.claim = visible_tasks[claim - 1]
    elif claim is not None:
        cmd.claim = str(claim)
    cmd.release = bool(action.get("release", False))
    if "mode" in action:                                   # the Gymnasium form
        mode = GYM_MODES[int(action["mode"])]
        if mode == "pose":
            cmd.pose = tuple(float(c) for c in np.asarray(action["target"]).ravel())
        elif mode == "velocity":
            cmd.velocity = tuple(float(c) for c in np.asarray(action["velocity"]).ravel())
        elif mode == "stop":
            cmd.stop = True
        return cmd
    given = [key for key in ("path", "pose", "velocity") if action.get(key) is not None]
    if len(given) > 1:
        raise ValueError(f"an action takes one of path / pose / velocity, got {given}")
    if action.get("path") is not None:
        cmd.path = [as_waypoint(p) for p in action["path"]]
    if action.get("pose") is not None:
        cmd.pose = tuple(float(c) for c in action["pose"])
    if action.get("velocity") is not None:
        cmd.velocity = tuple(float(c) for c in action["velocity"])
    cmd.stop = bool(action.get("stop", False))
    return cmd


class PathFollower:
    """The kept path of every agent and the per-tick walk along it (the motion rule of the Neural-ATTF
    ``Simulation``, which planners that commit time-sampled paths rely on)."""

    def __init__(self, tolerance: float = 1e-9):
        self.tolerance = tolerance
        self.paths: dict = {}        # name -> [current position, entry, entry, ...]
        self.offset: dict = {}       # name -> 1 when the current position was put in front of the given path

    def set(self, name, path, agent_pos) -> None:
        """Keep ``path`` as the agent's path. ``agent_pos``: its current position. If the path does not start at
        ``agent_pos`` (within ``tolerance``), ``agent_pos`` is put in front of it (``offset`` 1)."""
        if not path:
            self.clear(name, agent_pos)
            return
        path = list(path)
        if math.dist(path[0], agent_pos) <= self.tolerance:
            self.paths[name], self.offset[name] = path, 0
        else:
            path.insert(0, Waypoint(agent_pos))
            self.paths[name], self.offset[name] = path, 1

    def clear(self, name, agent_pos) -> None:
        """Drop the agent's kept path: it then only holds ``agent_pos``, the agent's current position (it waits)."""
        self.paths[name], self.offset[name] = [Waypoint(agent_pos)], 0

    def remaining(self, name) -> list:
        """The agent's kept path without its current position (empty: nothing left to follow)."""
        return self.paths.get(name, [])[1:]

    def peek(self, name, budget):
        """``(n, points, fracs)``: entries this tick would use, the points passed and their fractions."""
        planned = self.paths.get(name, [])
        if len(planned) <= 1:
            return 0, [], None
        return advance_plan(planned, budget)

    def commit(self, name, n) -> int:
        """Remove the first ``n`` entries of the agent's kept path (the ones it just drove; called only once
        the backend moved it). Returns how many of them were entries of the path as the policy gave it."""
        if n <= 0:
            return 0
        self.paths[name] = self.paths[name][n:]
        used = n - self.offset.get(name, 0)
        self.offset[name] = 0
        return max(used, 0)


def step_points(planned, i) -> list:
    """Points visited going from ``planned[i]`` to ``planned[i + 1]``: its ``via``, then the entry."""
    return points_of(planned[i + 1])


def advance_plan(planned, budget):
    """Walk ``planned`` (``planned[0]`` is the current position) for one tick: ``(n, traversed, fracs)``.

    A time-sampled entry (with ``via_t``) is used exactly one per tick, whatever the budget, and carries its
    own fractions. Otherwise entries are taken while their arc length fits ``budget`` (at least one); a wait
    (zero-length step) takes exactly one entry and stops; ``budget <= 0`` takes one entry per tick."""
    traversed: list = []
    used = 0.0
    i = 0
    via_t = getattr(planned[1], "via_t", None)
    if via_t is not None:
        return 1, step_points(planned, 0), list(via_t) + [1.0]
    while i + 1 < len(planned):
        step = step_points(planned, i)
        legs = [tuple(planned[i])] + step
        seg = sum(math.dist(legs[m], legs[m + 1]) for m in range(len(legs) - 1))

        # A wait (zero-length step) ends the tick: it is taken (one entry) if it comes first, else left for
        # the next tick.
        if seg == 0.0:
            if not traversed:
                i += 1
                traversed.append(tuple(planned[i]))
            break

        # The next entry does not fit in what is left of the budget: stop (but take at least one entry).
        if budget > 0.0 and used + seg > budget and traversed:
            break

        used += seg
        i += 1
        traversed.extend(step)
        # Budget used up, or no speed (budget <= 0): one entry per tick.
        if budget <= 0.0 or used >= budget:
            break
    return i, traversed, None


def straight_move(agent_pos, target, budget) -> tuple:
    """The end of a straight move from ``agent_pos`` towards ``target`` of at most ``budget`` (<= 0: no cap)."""
    d = math.dist(agent_pos, target)
    if budget <= 0.0 or d <= budget:
        return tuple(float(c) for c in target)
    s = budget / d
    return tuple(float(h + s * (g - h)) for h, g in zip(agent_pos, target))
