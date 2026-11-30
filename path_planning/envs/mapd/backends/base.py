"""The world the MAPD environment runs on: where the agents are and how one tick of motion plays out.

The environment turns every agent's action into a ``Segment`` (the points it means to pass this tick) and
hands them to a backend, which decides what actually happens: who moves, who is held or delayed, which
bodies touch. ``KinematicBackend`` executes segments exactly (with the hold rules of the Neural-ATTF
simulation). A physics backend (Isaac Sim) would instead:

- ``reset``: spawn one prim per agent from its ``Agent`` shape (``agent.shape``, ``agent.reach``) at its
  start pose, with the map's obstacles as static colliders;
- ``step``: send each segment's points as pose / velocity targets to the agents' controllers, step the
  physics ``dt / physics_dt`` times, and read back the poses and the contact sensors;
- support ``collision_mode="report"`` only (contacts are physical; nothing can be held after the fact).

Positions are in the environment's frame (the roadmap frame of the map). Headings are degrees (yaw;
``(yaw, pitch)`` in 3D), as in the schedules.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

COLLISION_MODES = ("hold", "report", "terminate")


@dataclass
class StepResult:
    """What one tick did. ``entries``: per agent, the schedule entries ``{t, x, y[, z][, yaw[, pitch]]}``
    recorded this tick (the last at the end of the tick); ``moved``: agents that followed their segment;
    ``held``: agents stopped to avoid a collision; ``delayed``: agents that did not follow their segment
    (held or randomly delayed: a planner should re-plan them); ``collisions``: ``{(a, b): time}`` for
    bodies that touched this tick (``report`` / ``terminate`` modes)."""
    entries: dict = field(default_factory=dict)
    moved: set = field(default_factory=set)
    held: set = field(default_factory=set)
    delayed: set = field(default_factory=set)
    collisions: dict = field(default_factory=dict)
    order: list = field(default_factory=list)       # the order the agents were processed in this tick


class Backend(ABC):
    """See the module docstring. ``agents``: the agent dicts (``name``, ``start``, optional ``agent`` body
    and ``yaw`` / ``pitch``)."""

    collision_modes = COLLISION_MODES
    collision_mode = "report"     # the mode this backend runs in (the env follows it); one of collision_modes

    @abstractmethod
    def reset(self, agents: list, rng) -> dict:
        """Place the agents; returns the first schedule entry of each (at t = 0)."""

    @abstractmethod
    def step(self, segments: dict, t: float, dt: float) -> StepResult:
        """Play the tick ``(t - dt, t]``: ``segments`` maps agent name -> ``Segment``."""

    @abstractmethod
    def poses(self) -> dict:
        """Agent name -> position tuple."""

    @abstractmethod
    def headings(self) -> dict:
        """Agent name -> heading (degrees; None for agents without a body)."""

    def close(self) -> None:
        pass
