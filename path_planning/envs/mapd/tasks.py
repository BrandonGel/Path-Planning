"""The task book of the MAPD environment: which tasks exist, who works on which, and when they are done.

A task is ``{task_name, start_time, waypoints[, types][, agent]}`` as ``TaskGenerator.release`` makes it.
An agent *claims* a task (one at a time); it then completes the task by standing on its waypoints in
order (within ``tolerance``); reaching the last one completes it and frees the agent. The environment,
not the planner, judges progress and completion.
"""
from __future__ import annotations

import math


class TaskBook:
    def __init__(self, tolerance: float = 1e-6):
        self.tolerance = float(tolerance)
        self.tasks: dict = {}          # name -> task dict (waypoints as tuples)
        self.released_at: dict = {}    # name -> time
        self.claimed_by: dict = {}     # task name -> agent name (open tasks only)
        self.claimed_at: dict = {}     # task name -> time of the (last) claim
        self.claim_of: dict = {}       # agent name -> task name
        self.next_wp: dict = {}        # task name -> index of the next waypoint to reach
        self.done_at: dict = {}        # task name -> completion time
        self.done_by: dict = {}        # task name -> agent name
        self.open: dict = {}           # open task names (values unused), in release order

    # ------------------------------------------------------------------ tasks
    def add(self, tasks, t) -> list:
        """Register released tasks; returns them with their waypoints as tuples."""
        out = []
        for task in tasks:
            task = dict(task)
            task["waypoints"] = [tuple(float(c) for c in p) for p in task["waypoints"]]
            name = task["task_name"]
            if name in self.tasks:
                raise ValueError(f"task {name!r} released twice")
            self.tasks[name] = task
            self.released_at[name] = t
            self.next_wp[name] = 0
            self.open[name] = None
            out.append(task)
        return out

    def open_tasks(self) -> list:
        """Names of the released tasks that are not done (claimed or not), in release order."""
        return list(self.open)

    def unclaimed(self) -> list:
        return [name for name in self.open if name not in self.claimed_by]

    def allowed(self, task_name, agent_name, agent_type) -> bool:
        """Whether the agent may claim the task (it is open and either unclaimed or claimed by it)."""
        task = self.tasks[task_name]
        if task.get("agent") is not None and task["agent"] != agent_name:
            return False
        return task.get("types") is None or agent_type in task["types"]

    @property
    def completed(self) -> int:
        return len(self.done_at)

    # ------------------------------------------------------------------ claims
    def claim(self, agent_name, agent_type, task_name, t) -> str | None:
        """Give ``task_name`` to the agent (dropping the one it held). Returns an error message, or None."""
        if self.claim_of.get(agent_name) == task_name:
            return None
        if task_name not in self.tasks:
            return f"unknown task {task_name!r}"
        if task_name in self.done_at:
            return f"task {task_name!r} is already done"
        holder = self.claimed_by.get(task_name)
        if holder is not None and holder != agent_name:
            return f"task {task_name!r} is claimed by {holder!r}"
        if not self.allowed(task_name, agent_name, agent_type):
            task = self.tasks[task_name]
            return f"task {task_name!r} is for {task.get('agent') or task.get('types')}, not {agent_name!r} ({agent_type})"
        self.release(agent_name)
        self.claimed_by[task_name] = agent_name
        self.claim_of[agent_name] = task_name
        self.claimed_at[task_name] = t
        return None

    def release(self, agent_name) -> None:
        """Drop the agent's claim (its progress on the task is kept for whoever claims it next)."""
        task_name = self.claim_of.pop(agent_name, None)
        if task_name is not None:
            self.claimed_by.pop(task_name, None)

    # ------------------------------------------------------------------ progress
    def advance(self, agent_name, points, t) -> str | None:
        """Progress the agent's claimed task along the points it passed this tick (in order; the last is
        where it stands). Returns the name of the task it completed, or None."""
        task_name = self.claim_of.get(agent_name)
        if task_name is None:
            return None
        waypoints = self.tasks[task_name]["waypoints"]
        k = self.next_wp[task_name]
        for p in points:
            while k < len(waypoints) and math.dist(p, waypoints[k]) <= self.tolerance:
                k += 1
        self.next_wp[task_name] = k
        if k < len(waypoints):
            return None
        self.done_at[task_name] = t
        del self.open[task_name]
        self.done_by[task_name] = agent_name
        self.release(agent_name)
        return task_name

    def target(self, agent_name):
        """The next waypoint of the agent's claimed task and how many waypoints are left (None, 0 without one)."""
        task_name = self.claim_of.get(agent_name)
        if task_name is None:
            return None, 0
        waypoints = self.tasks[task_name]["waypoints"]
        k = self.next_wp[task_name]
        return waypoints[k], len(waypoints) - k

    def stats(self) -> dict:
        """Per completed task: release, claim and completion times."""
        return {name: {"released": self.released_at[name], "claimed": self.claimed_at.get(name),
                       "completed": self.done_at[name], "agent": self.done_by[name]} for name in self.done_at}
