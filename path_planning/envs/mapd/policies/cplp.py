"""CPLP (``decentralized/cplp``: Combrink et al.'s continuous-time prioritised lifelong planner) as a policy of
``MAPDParallelEnv``.

CPLP plans open loop in continuous time, as its own ``main.run_instance`` drives it: with the env's clock
tau = t * dt, it is called at tau >= the time it asked to be called again (``plan_end - delta``), or as soon
as tasks arrive while it is idle, with the tasks released since, and plans from ``tau + delta`` on. Each
agent's committed actions (moves along edges, waits) are sent as time-sampled path entries, one per tick
(``{"pos", "via", "via_t"}``: the vertices passed within a tick and when). An agent claims the task it is
locked to (multi-waypoint tasks) or, for a single-waypoint task, the task it is planned to complete within
the coming tick, so that the env credits the visits CPLP counts. CPLP has no delay recovery: agents the env
delays or holds are counted (``stats()["held_or_delayed"]``), not re-planned.

Agents are equal discs: the fleet's bodies (balls of one reach and speed), or point agents with ``radius``
(and ``speed``, default 1) given. CPLP plans them ``clearance_margin`` larger (its intervals let discs touch,
which the exact collision checker counts as a collision).
"""
from __future__ import annotations

import math
import time

from path_planning.multi_agent_planner.decentralized.cplp import CPLP, GraphPreProcessor, RoadmapGraph, Task


class CPLPPolicy:
    name = "cplp"

    def __init__(self, graph_map, agents, parking=None, radius=None, speed=None, delta=None, dt: float = 1.0,
                 ccbs_time_limit: float = 0.025, clearance_margin: float = 0.005, seed: int = 0):
        bodies = [a.get("agent") for a in agents]
        if any(b is not None for b in bodies):
            if any(b is None or not b.is_ball for b in bodies):
                raise ValueError("CPLP plans equal discs: every agent needs a ball body")
            reaches = {round(b.reach, 9) for b in bodies}
            speeds = {b.max_speed for b in bodies}
            if len(reaches) != 1 or len(speeds) != 1:
                raise ValueError(f"CPLP plans equal discs: the fleet has reaches {sorted(reaches)} / speeds {speeds}")
            radius, speed = (radius if radius is not None else bodies[0].reach,
                             speed if speed is not None else bodies[0].max_speed)
        elif radius is None:
            raise ValueError("CPLP plans discs: give the point agents a radius")
        self.radius, self.speed = float(radius), float(speed or 1.0)
        self.dt = float(dt)
        self.roadmap = RoadmapGraph(graph_map, self.speed)
        t0 = time.perf_counter()
        # CPLP's intervals let discs touch; the margin keeps them a hair apart (the exact checker flags touching)
        self.clearance_margin = float(clearance_margin)
        gpp = GraphPreProcessor(self.roadmap.graph, self.radius + self.clearance_margin, self.speed)
        gpp.annotate_graph_with_ctc()
        self.preprocessing_time = time.perf_counter() - t0
        starts = {}
        for a in agents:
            v = self.roadmap.vertex_of(a["start"])
            if self.roadmap.point_of(v) != tuple(float(c) for c in a["start"]):
                raise ValueError(f"CPLP: agent {a['name']!r} does not start on a roadmap node: {a['start']}")
            starts[a["name"]] = v
        self.names = [a["name"] for a in agents]
        self.delta = float(delta) if delta is not None else max(len(agents) ** 1.5, 100) / 1000
        self.planner = CPLP(self.roadmap.graph, set(self.names), starts, self.delta, gpp.V_vvc, gpp.V_vec,
                            gpp.E_vec, gpp.E_eec, gpp.dist, seed=seed)
        self.planner.CCBS_time_limit = float(ccbs_time_limit)
        # the env credits one task per agent per tick: a pickup counts from the tick after a delivery on
        self.planner.free_after = lambda t: (math.floor(t / self.dt + 1e-9) + 1) * self.dt + 1e-9
        self.planner.one_task_at_a_time = True      # an agent holds one claim at a time
        self.pending = []
        self.next_plan = None
        self.algo_time = 0.0
        self.plan_calls = 0
        self.paths_sent = 0
        self.held_or_delayed = 0
        self._sent = {}
        self._visits = {}            # task name -> planned waypoint visits [(time, agent)]

    # ------------------------------------------------------------------ plans as path entries
    def _timeline(self, name):
        """``[(t0, t1, p0, p1)]``: the agent's committed motion, piece by piece (waits have p0 == p1)."""
        out = []
        for action in self.planner.plans[name]:
            if len(action) == 2:
                (u, v), t = action
                out.append((t, t + self.planner.edge_weight((u, v)), self.roadmap.point_of(u), self.roadmap.point_of(v)))
            else:
                v, t0, t1 = action
                p = self.roadmap.point_of(v)
                out.append((t0, t1, p, p))
        return out

    @staticmethod
    def _at(pieces, t):
        for t0, t1, p0, p1 in pieces:
            if t <= t1 + 1e-12:
                if t <= t0 or t1 <= t0:
                    return p0
                f = (t - t0) / (t1 - t0)
                return tuple(a + f * (b - a) for a, b in zip(p0, p1))
        return pieces[-1][3]

    def _path(self, name, tau):
        """Entries for ticks tau + dt, tau + 2 dt, ... up to the end of the agent's plan."""
        pieces = [p for p in self._timeline(name) if p[1] > tau - 1e-12]
        if not pieces:
            return []
        end = pieces[-1][1]
        entries = [self._at(pieces, tau)]
        k = 1
        while tau + (k - 1) * self.dt < end - 1e-9:
            a, b = tau + (k - 1) * self.dt, tau + k * self.dt
            events = {}                              # every piece boundary strictly inside the tick
            for t0, t1, p0, p1 in pieces:
                for t, q in ((t0, p0), (t1, p1)):
                    if a + 1e-9 < t < b - 1e-9:
                        events.setdefault(round(t, 9), q)
            via = [events[t] for t in sorted(events)]
            via_t = [(t - a) / self.dt for t in sorted(events)]
            entries.append({"pos": self._at(pieces, b), "via": via, "via_t": via_t})
            k += 1
        return entries

    # ------------------------------------------------------------------ claims
    def _claim(self, name, tau, open_tasks, pose):
        """The task ``name`` should hold now: the open task it visits next (from tau on) in the committed plans;
        else one whose planned visit by it is past but not credited yet while it stands on that task's next
        waypoint (CPLP writes an idle agent's wait only at its next call, dated back); else the task it is
        locked to whose next visit is not planned yet (None: none)."""
        p = self.planner
        best = None
        for task_name, visits in self._visits.items():
            if task_name in open_tasks:
                for t, agent in visits:
                    if agent == name and t > tau - 1e-9 and (best is None or (t, task_name) < best):
                        best = (t, task_name)
        if best is not None:
            return best[1]
        here = tuple(float(c) for c in pose)
        for task_name in sorted(self._visits):
            task = open_tasks.get(task_name)
            if task is None or task["next_wp"] >= len(task["waypoints"]):
                continue
            if any(agent == name for _, agent in self._visits[task_name]) and \
                    tuple(float(c) for c in task["waypoints"][task["next_wp"]]) == here:
                return task_name
        for task in sorted(p.task_set, key=lambda x: str(x.name)):
            if task.agent == name and task.name in open_tasks:
                return task.name
        return None

    # ------------------------------------------------------------------ one step
    def act(self, obs, infos, world) -> dict:
        tau = world["t"] * self.dt
        self.held_or_delayed += len(world["delayed"])
        for task in world["new_tasks"]:
            self.pending.append(Task(task["task_name"], [self.roadmap.vertex_of(q) for q in task["waypoints"]],
                                     float(task["start_time"]) * self.dt))
        due = (self.next_plan is not None and tau >= self.next_plan - 1e-9) or (self.next_plan is None and self.pending)
        if due:
            t0 = time.perf_counter()
            end = self.planner.plan(tau + self.delta, set(self.pending))
            self.algo_time += time.perf_counter() - t0
            self.plan_calls += 1
            self.pending = []
            self.next_plan = max(end - self.delta, tau) if end is not None else None

        # the waypoint visits the committed plans make (a pickup locks its task), of the planner's tasks and of
        # those released since its last call, for the claims
        self._visits = dict(self.planner.visits)
        self._visits.update(self.planner.preview_progress(self.pending))
        actions = {}
        open_tasks = world["tasks"]
        for name in infos:
            action = {}
            plan = self.planner.plans[name]
            sig = (len(plan), plan[-1] if plan else None)
            if sig != self._sent.get(name):
                path = self._path(name, tau)
                if path:
                    action["path"] = path
                    self.paths_sent += 1
                self._sent[name] = sig
            want = self._claim(name, tau, open_tasks, world["agents"][name]["pose"])
            if world["agents"][name].get("claim") not in (None, want):
                action["release"] = True
            if want is not None:
                action["claim"] = want
            actions[name] = action
        return actions

    def stats(self) -> dict:
        p = self.planner
        return {"policy": self.name, "algo_time": self.algo_time, "plan_calls": self.plan_calls,
                "paths_sent": self.paths_sent, "preprocessing_time": self.preprocessing_time,
                "planner_completed_tasks": len(p.completed), "held_or_delayed": self.held_or_delayed,
                "radius": self.radius, "speed": self.speed, "delta": self.delta,
                "ccbs_found": sum(1 for log in p.log["Plan"].values() if log.get("CCBS")),
                "ccbs_failed": sum(1 for log in p.log["Plan"].values() if log.get("CCBS failed"))}
