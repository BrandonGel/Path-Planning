"""Exact kinematic execution of the agents' segments: the motion and hold rules Neural-ATTF is executed
with (they replace its former ``Simulation``).

Per tick, in a shuffled agent order:

1. an agent with a command is randomly delayed (held in place) with ``delay_probability``;
2. ``collision_mode="hold"``: agents that would end on the same position, or swap positions, are held
   (repeatedly, until none do); then any agent whose body, moving, would run into an agent standing still
   is held too (exact bodies via ``graph_map.agent_conflicts``; moving away from a body it already touches
   is allowed). ``"report"`` / ``"terminate"``: everyone moves as commanded and the bodies that touch this
   tick are reported (``check_collision_bodies``; point particles: same end position or a swap);
3. the passed points are stamped over the tick (the segment's fractions, else by arc length) and each
   agent with a body faces along its last move.
"""
from __future__ import annotations

import math

import numpy as np

from path_planning.envs.mapd.backends.base import COLLISION_MODES, Backend, StepResult
from path_planning.multi_agent_planner.centralized.cbs.data_types import (_heading_of, _ori_between, put_heading,
                                                                          start_heading)


def _entry(t, pt, heading=None) -> dict:
    d = {"t": t, "x": float(pt[0]), "y": float(pt[1])}
    if len(pt) == 3:
        d["z"] = float(pt[2])
    return put_heading(d, heading)


def _polyline_point_dist(legs, point) -> float:
    if len(legs) == 1:
        return math.dist(point, legs[0])
    best = float("inf")
    for a, b in zip(legs, legs[1:]):
        ab = [y - x for x, y in zip(a, b)]
        ap = [p - x for x, p in zip(a, point)]
        denom = sum(c * c for c in ab)
        s = 0.0 if denom <= 0.0 else max(0.0, min(1.0, sum(x * y for x, y in zip(ap, ab)) / denom))
        best = min(best, math.dist(point, [x + s * c for x, c in zip(a, ab)]))
    return best


class KinematicBackend(Backend):
    def __init__(self, graph_map=None, collision_mode: str = "hold", delay_probability: float = 0.0):
        if collision_mode not in COLLISION_MODES:
            raise ValueError(f"collision_mode must be one of {COLLISION_MODES}, got {collision_mode!r}")
        self.graph_map = graph_map
        self.collision_mode = collision_mode
        self.delay_probability = float(delay_probability)
        self.delay_times = {}            # agent -> ticks it is delayed at (if moving), see set_delay_times

    # ------------------------------------------------------------------ state
    def set_delay_times(self, times: dict) -> None:
        """Scheduled delays: ``{agent: ticks}``; at those ticks a moving agent is held in place (and counts
        as delayed), on top of ``delay_probability``."""
        self.delay_times = {name: set(int(t) for t in ticks) for name, ticks in (times or {}).items()}

    def reset(self, agents, rng) -> dict:
        self.rng = rng
        self.names = [a["name"] for a in agents]
        self.bodies = {a["name"]: a.get("agent") for a in agents}
        self.reach = {name: 0.0 if b is None else b.reach for name, b in self.bodies.items()}
        self.heading = {a["name"]: start_heading(a) for a in agents if self.bodies[a["name"]] is not None}
        self.pos = {a["name"]: tuple(float(c) for c in a["start"]) for a in agents}
        self.last = {name: _entry(0, self.pos[name], self.heading.get(name)) for name in self.names}
        return {name: dict(e) for name, e in self.last.items()}

    def poses(self) -> dict:
        return dict(self.pos)

    def headings(self) -> dict:
        return {name: self.heading.get(name) for name in self.names}

    # ------------------------------------------------------------------ one tick
    def step(self, segments, t, dt) -> StepResult:
        order = list(self.names)
        self.rng.shuffle(order)
        now = dict(self.pos)
        moves = {}                       # name -> passed points (empty: stays)
        nxt = {}
        delayed = set()
        for name in order:
            seg = segments.get(name)
            if seg is None or not seg.active:
                moves[name], nxt[name] = [], now[name]
            elif self.rng.random() < self.delay_probability or t in self.delay_times.get(name, ()):
                moves[name], nxt[name] = [], now[name]
                delayed.add(name)
            else:
                moves[name] = [tuple(p) for p in seg.points]
                nxt[name] = moves[name][-1] if moves[name] else now[name]
        held = set()
        if self.collision_mode == "hold":
            held = self._hold(order, now, moves, nxt, delayed)
        result = StepResult(held=held, delayed=delayed | held, order=order)
        for name in order:
            pts = moves[name]
            seg = segments.get(name)
            if pts:
                result.moved.add(name)
                fracs = seg.fracs if seg.fracs is not None else self._arc_fracs(now[name], pts)
                entries, prev = [], now[name]
                for waypoint, frac in zip(pts, fracs):
                    if name in self.heading and waypoint != prev:
                        self.heading[name] = _ori_between(prev, waypoint)
                    prev = waypoint
                    entries.append(_entry((t - 1) + frac, waypoint, self.heading.get(name)))
            else:
                entries = [_entry(t, nxt[name], self.heading.get(name))]
            result.entries[name] = entries
        if self.collision_mode != "hold":
            result.collisions = self._contacts(order, now, nxt, result.entries)
        for name in order:
            self.pos[name] = nxt[name]
            self.last[name] = result.entries[name][-1]
        return result

    @staticmethod
    def _arc_fracs(agent_pos, pts) -> list:
        legs = [agent_pos] + list(pts)
        seg = [math.dist(legs[m], legs[m + 1]) for m in range(len(legs) - 1)]
        total = sum(seg)
        fracs, acc = [], 0.0
        for m in range(1, len(legs)):
            acc += seg[m - 1]
            fracs.append(acc / total if total > 0 else m / len(pts))
        return fracs

    def _stop(self, name, now, moves, nxt):
        moves[name], nxt[name] = [], now[name]

    def _hold(self, order, now, moves, nxt, delayed) -> set:
        """Hold the agents that would collide (see the module docstring); returns them."""
        held = set()
        collision = True
        while collision:
            # Every pair of agents (neither delayed nor held) that would end on the same position or swap
            # positions; found by position lookups instead of checking all pairs (the same set ``hit``).
            active = [n for n in order if n not in delayed and n not in held]
            by_end, by_start = {}, {}
            for n in active:
                by_end.setdefault(nxt[n], []).append(n)
                by_start.setdefault(now[n], []).append(n)
            hit = set()
            for group in by_end.values():
                if len(group) > 1:
                    hit.update(group)
            for a in active:
                for b in by_start.get(nxt[a], ()):
                    if b != a and nxt[b] == now[a]:
                        hit.update((a, b))
            collision = bool(hit)
            for name in hit:
                held.add(name)
                self._stop(name, now, moves, nxt)
        if any(r > 0.0 for r in self.reach.values()):
            changed = True
            while changed:
                changed = False
                stationary = [n for n in order if all(p == now[n] for p in moves[n])]
                resting = set(stationary)
                for name in order:
                    if name in delayed or name in held or not moves[name] or name in resting:
                        continue
                    legs = [now[name]] + moves[name]
                    for other in stationary:
                        if other != name and self._hits_resting(name, legs, other, now[other]):
                            held.add(name)
                            self._stop(name, now, moves, nxt)
                            changed = True
                            break
        return held

    def _hits_resting(self, name, legs, other, rest) -> bool:
        """Whether ``name`` moving along ``legs`` runs into ``other`` resting at ``rest`` (touching from the
        start counts only if the motion brings the centres closer)."""
        clearance = self.reach[name] + self.reach[other] - 1e-9
        if clearance <= 0.0:
            return False
        d_min = _polyline_point_dist(legs, rest)
        if d_min >= clearance:
            return False
        mover, other_body = self.bodies[name], self.bodies[other]
        if mover is not None and other_body is not None and not (mover.is_ball and other_body.is_ball) and self.graph_map is not None:
            pts = [legs[0]] + [q for p, q in zip(legs, legs[1:]) if tuple(q) != tuple(p)]
            hits = self.graph_map.agent_conflicts(
                [mover, other_body], [np.array(pts, dtype=float), np.array([rest], dtype=float)],
                goal_hold=[0.0, float("inf")],
                heading=[None, None if other_body.is_ball else _heading_of(self.heading[other])], first_only=True)
            if not hits:
                return False
            if next(iter(hits.values())) > 1e-9:
                return True
        return d_min < math.dist(legs[0], rest) - 1e-9

    def _contacts(self, order, now, nxt, entries) -> dict:
        """Bodies that touch during this tick: ``{(a, b): time}`` (names sorted)."""
        if any(b is not None for b in self.bodies.values()):
            from path_planning.utils.checker import check_collision_bodies
            bodied = [name for name in order if self.bodies[name] is not None]
            if len(bodied) < 2:
                return {}
            window = {name: [self.last[name]] + entries[name] for name in bodied}
            bodies = {name: self.bodies[name] for name in bodied}
            return dict(check_collision_bodies(window, bodies, self.graph_map, verbose=False))
        out = {}
        names = sorted(order)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if nxt[a] == nxt[b] or (now[a] == nxt[b] and now[b] == nxt[a]):
                    out[(a, b)] = float(entries[a][-1]["t"])
        return out
