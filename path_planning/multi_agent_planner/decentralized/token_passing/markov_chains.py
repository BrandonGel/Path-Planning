"""Conflict probability of a path under random delays (p-TP), ported from Lodz97's
``Simulation/markov_chains.py`` (MIT, (c) 2021 Giacomo Lodigiani; see ``LICENSE_Lodz97``).

Each agent's committed path is a Markov chain: at every step the agent stays where it is with probability
``pd`` (a delay) and moves on to the next path entry otherwise, and it stays at the last entry for good.
``conflict_prob`` puts a candidate path through the same chain and adds up, step by step, the chance
that it and some other agent are at the same point.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


class MarkovChains:
    """The chains of ``paths`` (``{agent: [point, ...]}``) for the delay probability ``pd`` (in [0, 1))."""

    def __init__(self, paths: dict, pd: float):
        if not 0.0 <= pd < 1.0:
            raise ValueError(f"pd must be in [0, 1), got {pd!r}")
        self.pd = float(pd)
        self.chains = {}
        self.prob = {}                  # step -> point -> [probability each agent is there]
        self._add(paths, self.prob)

    def _add(self, paths: dict, prob: dict) -> None:
        """Add each path's chain to ``self.chains`` and its occupancy probabilities per step to ``prob``
        (until it is at its last entry with probability >= 0.99; entries above 1e-5 are kept)."""
        for name, path in paths.items():
            n = len(path)
            chain = np.identity(n) * self.pd
            for i in range(n - 1):
                chain[i][i + 1] = 1.0 - self.pd
            chain[n - 1][n - 1] = 1.0
            self.chains[name] = sparse.csr_matrix(chain)
            s = np.zeros(n)
            s[0] = 1.0
            step = 0
            while s[-1] < 0.99:
                step += 1
                at = prob.setdefault(step, {})
                s = s @ chain
                for j in np.flatnonzero(s > 10e-6):
                    at.setdefault(tuple(path[j]), []).append(float(s[j]))

    def conflict_prob(self, path) -> dict:
        """``{"prob", "t_max_conf", "pos_max_conf"}``: the probability that ``path`` meets at least one
        other agent, the step where a conflict is likeliest and the point likeliest to conflict then
        (None if there is none)."""
        dist = {}
        self._add({"_candidate": path}, dist)
        conf_at = {}
        best_prob, best_t, best_at = 0.0, 0, {}
        for t, points in dist.items():
            total, at = 0.0, {}
            others = self.prob.get(t)
            if others:
                for point, p_here in points.items():
                    if point in others:
                        p_any = 1.0 - float(np.prod([1.0 - x for x in others[point]]))
                        at[point] = p_any * p_here[0]
                        total += at[point]
            conf_at[t] = total
            if total > best_prob:
                best_prob, best_t, best_at = total, t, at
        prob = 1.0 - float(np.prod([1.0 - x for x in conf_at.values()]))
        pos = max(best_at, key=best_at.get) if best_at else None
        return {"prob": prob, "t_max_conf": best_t, "pos_max_conf": pos}
