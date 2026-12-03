"""``DiskCollisionTable``: the roadmap's disc sweep worked out once, before planning (as CPLP preprocesses its
graph). Built by ``CollisionBase.preprocess_disk_collision``; see the class."""
from __future__ import annotations

import time

import numpy as np

from path_planning.common.world.collision_checking.sweep.disc_sweep import (
    EdgeDir, move_departure_windows, sweep_paths, wait_departure_windows)

_ID = np.int32          # vertex ids in the table (half the size of the sweep's int64)


def edge_durations(V, src, tgt, velocity) -> np.ndarray:
    """How long a move along each edge ``src -> tgt`` (node indices into ``V``) takes at ``velocity``
    (None: 1 time unit each)."""
    if velocity is None:
        return np.ones(len(src))
    return np.linalg.norm(V[tgt] - V[src], axis=1) / velocity


def departure_rows(V, velocity, radius, src, tgt, obstacle_src=None, obstacle_tgt=None, obstacle_velocity=None,
                   point=None):
    """Exact departure windows for agents starting along the directed edges ``src -> tgt`` (node index
    arrays, positions ``V``, speed ``velocity``; None: 1 time unit per edge) against, row by row, a disc
    moving ``obstacle_src -> obstacle_tgt`` (positions; at ``obstacle_velocity``) or standing at ``point``:
    ``(lo, hi, hit)`` with sweep radius ``radius``. A move: departures in ``(lo, hi)`` after its start
    collide. A wait over ``[t1, t2]``: departures in ``(t1 + lo, t2 + hi)`` do."""
    U = V[src]
    m = edge_durations(V, src, tgt, velocity)
    va = (V[tgt] - U) / m[:, None]
    if point is not None:
        a, b, hit = wait_departure_windows(point, U, va, m, radius)
        return -b, -a, hit
    span = obstacle_tgt - obstacle_src
    tau = np.ones(len(src)) if obstacle_velocity is None else np.linalg.norm(span, axis=1) / obstacle_velocity
    return move_departure_windows(obstacle_src, span / tau[:, None], tau, U, va, m, radius)


class _Segments:
    """Rows of several paths back to back: path ``i``'s rows are ``ptr[i]:ptr[i + 1]`` of every array.
    ``get`` hands out views (read-only)."""

    def __init__(self, counts, *arrays):
        self.ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.arrays = arrays
        for array in arrays:
            array.flags.writeable = False

    @classmethod
    def of(cls, parts, dtypes):
        """From one tuple of arrays per path."""
        return cls([len(p[0]) for p in parts],
                   *(np.concatenate([p[k] for p in parts]).astype(dt) for k, dt in enumerate(dtypes)))

    def get(self, i):
        rows = slice(self.ptr[i], self.ptr[i + 1])
        return tuple(a[rows] for a in self.arrays)

    def owners(self) -> np.ndarray:
        """The path of every row."""
        return np.repeat(np.arange(len(self.ptr) - 1), np.diff(self.ptr))

    def __len__(self):
        return int(self.ptr[-1])

    @property
    def nbytes(self) -> int:
        return self.ptr.nbytes + sum(a.nbytes for a in self.arrays)


class DiskCollisionTable:
    """What a disc of sweep radius ``radius`` covers on the roadmap bound to ``backend``, for every directed
    roadmap edge and every vertex: the rows ``disc_sweep.sweep_paths`` gives for that move or wait.

    - ``move(src, tgt)``: ``((vertex, t1, t2), (src, tgt, t1, t2))`` for the move along the directed roadmap
      edge ``src -> tgt`` started at t = 0 (at ``velocity``; None: in 1 time unit), or None if the roadmap
      has no such edge.
    - ``wait(v)``: ``(vertices, (src, tgt))`` covered while standing at vertex ``v``.
    - ``exact`` (after ``add_departures``): also, for agents of the same radius and speed, CPLP's pairwise
      intervals. ``move_departures(src, tgt)``: ``(src, tgt, lo, hi)``, the directed edges an agent must not
      start along at an offset in ``(lo, hi)`` after that move's start (the two discs would come within
      ``radius`` while both are under way). ``wait_departures(v)``: the same for a disc standing at ``v``
      over ``[t1, t2]``: no start in ``(t1 + lo, t2 + hi)``. None until then.

    The arrays are views of the table: do not modify them (vertex ids are 32-bit). ``build_time`` (s), ``n_moves``, ``n_rows`` and
    ``nbytes`` describe it. ``save`` / ``load`` keep it in a ``.npz`` file between runs."""

    _SEGMENTS = ("_move_vertices", "_move_edges", "_wait_vertices", "_wait_edges", "_move_departures",
                 "_wait_departures")

    def __init__(self, backend, radius: float, velocity=None, chunk: int = 20000):
        started = time.perf_counter()
        self.radius, self.velocity = float(radius), velocity
        V = self._V = backend.vertex_positions
        src, tgt = self._bind_moves(backend)

        def swept(paths, hold):
            out = []
            for k in range(0, len(paths), chunk):
                out.extend(sweep_paths(backend, list(paths[k:k + chunk]), self.radius, velocity, goal_hold=hold))
            return out

        moves = swept(np.stack([V[src], V[tgt]], axis=1), 0.0)
        self._move_vertices = _Segments.of([r[0] for r in moves], (_ID, float, float))
        self._move_edges = _Segments.of([r[1] for r in moves], (_ID, _ID, float, float))
        waits = swept(V[:, None, :], float("inf"))             # (their windows are all (0, inf): not kept)
        self._wait_vertices = _Segments.of([r[0][:1] for r in waits], (_ID,))
        self._wait_edges = _Segments.of([r[1][:2] for r in waits], (_ID, _ID))
        self._move_departures = self._wait_departures = None
        self.build_time = time.perf_counter() - started

    def _bind_moves(self, backend):
        """The directed moves of ``backend``'s roadmap, in the table's order: sets ``_src``, ``_tgt``,
        ``_move_index`` and ``n_moves``."""
        lo, hi = backend.edge_src_array, backend.edge_tgt_array
        d = np.frombuffer(backend.edge_dir, dtype=np.uint8)
        src = self._src = np.concatenate([lo[d != EdgeDir.HIGH], hi[d != EdgeDir.LOW]])
        tgt = self._tgt = np.concatenate([hi[d != EdgeDir.HIGH], lo[d != EdgeDir.LOW]])
        self._move_index = {move: i for i, move in enumerate(zip(src.tolist(), tgt.tolist()))}
        self.n_moves = len(src)
        return src, tgt

    # ------------------------------------------------------------------ on disk
    def save(self, path) -> None:
        """Write the table to ``path`` (``.npz``), with the roadmap it is for (vertex positions and directed
        moves), which ``load`` checks."""
        data = {"radius": self.radius, "velocity": np.nan if self.velocity is None else self.velocity,
                "vertices": self._V, "src": self._src, "tgt": self._tgt, "build_time": self.build_time}
        edges = {"_move_departures": self._move_edges, "_wait_departures": self._wait_edges}
        for name in self._SEGMENTS:
            part = getattr(self, name)
            if part is None:
                continue
            data[f"{name}.ptr"] = part.ptr
            # exact rows usually list the same edges as the plain rows: their ids are then not written twice
            shared = name in edges and part.arrays[0] is edges[name].arrays[0]
            data[f"{name}.shared"] = shared
            for k, array in enumerate(part.arrays):
                if not (shared and k < 2):
                    data[f"{name}.{k}"] = array
        np.savez(path, **data)

    @classmethod
    def load(cls, path, backend) -> "DiskCollisionTable":
        """The table saved at ``path``, for ``backend``'s roadmap. Raises ``ValueError`` if it was built
        for another roadmap (different vertices or edges)."""
        with np.load(path, allow_pickle=False) as data:
            table = cls.__new__(cls)
            table.radius = float(data["radius"])
            table.velocity = None if np.isnan(data["velocity"]) else float(data["velocity"])
            table.build_time = float(data["build_time"])
            table._V = backend.vertex_positions
            src, tgt = table._bind_moves(backend)
            same = (data["vertices"].shape == table._V.shape and np.array_equal(data["vertices"], table._V)
                    and np.array_equal(data["src"], src) and np.array_equal(data["tgt"], tgt))
            if not same:
                raise ValueError(f"{path}: this collision table was built for another roadmap "
                                 f"({data['vertices'].shape[0]} vertices, {len(data['src'])} moves; the roadmap has "
                                 f"{len(table._V)} and {len(src)}, or they differ)")
            edges = {"_move_departures": "_move_edges", "_wait_departures": "_wait_edges"}
            for name in cls._SEGMENTS:
                if f"{name}.ptr" not in data:
                    setattr(table, name, None)
                    continue
                arrays, k = [], 0
                if bool(data[f"{name}.shared"]):
                    arrays, k = list(getattr(table, edges[name]).arrays[:2]), 2
                while f"{name}.{k}" in data:
                    arrays.append(data[f"{name}.{k}"])
                    k += 1
                part = _Segments([], *arrays)
                part.ptr = data[f"{name}.ptr"]
                setattr(table, name, part)
        return table

    @property
    def exact(self) -> bool:
        return self._move_departures is not None

    def add_departures(self):
        """Work out the exact departure rows (``exact``), from the edges each move and wait covers: an edge
        farther than ``radius`` from a move cannot hold a disc that meets it."""
        if self.exact:
            return
        started = time.perf_counter()
        V, v = self._V, self.velocity

        def kept(rows, lo, hi, hit):
            if hit.all():                                # (the usual case) the same edges: their ids are shared
                return _Segments(np.diff(rows.ptr), rows.arrays[0], rows.arrays[1], lo, hi)
            owner = rows.owners()[hit]
            return _Segments(np.bincount(owner, minlength=len(rows.ptr) - 1), rows.arrays[0][hit],
                             rows.arrays[1][hit], lo[hit], hi[hit])

        rows = self._move_edges
        owner = rows.owners()
        self._move_departures = kept(rows, *departure_rows(V, v, self.radius, rows.arrays[0], rows.arrays[1],
                                                           V[self._src[owner]], V[self._tgt[owner]], v))
        rows = self._wait_edges
        self._wait_departures = kept(rows, *departure_rows(V, v, self.radius, rows.arrays[0], rows.arrays[1],
                                                           point=V[rows.owners()]))
        self.build_time += time.perf_counter() - started

    def move(self, src: int, tgt: int):
        i = self._move_index.get((src, tgt))
        return None if i is None else (self._move_vertices.get(i), self._move_edges.get(i))

    def wait(self, v: int):
        return self._wait_vertices.get(v)[0], self._wait_edges.get(v)

    def move_departures(self, src: int, tgt: int):
        i = self._move_index.get((src, tgt))
        return None if i is None or not self.exact else self._move_departures.get(i)

    def wait_departures(self, v: int):
        return self._wait_departures.get(v) if self.exact else None

    def _parts(self):
        return [p for p in (self._move_vertices, self._move_edges, self._wait_vertices, self._wait_edges,
                            self._move_departures, self._wait_departures) if p is not None]

    @property
    def n_rows(self) -> int:
        return sum(len(p) for p in self._parts())

    @property
    def nbytes(self) -> int:
        arrays = {id(a): a for p in self._parts() for a in (p.ptr, *p.arrays)}      # (shared arrays count once)
        return sum(a.nbytes for a in arrays.values())

    def __repr__(self):
        return (f"DiskCollisionTable(radius={self.radius}, velocity={self.velocity}, moves={self.n_moves}, "
                f"vertices={len(self._V)}, rows={self.n_rows}{', exact' if self.exact else ''})")
