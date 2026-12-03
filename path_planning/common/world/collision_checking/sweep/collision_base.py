"""``CollisionBase``: the base class of the roadmap sweep backends (``ShapelyCollision``, ``CGALCollision``).
The class to use is ``collision_sweep.CollisionSweep``, which picks one of them as its parent.

It binds the roadmap (``set_graph``) and provides the two queries, ``overlapping_interval_paths`` and
``agent_conflicts``, for ball agents (discs in 2D, spheres in 3D). A backend only builds a spatial index and
supplies candidate queries; the exact distance test, timing and assembly are in ``disc_sweep``.
"""
from __future__ import annotations

import numpy as np

from path_planning.common.world.collision_checking.sweep.disc_sweep import (
    fold_directed_edges, sweep_paths, disc_agent_conflicts, as_path_list, per_agent)
from path_planning.common.world.collision_checking.sweep.polytope_sweep import (
    body_agent_conflicts, make_body, shape_list)


class CollisionBase:
    """Ball sweeps against a roadmap. Vertex ids in the results are the map's node indices; edge keys are
    directed ``(src, tgt)`` node-index pairs, in the directions the roadmap allows (``EdgeDir``).

    A subclass sets ``dims`` and implements ``_build_index`` and the candidate queries
    ``_vertex_candidates(a, b, r)`` / ``_edge_candidates(a, b, r)``, which return ``(row, element)`` index
    arrays: a superset of the elements within ``r[row]`` of segment ``a[row] -> b[row]``."""

    dims = (2, 3)                        # supported roadmap dimensions

    def __init__(self):
        self.reset()

    def reset(self):
        self.vertex_positions = None
        self.edge_dir = b""              # one EdgeDir byte per canonical edge
        self.edge_src_array = None       # canonical (undirected) edge endpoints, lo < hi
        self.edge_tgt_array = None
        self.edge_src_positions = None
        self.edge_tgt_positions = None
        self._disk_tables = {}           # (sweep radius, velocity) -> DiskCollisionTable
        self._vertex_index = None        # vertex position -> index, once a table needs it

    def set_graph(self, vertices, edges):
        """Bind the roadmap and build the spatial index. ``vertices``: ``(N, D)`` node positions in roadmap
        index order; ``edges``: the directed ``(src, tgt)`` pairs of ``graph_map.edges``, folded to one
        entry per undirected edge with its ``EdgeDir``. No self-loops: standing at a vertex is a vertex hit."""
        self.reset()
        vertices = np.asarray(vertices, dtype=float)
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if vertices.ndim != 2 or len(vertices) == 0:
            raise ValueError("set_graph: vertices must be a non-empty (N, D) array; generate the nodes first")
        if len(edges) == 0:
            raise ValueError("set_graph: edges cannot be empty; generate the roadmap first")
        if vertices.shape[1] not in self.dims:
            raise ValueError(f"{type(self).__name__} supports {' and '.join(f'{d}D' for d in self.dims)} only "
                             f"(got dim={vertices.shape[1]})")
        if edges.min() < 0 or edges.max() >= len(vertices):
            raise IndexError(f"set_graph: edge index out of range [0, {len(vertices)})")
        self.vertex_positions = vertices
        lo, hi, dirs = fold_directed_edges(edges)
        self.edge_src_array, self.edge_tgt_array = lo, hi
        self.edge_dir = dirs.astype(np.uint8).tobytes()
        self.edge_src_positions = np.ascontiguousarray(vertices[lo])
        self.edge_tgt_positions = np.ascontiguousarray(vertices[hi])
        self._build_index()

    def _build_index(self):
        raise NotImplementedError

    def _vertex_candidates(self, a, b, r):
        raise NotImplementedError

    def _edge_candidates(self, a, b, r):
        raise NotImplementedError

    def overlapping_interval_paths(self, paths, radius, velocity=None, t0=0.0, turning_speed=None, goal_hold=0.0,
                                   as_arrays: bool = True) -> list:
        """When each ball agent covers each roadmap element along its path. One entry per path:
        ``((vertex, t1, t2), (src, tgt, t1, t2))`` arrays, one row per window, sorted by element then time,
        absolute times, windows merged. ``as_arrays=False``: ``({vertex: [(t1, t2), ...]},
        {(src, tgt): [(t1, t2), ...]})`` dicts instead (slower for large batches).

        ``paths``: one ``(P, D)`` path, ``(A, P, D)`` paths or a list of paths. The other arguments are one
        value or one per path:

        - ``radius``: the sweep radius (e.g. ``r_i + r_j`` to keep agent ``j`` clear of agent ``i``).
        - ``velocity``: speed; ``None`` means every segment takes 1 time unit.
        - ``t0``: start time.
        - ``turning_speed`` (rad/s): wait ``angle / turning_speed`` at each waypoint (``None``, ``inf``
          or 0: no wait).
        - ``goal_hold``: time spent at the last waypoint (``inf``: forever).

        An element is covered while strictly within the radius; zero-duration contacts are left out."""
        return sweep_paths(self, paths, radius, velocity, t0, turning_speed, goal_hold, as_arrays)

    # ------------------------------------------------------------------ preprocessed disc tables
    @staticmethod
    def _disk_key(radius, velocity):
        return (round(float(radius), 12), None if not velocity else round(float(velocity), 12))

    def preprocess_disk_collision(self, radius, velocity=None, chunk: int = 20000, exact: bool = False):
        """Sweep the whole roadmap once for equal discs, as CPLP preprocesses its graph: a
        ``DiskCollisionTable`` (see there) of what a disc covers, and when, along every directed roadmap edge
        and while waiting at every vertex. ``disc_sweep_one`` then reads those moves and waits from it.

        - ``radius``: the sweep radius, as in ``sweep_paths`` (``2 r`` for discs of radius ``r``).
        - ``velocity``: the discs' speed (None: every move takes 1 time unit).
        - ``chunk``: paths swept per batch (bounds the memory of the build).
        - ``exact``: also CPLP's pairwise intervals (``disc_departures`` reads them): for every move and
          wait, the directed edges another such disc must not start along, and exactly when. The plain
          rows say when an edge is covered at all, wherever the other disc is on it.

        Tables are kept per ``(radius, velocity)`` (see ``disk_table``) until the roadmap is rebound."""
        from path_planning.common.world.collision_checking.sweep.disk_table import DiskCollisionTable

        if self.vertex_positions is None:
            raise ValueError("preprocess_disk_collision: bind the roadmap first (set_graph)")
        key = self._disk_key(radius, velocity)
        table = self._disk_tables.get(key)
        if table is None:
            self._index_vertices()
            table = self._disk_tables[key] = DiskCollisionTable(self, key[0], key[1], chunk)
        if exact:
            table.add_departures()
        return table

    def _index_vertices(self):
        if self._vertex_index is None:
            self._vertex_index = {tuple(p): i for i, p in enumerate(self.vertex_positions.tolist())}

    def save_disk_collision(self, path, radius, velocity=None) -> None:
        """Write the table built for this sweep radius and speed to ``path`` (``.npz``)."""
        table = self.disk_table(radius, velocity)
        if table is None:
            raise ValueError(f"save_disk_collision: no table for radius {radius}, velocity {velocity}: "
                             "preprocess_disk_collision first")
        table.save(path)

    def load_disk_collision(self, path):
        """Take the table saved at ``path`` (``DiskCollisionTable.save``) instead of building it; it must be
        for the bound roadmap (``ValueError`` otherwise). Returns it."""
        from path_planning.common.world.collision_checking.sweep.disk_table import DiskCollisionTable

        if self.vertex_positions is None:
            raise ValueError("load_disk_collision: bind the roadmap first (set_graph)")
        table = DiskCollisionTable.load(path, self)
        self._index_vertices()
        self._disk_tables[self._disk_key(table.radius, table.velocity)] = table
        return table

    @property
    def has_disk_tables(self) -> bool:
        return bool(self._disk_tables)

    def disk_table(self, radius, velocity=None):
        """The table ``preprocess_disk_collision`` built for this sweep radius and speed, or None."""
        return self._disk_tables.get(self._disk_key(radius, velocity)) if self._disk_tables else None

    def _vertex_at(self, point):
        """The index of the vertex at ``point`` (None: not a vertex); needs a table."""
        return self._vertex_index.get(tuple(point.tolist() if isinstance(point, np.ndarray) else point))

    def disk_lookup(self, path, radius, velocity=None, t0=0.0, hold=0.0):
        """``sweep_paths`` of one disc ``path`` from a preprocessed table, or None when it has to be swept:
        no table for this radius and speed, or ``path`` is neither one roadmap move (without a hold) nor a
        wait at a vertex. The same rows as the sweep (with ``t0`` other than 0, to float rounding)."""
        table = self.disk_table(radius, velocity)
        if table is None:
            return None
        a = self._vertex_at(path[0])
        if a is None:
            return None
        if len(path) == 1:
            if not hold > 0:
                return None
            vid, (src, tgt) = table.wait(a)
            v0, e0 = np.full(len(vid), float(t0)), np.full(len(src), float(t0))
            return (vid, v0, v0 + hold), (src, tgt, e0, e0 + hold)
        if len(path) != 2 or hold:
            return None
        b = self._vertex_at(path[1])
        rows = None if b is None or b == a else table.move(a, b)
        if rows is None or not t0:
            return rows
        (vid, t1, t2), (src, tgt, e1, e2) = rows
        return (vid, t1 + t0, t2 + t0), (src, tgt, e1 + t0, e2 + t0)

    def disc_sweep_one(self, path, radius, velocity=None, t0=0.0, hold=0.0):
        """``sweep_paths`` of one disc ``path``: looked up when a preprocessed table has it, else swept."""
        return self.disk_lookup(path, radius, velocity, t0, hold) or \
            sweep_paths(self, [path], radius, velocity, t0, None, hold)[0]

    def disc_departures(self, path, radius, velocity=None, agent_velocity=None, edges=None):
        """Exactly when another disc must not start along the roadmap's edges because of a disc moving
        along ``path`` (two points, from t = 0 at ``velocity``) or standing at it (one point):
        ``(src, tgt, lo, hi)`` vertex-index arrays, one row per directed edge that can be in conflict.

        - ``radius``: the two discs' radii (and clearances) added up.
        - ``agent_velocity``: the starting disc's speed (None: 1 time unit per edge), as ``velocity``.
        - A move: a start at an offset in ``(lo, hi)`` after the move's start brings the two within
          ``radius`` while both are under way. A wait over ``[t1, t2]``: a start in ``(t1 + lo, t2 + hi)``.
        - ``edges``: ``(src, tgt)``, the edges ``path`` covers, when its sweep is already at hand.

        Read from an ``exact`` table of ``preprocess_disk_collision`` when it has the move or wait (same
        radius, both at its speed); otherwise worked out from the edges the disc covers."""
        from path_planning.common.world.collision_checking.sweep.disk_table import departure_rows

        points = np.asarray(path, dtype=float)
        wait = len(points) == 1
        if len(points) not in (1, 2) or (not wait and np.array_equal(points[0], points[1])):
            raise ValueError("disc_departures: one move (two different points) or one wait (one point)")
        velocity, agent_velocity = velocity or None, agent_velocity or None
        table = self.disk_table(radius, velocity) if velocity == agent_velocity else None
        if table is not None and table.exact:
            index = [self._vertex_at(p) for p in points]
            rows = None if None in index else (table.wait_departures(index[0]) if wait else
                                                table.move_departures(*index))
            if rows is not None:
                return rows
        if edges is None:
            edges = self.disc_sweep_one(points, radius, velocity, hold=float("inf") if wait else 0.0)[1]
        src, tgt = edges[0], edges[1]
        V, n = self.vertex_positions, len(src)
        if wait:
            lo, hi, hit = departure_rows(V, agent_velocity, radius, src, tgt, point=np.repeat(points, n, axis=0))
        else:
            lo, hi, hit = departure_rows(V, agent_velocity, radius, src, tgt, np.repeat(points[:1], n, axis=0),
                                         np.repeat(points[1:], n, axis=0), velocity)
        return src[hit], tgt[hit], lo[hit], hi[hit]

    #: Penetration two polytope bodies need to collide, so that tangential contact and float noise are not
    #: collisions.
    STRICT_EPS = 1e-9

    @classmethod
    def agent_conflicts(cls, paths, shapes, velocity=None, t0=0.0, turning_speed=None, goal_hold=0.0,
                        heading=None, pairs=None, first_only: bool = False, as_arrays: bool = False,
                        clearance=0.0):
        """When two agents' bodies overlap: ``{(i, j): [(t1, t2), ...]}`` with ``i < j``. ``first_only``:
        ``{(i, j): first contact time}``. ``as_arrays``: ``(i, j, t1, t2)`` arrays. ``pairs``: only check
        these agent pairs. No roadmap is needed; the dimension comes from the paths.

        ``shapes``: one or one per path, each a radius (disc / sphere) or a ``Shape`` (polygon / polyhedron).
        ``heading``: one fixed attitude, or one per path (None: a move faces along itself).
        ``clearance`` (one value or one per path): a buffer that expands each body radially; two agents
        collide when closer than the sum of theirs. The other inputs as in
        ``overlapping_interval_paths``; an agent exists from ``t0`` until it arrives, then for
        ``goal_hold``. All balls without a heading: the closed-form disc test (``disc_sweep``); otherwise
        the exact convex-piece test (``polytope_sweep``)."""
        paths = as_path_list(paths)
        if paths and heading is None:
            dim = np.asarray(paths[0]).shape[-1]
            ball_r = [make_body(s, dim).ball_r for s in shape_list(shapes, len(paths), dim)]
            if all(r > 0 for r in ball_r):
                reach = [r + float(c) for r, c in zip(ball_r, per_agent(clearance, len(paths)))]
                return disc_agent_conflicts(paths, reach, velocity, t0, turning_speed, goal_hold, pairs,
                                            first_only, as_arrays)
        return body_agent_conflicts(paths, shapes, velocity, t0, turning_speed, goal_hold, heading, pairs,
                                    first_only, as_arrays, cls.STRICT_EPS, clearance)
