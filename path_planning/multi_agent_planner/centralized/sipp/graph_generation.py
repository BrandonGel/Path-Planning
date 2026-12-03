"""SIPP's safe-interval tables: when one kind of agent may be at each roadmap vertex and on each edge,
given the timed paths of everything else (dynamic obstacles and the agents planned before it)."""
import bisect
import math
import weakref

import numpy as np
from numba import njit

from path_planning.agent import Agent
from path_planning.common.environment.map.graph_sampler import GraphSampler
from path_planning.multi_agent_planner.centralized.cbs.data_types import _heading_of, _make_ori, _ori_between
from path_planning.common.world.collision_checking.sweep.disk_table import edge_durations
from path_planning.multi_agent_planner.sweep_cache import shared_sweep_cache

# graph_map -> (roadmap signature, vertex keys, directed edge keys, position -> vertex id, edge key -> edge id)
_LAYOUT = weakref.WeakKeyDictionary()
_STATIC = weakref.WeakKeyDictionary()     # graph_map -> (roadmap signature, its move lists and edge ids)
_POINT = Agent.disc(1e-9)                 # the body of a point obstacle (covered by the agent's reach)


@njit(cache=True)
def _windows(slots, lo_off, hi_off, ptr, ids, t1, t2):
    """The windows of pieces ``k``: row ``slots[k]`` of ``(ptr, ids, t1, t2)`` (a sweep's covered ids and
    times), started at ``lo_off[k]`` / ``hi_off[k]``. ``(ids, lo, hi)``."""
    total = 0
    for k in range(slots.shape[0]):
        total += ptr[slots[k] + 1] - ptr[slots[k]]
    out, lo, hi = np.empty(total, np.int64), np.empty(total), np.empty(total)
    w = 0
    for k in range(slots.shape[0]):
        for j in range(ptr[slots[k]], ptr[slots[k] + 1]):
            out[w], lo[w], hi[w] = ids[j], lo_off[k] + t1[j], hi_off[k] + t2[j]
            w += 1
    return out, lo, hi


@njit(cache=True)
def _group_windows(ids, lo, hi, n):
    """Windows ``[lo, hi]`` grouped by id (``0 .. n-1``) and ordered by start inside each group:
    ``(ptr, lo, hi)``, group ``i`` being ``ptr[i]:ptr[i + 1]``."""
    m = ids.shape[0]
    ptr = np.zeros(n + 1, np.int64)
    for k in range(m):
        ptr[ids[k] + 1] += 1
    for i in range(n):
        ptr[i + 1] += ptr[i]
    fill = ptr[:n].copy()
    slo, shi = np.empty(m), np.empty(m)
    for k in range(m):
        i = ids[k]
        j = fill[i]
        fill[i] = j + 1
        first = ptr[i]
        while j > first and slo[j - 1] > lo[k]:
            slo[j], shi[j] = slo[j - 1], shi[j - 1]
            j -= 1
        slo[j], shi[j] = lo[k], hi[k]
    return ptr, slo, shi


@njit(cache=True)
def _pad(ptr, lo, hi, rows):
    """The lists ``ptr[i]:ptr[i + 1]`` as the first rows of two arrays of ``rows`` rows (at least 4
    columns), and their lengths."""
    n = ptr.shape[0] - 1
    cols = 4
    for i in range(n):
        cols = max(cols, ptr[i + 1] - ptr[i])
    out_lo, out_hi = np.zeros((rows, cols)), np.zeros((rows, cols))
    count = np.zeros(rows, np.int64)
    for i in range(n):
        a = ptr[i]
        count[i] = ptr[i + 1] - a
        for j in range(count[i]):
            out_lo[i, j], out_hi[i, j] = lo[a + j], hi[a + j]
    return out_lo, out_hi, count


@njit(cache=True)
def _unsafe_table(slots, lo_off, hi_off, s_ptr, s_ids, s_t1, s_t2, n):
    """What ``UnsafeIntervalList.add`` leaves on ``n`` empty edge records after every window of the pieces
    (see ``_windows``): per edge the union of its closed windows (touching ones merged), in order.
    ``(ptr, starts, ends)``, edge ``e`` being ``ptr[e]:ptr[e + 1]``."""
    ids, lo, hi = _windows(slots, lo_off, hi_off, s_ptr, s_ids, s_t1, s_t2)
    ptr, slo, shi = _group_windows(ids, np.minimum(lo, hi), np.maximum(lo, hi), n)
    out_ptr = np.zeros(n + 1, np.int64)
    out_lo, out_hi = np.empty(ids.shape[0]), np.empty(ids.shape[0])
    w = 0
    for e in range(n):
        a, b = ptr[e], ptr[e + 1]
        if a < b:
            start, end = slo[a], shi[a]
            for k in range(a + 1, b):
                if slo[k] <= end:
                    if shi[k] > end:
                        end = shi[k]
                else:
                    out_lo[w], out_hi[w] = start, end
                    w += 1
                    start, end = slo[k], shi[k]
            out_lo[w], out_hi[w] = start, end
            w += 1
        out_ptr[e + 1] = w
    return out_ptr, out_lo[:w], out_hi[:w]


@njit(cache=True)
def _safe_table(slots, lo_off, hi_off, s_ptr, s_ids, s_t1, s_t2, n):
    """What ``SippNode.split_interval`` leaves on ``n`` fresh vertices after every blocked window of the
    pieces (see ``_windows``): per vertex what remains of ``(0, inf)`` outside the windows (each widened
    by 1e-10), less the remnants of 1e-6 or shorter. ``(ptr, starts, ends)``, vertex ``v`` being
    ``ptr[v]:ptr[v + 1]``."""
    ids, lo, hi = _windows(slots, lo_off, hi_off, s_ptr, s_ids, s_t1, s_t2)
    ptr, slo, shi = _group_windows(ids, lo - 1e-10, hi + 1e-10, n)
    out_ptr = np.zeros(n + 1, np.int64)
    out_lo, out_hi = np.empty(ids.shape[0] + n), np.empty(ids.shape[0] + n)
    w = 0
    for v in range(n):
        start = 0.0                                   # where the safe time not yet blocked begins
        for k in range(ptr[v], ptr[v + 1]):
            if shi[k] <= start:
                continue
            if slo[k] - start > 1e-6:
                out_lo[w], out_hi[w] = start, slo[k]
                w += 1
            start = shi[k]
        if start < np.inf:
            out_lo[w], out_hi[w] = start, np.inf
            w += 1
        out_ptr[v + 1] = w
    return out_ptr, out_lo[:w], out_hi[:w]


class State(object):
    def __init__(self, position=(-1,-1), t=0, interval=(0,float('inf'))):
        self.position = tuple(position)
        self.time = t
        self.interval = interval # safe interval (start_time, end_time)
    
    def __eq__(self, other):
        return self.position == other.position and self.time == other.time and self.interval == other.interval
    def __hash__(self):
        return hash((self.position, self.time, self.interval))
    def __str__(self):
        return str((self.position, self.time, self.interval))
    def __repr__(self):
        return str((self.position, self.time, self.interval))

class SippNode(object):
    def __init__(self):
        self.interval_list = [(0, float('inf'))]

    # Split the safety interval with the agent depature time, and agent arrival time
    def split_interval(self, t1, t2, t_buffer=1e-10):
        """
        Function to generate safe-intervals
        """
        interval_list = []
        # Apply buffer to the blocked window to ensure safety margins
        b_start = t1 - t_buffer
        b_end = t2 + t_buffer

        for s_start, s_end in self.interval_list:
            # The blocked window misses this interval (entirely after or before it)
            if b_start >= s_end or b_end <= s_start:
                if s_end - s_start > 1e-6:
                    interval_list.append((s_start, s_end))

            # Overlap occurs: keep the left and right remnants (slivers of 1e-6 or less go)
            else:
                if b_start - s_start > 1e-6:
                    interval_list.append((s_start, b_start))
                if s_end - b_end > 1e-6:
                    interval_list.append((b_end, s_end))
        interval_list.sort()
        self.interval_list = interval_list

# Used for only when the agent is moving on an edge and not on a vertex
class UnsafeIntervalList(object):
    """Sorted list of pairwise-disjoint closed unsafe intervals.

    Stored as two parallel lists (`starts`, `ends`) so bisect can locate the
    overlap range in O(log n). Intervals are treated as closed, so touching
    intervals ([1,2] and [2,3]) are merged as well. Insertion finds the run of
    existing intervals overlapping [t1, t2], collapses it into one merged
    interval, and splices it in place. Iteration yields (t1, t2) tuples in
    ascending order.
    """

    __slots__ = ("starts", "ends")

    def __init__(self):
        # Lists are allocated on first add(): most records never receive an interval.
        self.starts = None
        self.ends = None

    def __len__(self):
        return 0 if self.starts is None else len(self.starts)

    def __bool__(self):
        return bool(self.starts)

    def __iter__(self):
        return iter(()) if self.starts is None else iter(zip(self.starts, self.ends))

    def __repr__(self):
        return f"UnsafeIntervalList({list(self)})"

    def _overlap_range(self, t1, t2):
        """Index range [lo, hi) of stored intervals overlapping the closed window [t1, t2]."""
        lo = bisect.bisect_left(self.ends, t1)     # first interval with end >= t1
        hi = bisect.bisect_right(self.starts, t2)  # first interval with start > t2
        return lo, hi

    def add(self, t1, t2):
        """Insert [t1, t2], merging with every existing interval it overlaps."""
        if t2 < t1:
            t1, t2 = t2, t1
        if self.starts is None:
            self.starts, self.ends = [t1], [t2]
            return (t1, t2)
        lo, hi = self._overlap_range(t1, t2)
        if lo < hi:
            if self.starts[lo] < t1:
                t1 = self.starts[lo]
            if self.ends[hi - 1] > t2:
                t2 = self.ends[hi - 1]
        self.starts[lo:hi] = [t1]
        self.ends[lo:hi] = [t2]
        return (t1, t2)

    def overlapping(self, t1, t2):
        """Stored intervals overlapping the closed window [t1, t2], in order."""
        if self.starts is None:
            return []
        lo, hi = self._overlap_range(t1, t2)
        return list(zip(self.starts[lo:hi], self.ends[lo:hi]))

    def intersects(self, t1, t2):
        if self.starts is None:
            return False
        lo = bisect.bisect_left(self.ends, t1)
        return lo < len(self.starts) and self.starts[lo] <= t2


class SippEdge(UnsafeIntervalList):
    """Edge record for the SIPP graph: a merged, sorted list of unsafe intervals.

    Subclasses UnsafeIntervalList directly (no wrapper object): a search makes one per edge it reads, so
    construction cost matters.
    """

    __slots__ = ()

    def add_unsafe_interval(self, t1, t2):
        self.add(t1, t2)

    def get_unsafe_intervals(self, t1, t2):
        return self.overlapping(t1, t2)

    def is_in_unsafe_interval(self, t1, t2):
        return self.intersects(t1, t2)


def cached_collision_sweep(graph_map, p1, p2, v, r):
    """``graph_map.get_collision_sweep(p1, p2, v, r, use_interval=True, get_time_interval=True)``, memoized:
    ``(vertex -> (t_start, t_end), (u, v) edge -> (t_start, t_end))`` for a disk of radius ``r`` moving
    ``p1 -> p2`` at speed ``v``, times relative to the start of that move. The memo is the planners'
    ``shared_sweep_cache(graph_map)``, so it survives across SippGraph instances (NeuralATTF builds one per
    low-level call) and is renewed when the map's sweep is rebound. The returned dicts are shared: do not
    modify them."""
    return shared_sweep_cache(graph_map).get_or_compute(
        (p1, p2, v, r), lambda: graph_map.get_collision_sweep(p1, p2, v, r, use_interval=True, get_time_interval=True))


class _Rows(object):
    """Rows of ``(id, t1, t2)`` triples back to back in arrays that grow: row ``i`` is ``ptr[i]:ptr[i + 1]``."""

    def __init__(self):
        self.count = 0
        self.ptr = np.zeros(64, np.int64)
        self.ids, self.t1, self.t2 = np.zeros(1024, np.int64), np.zeros(1024), np.zeros(1024)

    @staticmethod
    def _room(array, size):
        if size <= array.shape[0]:
            return array
        grown = np.zeros(max(size, 2 * array.shape[0]), array.dtype)
        grown[:array.shape[0]] = array
        return grown

    def add(self, ids, t1, t2):
        a = int(self.ptr[self.count])
        b = a + len(ids)
        self.ptr = self._room(self.ptr, self.count + 2)
        self.ids, self.t1, self.t2 = self._room(self.ids, b), self._room(self.t1, b), self._room(self.t2, b)
        self.ids[a:b], self.t1[a:b], self.t2[a:b] = ids, t1, t2
        self.count += 1
        self.ptr[self.count] = b


class _SweepRows(object):
    """What every sweep asked for so far covers, as rows of ids for ``_safe_table`` / ``_unsafe_table``:
    ``slot[key]`` is a sweep's row in ``vertices`` and ``edges``; ``positions[row]`` its vertex positions."""

    def __init__(self):
        self.slot, self.positions = {}, []
        self.vertices, self.edges = _Rows(), _Rows()


class _Table(dict):
    """``{position: SippNode, (p, q): SippEdge}`` over every vertex and directed edge of the roadmap. A
    record is made when it is first asked for (KeyError for any other key): a search reads a small part of
    the table, and making every record costs more than blocking the table does.

    ``nodes[vertex id]`` / ``edges[edge id]`` are the records made so far (None: not yet). ``built``: the
    table a new record starts from, ``(vertex ptr, starts, ends, edge ptr, starts, ends)`` as
    ``_safe_table`` / ``_unsafe_table`` give them (None: every vertex safe for good, every edge clear)."""

    def __init__(self, vertex_ids, edge_ids, vertex_count):
        super().__init__()
        self.vertex_ids, self.edge_ids = vertex_ids, edge_ids
        self.nodes, self.edges = [None] * vertex_count, [None] * len(edge_ids)
        self.built = None
        self._lists = None                   # ``built`` as lists, once a record is made from it

    def __missing__(self, key):
        lists = self._lists
        if lists is None and self.built is not None:
            lists = self._lists = [array.tolist() for array in self.built]
        k = self.vertex_ids.get(key)
        if k is not None:
            record = self.nodes[k] = SippNode()
            if lists is not None:
                a, b = lists[0][k], lists[0][k + 1]
                record.interval_list = list(zip(lists[1][a:b], lists[2][a:b]))
                if a < b and lists[1][a] == 0.0:             # (the untouched start of time stays the int 0)
                    record.interval_list[0] = (0, lists[2][a])
        else:
            k = self.edge_ids[key]
            record = self.edges[k] = SippEdge()
            if lists is not None and lists[3][k] < lists[3][k + 1]:
                a, b = lists[3][k], lists[3][k + 1]
                record.starts, record.ends = lists[4][a:b], lists[5][a:b]
        self[key] = record
        return record

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return key in self.vertex_ids or key in self.edge_ids

    def _all(self):
        """Every record, in the roadmap's order (vertices, then edges)."""
        if dict.__len__(self) < len(self.vertex_ids) + len(self.edge_ids):
            records = {key: self[key] for key in (*self.vertex_ids, *self.edge_ids)}
            super().clear()
            super().update(records)
        return self

    def __iter__(self):
        return dict.__iter__(self._all())

    def __len__(self):
        return dict.__len__(self._all())

    def keys(self):
        return dict.keys(self._all())

    def values(self):
        return dict.values(self._all())

    def items(self):
        return dict.items(self._all())


class SippGraph(object):
    """The safe intervals of every vertex and the unsafe intervals of every directed edge, for agents with
    the body ``agent`` (an ``Agent``; None: point particles), given the timed paths of other bodies.

    - ``dynamic_obstacles``: ``{name: schedule}``, a schedule being ``[{t, x, y[, z][, yaw[, pitch]]}, ...]``
      (a plain list: an obstacle with the same body as ``agent``) or ``{"agent": Agent, "schedule": [...]}``
      (its own body). A waiting obstacle that is not a ball keeps the heading of its last move unless the
      entry gives ``yaw``; before its first move it faces 0 (``(0, 0)`` in 3D) unless given.
    - ``obstacle_horizon``: how long an obstacle's last point blocks its footprint: one value for all or
      ``{name: horizon}``; None or <= 0 means forever (names missing from the dict also rest forever).

    Bodies use the map's exact sweeps (``GraphSampler.sweep_paths``): an obstacle's body grown by this
    table's agent's bounding radius, or, when both are polygons / polyhedra without clearance, the exact
    Minkowski rule (a moving agent facing along its edge). At a vertex an agent that is not a ball is
    taken as its bounding ball (``sipp_graph[position]``, a superset); with ``exact_vertices``,
    ``vertex_node(position, ori)``
    gives the exact safe intervals for it standing there with heading ``ori`` (degrees; ``(yaw, pitch)`` in
    3D), worked out on demand from the obstacles that block the bounding ball there. Point particles keep
    the unit-step rules: a vertex is taken for one step, and swaps along an edge are checked against the
    obstacles' states.

    ``exact_edges`` (a disc agent): an edge's record holds the starts along it that are ruled out, not
    when the edge is covered. Against a disc obstacle these are exact (CPLP's pairwise intervals,
    ``CollisionBase.disc_departures``): the starts at which the two discs, each where it really is along its
    own move, would come within reach. Without it an edge is closed to the agent for as long as the
    obstacle is near any part of it. Against other bodies the covered window is used as before.
    """

    def __init__(self, graph_map: GraphSampler, dynamic_obstacles: dict | None = None, agent: Agent | None = None,
                 obstacle_horizon: float | dict | None = None, exact_vertices: bool = False,
                 exact_edges: bool = False):
        self.graph_map = graph_map
        self.agent = agent
        if isinstance(obstacle_horizon, dict):
            self.obstacle_horizon = float('inf')
            self.obstacle_horizons = {name: self._norm_horizon(h) for name, h in obstacle_horizon.items()}
        else:
            self.obstacle_horizon = self._norm_horizon(obstacle_horizon)
            self.obstacle_horizons = {}
        self.dynamic_obstacles = dynamic_obstacles or {}
        bodies = [self._obstacle(spec)[0] for spec in self.dynamic_obstacles.values()]
        # Point rules only when nothing has a body; otherwise every element is swept.
        self.points = agent is None and all(b is None for b in bodies)
        if not self.points:
            self.graph_map.set_collision_sweep()
        if agent is not None and not agent.is_ball and not agent.clearance:
            self._rule = "minkowski"
        else:
            self._rule = "radius"
        self._cache = shared_sweep_cache(graph_map, "sipp")
        # Edge records as the starts ruled out (see the class docstring) instead of when the edge is covered.
        self.exact_edges = bool(exact_edges)
        if self.exact_edges and (agent is None or not agent.is_ball):
            raise ValueError("SippGraph: exact_edges is for a disc agent (a ball body)")
        # Vertices per heading (vertex_node) for a body that is not a ball, unless switched off.
        self.oriented = exact_vertices and agent is not None and not agent.is_ball
        if self.oriented:
            self._standing = agent.replace(max_speed=None, max_rotation=None)
        self.reset_graph()

    # ------------------------------------------------------------------ the table
    def init_graph(self):
        """A fresh table: a record per vertex and per directed edge (both ways of every roadmap edge), keyed
        by position / end positions and made when first read (``_Table``); the key layout is worked out
        once per roadmap."""
        gm = self.graph_map
        sig = gm._roadmap_signature()
        layout = _LAYOUT.get(gm)
        if layout is None or layout[0] != sig:
            nodes = gm.nodes
            vertex_keys = [node.current for node in nodes]
            edge_keys = {}
            for src_idx, tgt_idx in gm.edges:
                src_pos, tgt_pos = nodes[src_idx].current, nodes[tgt_idx].current
                edge_keys.setdefault((src_pos, tgt_pos), None)
                edge_keys.setdefault((tgt_pos, src_pos), None)
            edge_keys = list(edge_keys)
            layout = _LAYOUT[gm] = (sig, vertex_keys, edge_keys, {tuple(p): i for i, p in enumerate(vertex_keys)},
                                    {key: i for i, key in enumerate(edge_keys)})
        _, self._vertex_keys, self._edge_keys, self._vid, self._eid = layout
        self.sipp_graph = _Table(self._vid, self._eid, len(self._vertex_keys))
        # node id -> its SippNode, for the compiled search: the vertices first (id = vertex index; None until
        # the record is made, see ``_node``), per-heading lists after.
        self._nobj = self.sipp_graph.nodes
        self._eobj = self.sipp_graph.edges                   # edge id -> its record (None until made: ``_edge``)

    def _node(self, k):
        """The ``SippNode`` with node id ``k``."""
        node = self._nobj[k]
        return node if node is not None else self.sipp_graph[self._vertex_keys[k]]

    def _edge(self, k):
        """The record of the edge with id ``k``."""
        edge = self._eobj[k]
        return edge if edge is not None else self.sipp_graph[self._edge_keys[k]]

    def reset_graph(self):
        """Back to the dynamic obstacles alone."""
        self.swaps = set()                   # agents without a body: (from, to, t_from, t_to) of every obstacle step
        self._pieces = []                    # (body, path, t0, hold, heading): every blocking piece
        self._blockers = {}                  # position -> indices of the pieces that block it (as a ball)
        self._exact = {}                     # position -> {ori: [SippNode, pieces applied]}
        self._current = {}                   # position -> blockers applied to all its headings
        # For the compiled search (arrays()): what changed since the arrays were last brought up to date.
        self._arr = None
        self._at_speed = {}                  # (body, speed) -> the body with that max_speed
        self._static = None
        self._dirty_nodes, self._dirty_edges, self._dirty_into = set(), set(), set()
        self._nid = {}                       # (position, ori) -> node id of a per-heading interval list
        self.init_graph()
        self._index_schedule_swaps(self.dynamic_obstacles)
        if self.points:
            self._block_points(self.dynamic_obstacles)
        else:
            self._block_all(self._schedule_pieces(self.dynamic_obstacles))

    @staticmethod
    def _norm_horizon(horizon) -> float:
        """``None`` / non-positive -> rest forever (inf); otherwise the horizon in seconds."""
        return float(horizon) if horizon is not None and horizon > 0 else float('inf')

    def _horizon_for(self, dyn_name) -> float:
        """Resting horizon of one dynamic obstacle (per-name override, else the global value)."""
        return self.obstacle_horizons.get(dyn_name, self.obstacle_horizon)

    def _obstacle(self, spec):
        """``(body, schedule)`` of a ``dynamic_obstacles`` entry (a plain schedule has this table's body)."""
        if isinstance(spec, dict):
            return spec.get("agent"), spec["schedule"]
        return self.agent, spec

    @staticmethod
    def _position(entry) -> tuple:
        return (entry["x"], entry["y"]) if "z" not in entry else (entry["x"], entry["y"], entry["z"])

    # ------------------------------------------------------------------ blocking
    def init_intervals(self, dyn_obstacles: dict | None = None):
        """Block the table with timed schedules ``{name: schedule}`` (see the class docstring), piece by
        piece on top of what it holds. (A new table blocks its own obstacles in one pass, ``_block_all``;
        this is the same rule step by step.)

        - The last point blocks its footprint (vertices AND edges) for ``[t, t + horizon]``.
        - A wait (next point at the same position) blocks it for exactly ``[t, next t]``.
        - A move blocks what the body sweeps, at the speed the schedule implies when that differs from the
          body's own (a time-sampled schedule can cover less than a full move per tick).
        """
        self._index_schedule_swaps(dyn_obstacles)
        if self.points:
            self._block_points(dyn_obstacles)
            return
        for body, p, q, heading, speed, t1, t2 in self._schedule_pieces(dyn_obstacles):
            if q is None:
                self._block_wait(body, p, heading, t1, t2)
            else:
                self._block_move(body, p, q, t1, speed)

    def _index_schedule_swaps(self, dyn_obstacles):
        """The obstacles' steps, for the swap check of agents without a body (the only ones that make it)."""
        if self.agent is not None:
            return
        for spec in (dyn_obstacles or {}).values():
            _, schedule = self._obstacle(spec)
            self._index_swaps([State(position=tuple(self._position(entry)), t=entry["t"]) for entry in schedule])

    def _block_points(self, dyn_obstacles):
        """Point particles: each schedule point takes its vertex for one step, the last for the horizon."""
        for name, spec in (dyn_obstacles or {}).items():
            _, schedule = self._obstacle(spec)
            horizon = self._horizon_for(name)
            for i, entry in enumerate(schedule):
                t = max(0.0, float(entry["t"]))
                self.sipp_graph[tuple(self._position(entry))].split_interval(
                    t, t + 1 if i < len(schedule) - 1 else t + horizon, 1)

    def _schedule_pieces(self, dyn_obstacles):
        """The waits and moves of schedules ``{name: schedule}``, in order, as ``(body, p, q, heading, speed,
        t1, t2)``: standing at ``p`` with ``heading`` over ``[t1, t2]`` (``q`` None), or moving ``p -> q``
        at ``speed`` from ``t1`` (``t2 = t1``)."""
        for name, spec in (dyn_obstacles or {}).items():
            body, schedule = self._obstacle(spec)
            horizon = self._horizon_for(name)
            points = [tuple(self._position(entry)) for entry in schedule]
            times = [max(0.0, float(entry["t"])) for entry in schedule]
            if body is None or body.is_ball:                 # (no heading to keep)
                heads = [None] * len(points)
            else:
                heads = self._wait_headings(body, points, [entry.get("yaw") for entry in schedule],
                                            [entry.get("pitch") for entry in schedule])
            last = len(points) - 1
            for i, (p, t) in enumerate(zip(points, times)):
                if i == last:
                    yield body, p, None, heads[i], None, t, t + horizon
                    continue
                q, next_t = points[i + 1], times[i + 1]
                if q == p:
                    if next_t - t > 1e-9:
                        yield body, p, None, heads[i], None, t, next_t
                    continue
                yield body, p, q, None, self._implied_speed(body, p, q, next_t - t), t, t

    def _block_all(self, pieces):
        """Block a fresh table with ``pieces`` (see ``_schedule_pieces``) in one pass: the same table as
        ``_block_wait`` / ``_block_move`` piece by piece, without visiting each covered vertex and edge in
        Python. What each sweep covers is kept as rows of ids (``_SweepRows``) in the sweep cache, so it
        is dropped with the sweeps it was made from."""
        rows = self._cache.get_or_compute(("rows", None if self.agent is None else self.agent.key, self._rule,
                                           self.exact_edges), _SweepRows)
        slot_of, inf = rows.slot, float('inf')
        slots, lo_off, hi_off = [], [], []
        for body, p, q, heading, speed, t1, t2 in pieces:
            wait = q is None
            mover_key = _POINT.key if body is None else body.key
            if wait:
                key = (mover_key, p, None if heading is None else np.asarray(heading, dtype=float).tobytes())
            else:
                key = (mover_key, p, q, speed)
            slot = slot_of.get(key)
            if slot is None:
                vertices, edges = self._sweep(body, [p], inf, heading, None) if wait else self._sweep(body, [p, q], 0.0, None, speed)
                slot = slot_of[key] = len(rows.positions)
                # A wait covers its footprint for as long as it lasts: zero windows, to which the wait's
                # own start and end are added.
                for group, ids, covered, zero in ((rows.vertices, self._vid, vertices, wait),
                                                  (rows.edges, self._eid, edges, wait and not self.exact_edges)):
                    group.add([ids[x] for x, _, _ in covered],
                              [0.0] * len(covered) if zero else [a for _, a, _ in covered],
                              [0.0] * len(covered) if zero else [b for _, _, b in covered])
                rows.positions.append([x for x, _, _ in vertices])
            slots.append(slot)
            lo_off.append(t1)
            hi_off.append(t2)
            if self.oriented and rows.positions[slot]:
                if wait:
                    self._remember_wait(body, p, heading, t1, t2, rows.positions[slot])
                else:
                    self._remember_move(body, p, q, t1, speed, rows.positions[slot])
        if not slots:
            return
        slots = np.array(slots, dtype=np.int64)
        lo_off, hi_off = np.array(lo_off, dtype=np.float64), np.array(hi_off, dtype=np.float64)
        V, E = rows.vertices, rows.edges
        self.sipp_graph.built = (*_safe_table(slots, lo_off, hi_off, V.ptr, V.ids, V.t1, V.t2, len(self._vertex_keys)),
                                 *_unsafe_table(slots, lo_off, hi_off, E.ptr, E.ids, E.t1, E.t2, len(self._edge_keys)))

    def update_intervals(self, plans, action_costs, dyn_names, bodies=None, starts=None):
        """Block the table with planned paths: ``plans`` (lists of ``State``), their ``(wait, move)`` action
        costs, the agents' names, bodies (one ``Agent`` or None each; default: this table's body) and start
        headings (``State.ori`` values; default 0)."""
        if not plans:
            return
        bodies = [self.agent] * len(plans) if bodies is None else bodies
        starts = [None] * len(plans) if starts is None else starts
        for plan, action_cost, name, body, start in zip(plans, action_costs, dyn_names, bodies, starts):
            if self.points:
                for i, state in enumerate(plan):
                    last = i == len(plan) - 1
                    self.sipp_graph[state.position].split_interval(state.time, state.time + 1 if not last else float('inf'), 1)
                # A planned point is an obstacle for the swap check too.
                self._index_swaps(self._unit_states(plan))
                continue
            points = [state.position for state in plan]
            heads = self._wait_headings(body, points, start=start)
            for i, state in enumerate(plan):
                p, t = state.position, state.time
                if i == len(plan) - 1:
                    self._block_wait(body, p, heads[i], t, float('inf'))
                    continue
                wait, _ = action_cost[i]
                if wait > 1e-10:
                    self._block_wait(body, p, heads[i], t, t + wait)
                self._block_move(body, p, plan[i + 1].position, t + (wait if wait > 1e-10 else 0.0),
                                 None if body is None else body.max_speed)
        self.refresh()

    def _index_swaps(self, states):
        for a, b in zip(states, states[1:]):
            self.swaps.add((a.position, b.position, a.time, b.time))

    @staticmethod
    def _unit_states(plan):
        """A unit-step point plan as one state per time step (waits written out)."""
        states = [plan[0]]
        for a, b in zip(plan, plan[1:]):
            for k in range(1, int(round(b.time - a.time))):
                states.append(State(a.position, a.time + k))
            states.append(b)
        return states

    def _implied_speed(self, body, p, q, duration):
        """The speed of a schedule's move ``p -> q`` taking ``duration``: the body's own speed (None: one
        time unit per move) unless the schedule says otherwise."""
        nominal = None if body is None else body.max_speed
        if duration <= 1e-9:
            return nominal
        if nominal is None:
            return None if abs(duration - 1.0) <= 1e-6 else math.dist(p, q) / duration
        implied = math.dist(p, q) / duration
        return nominal if abs(implied - nominal) <= 1e-6 else implied

    def _wait_headings(self, body, points, yaws=None, pitches=None, start=None):
        """The attitude a body holds while waiting at each point of a path (None for a ball): the given
        ``yaw`` (+ ``pitch``) if any, else the direction of its last move (before the first: ``start``, a
        ``State.ori``; default 0)."""
        if body is None or body.is_ball:
            return [None] * len(points)
        moves = [_ori_between(a, b) if a != b else None for a, b in zip(points, points[1:])]
        last = start if start is not None else (0.0 if len(points[0]) == 2 else (0.0, 0.0))
        heads = []
        for k in range(len(points)):
            if k and moves[k - 1] is not None:
                last = moves[k - 1]
            yaw = yaws[k] if yaws else None
            if yaw is not None:
                last = _make_ori(yaw, (pitches[k] or 0.0) if len(points[k]) == 3 else None)
            heads.append(_heading_of(last))
        return heads

    # ------------------------------------------------------------------ sweeps
    def _sweep(self, body, path, hold, heading, speed):
        """What ``body`` covers along ``path`` (from t = 0) for this table's agent: ``(vertex windows
        [(position, t1, t2)], edge windows [((p, q), t1, t2)])``. Cached for every table on the map."""
        other = self.agent
        mover = body if body is not None else _POINT             # a point obstacle: covered by the agent's reach
        key = (mover.key, None if other is None else other.key, self._rule, tuple(map(tuple, path)), hold,
               None if heading is None else np.asarray(heading, dtype=float).tobytes(), speed, self.exact_edges)

        def compute():
            (vid, t1, t2), (src, tgt, e1, e2) = self.graph_map.sweep_paths(
                mover, [np.array(path, dtype=float)], goal_hold=hold, other=other, clearance=self._rule,
                heading=None if heading is None else [heading], speed=speed)[0]
            nt = self.graph_map._node_current_tuples
            vertices = [(nt[v], a, b) for v, a, b in zip(vid.tolist(), t1.tolist(), t2.tolist())]
            if self.exact_edges:
                return vertices, self._departure_edges(mover, path, speed, src, tgt, e1, e2)
            return (vertices,
                    [((nt[u], nt[w]), a, b) for u, w, a, b in zip(src.tolist(), tgt.tolist(), e1.tolist(), e2.tolist()) if u != w])

        return self._cache.get_or_compute(key, compute)

    def _departure_edges(self, mover, path, speed, src, tgt, e1, e2):
        """``exact_edges``: the edge part of a sweep as the starts ruled out, ``[((p, q), lo, hi)]``. A move
        from t = 0: no start in ``(lo, hi)``; a wait over ``[t1, t2]``: none in ``(t1 + lo, t2 + hi)``.
        A disc ``mover``: exact. Another body: from when it covers the edge (``src``, ``tgt``, ``e1``,
        ``e2``): the agent is on the edge for its travel time ``m`` from its start, so ``(e1 - m, e2)``."""
        agent, backend = self.agent, self.graph_map.collision_sweep
        nt = self.graph_map._node_current_tuples
        if mover.is_ball:
            src, tgt, lo, hi = backend.disc_departures(
                path, mover.reach + agent.reach, speed if speed is not None else mover.max_speed, agent.max_speed,
                edges=(src, tgt))
        else:
            m = edge_durations(backend.vertex_positions, src, tgt, agent.max_speed)
            lo, hi = (-m, np.zeros(len(src))) if len(path) == 1 else (e1 - m, e2)
        return [((nt[u], nt[w]), a, b) for u, w, a, b in zip(src.tolist(), tgt.tolist(), lo.tolist(), hi.tolist())
                if u != w]

    def _block_wait(self, body, p, heading, t1, t2):
        """``body`` standing at ``p`` over ``[t1, t2]`` blocks its footprint then."""
        vertices, edges = self._sweep(body, [p], float('inf'), heading, None)
        for v, _, _ in vertices:
            self.sipp_graph[v].split_interval(t1, t2)
        if self.exact_edges:                                 # (the starts ruled out by a wait over [t1, t2])
            for e, lo, hi in edges:
                self.sipp_graph[e].add_unsafe_interval(t1 + lo, t2 + hi)
        else:
            for e, _, _ in edges:
                self.sipp_graph[e].add_unsafe_interval(t1, t2)
        self._mark(vertices, edges)
        if self.oriented and vertices:
            self._remember_wait(body, p, heading, t1, t2, [v for v, _, _ in vertices])

    def _block_move(self, body, p, q, t0, speed):
        """``body`` moving ``p -> q`` from ``t0`` (at ``speed``; None: in one time unit) blocks what it sweeps."""
        vertices, edges = self._sweep(body, [p, q], 0.0, None, speed)
        for v, a, b in vertices:
            self.sipp_graph[v].split_interval(t0 + a, t0 + b)
        for e, a, b in edges:
            self.sipp_graph[e].add_unsafe_interval(t0 + a, t0 + b)
        self._mark(vertices, edges)
        if self.oriented and vertices:
            self._remember_move(body, p, q, t0, speed, [v for v, _, _ in vertices])

    # ------------------------------------------------------------------ vertices per heading
    def _remember_wait(self, body, p, heading, t1, t2, vertices):
        self._remember((body, (p,), t1, t2 - t1, heading), vertices)

    def _remember_move(self, body, p, q, t0, speed, vertices):
        if body is not None and speed != body.max_speed:     # (the exact test reads the speed from the body)
            slowed = self._at_speed.get((body, speed))
            if slowed is None:
                slowed = self._at_speed[(body, speed)] = body.replace(max_speed=speed)
            body = slowed
        self._remember((body, (p, q), t0, 0.0, None), vertices)

    def _remember(self, piece, vertices):
        k = len(self._pieces)
        self._pieces.append(piece)
        for v in vertices:
            if v not in self._blockers:              # its arrivals now need per-heading intervals
                self._dirty_into.add(v)
            self._blockers.setdefault(v, []).append(k)

    def vertex_node(self, position, ori):
        """The safe intervals of ``position`` for this table's agent standing there with heading ``ori``
        (None, or an agent that is a ball: its bounding-ball intervals). Built from the pieces that block
        the bounding ball there, each tested exactly, and kept up to date as pieces are added. The first
        request for a vertex works out every heading it can be entered with at once."""
        if not self.oriented or ori is None:
            return self.sipp_graph[position]
        nodes = self._exact.get(position)
        if nodes is None or ori not in nodes or self._current.get(position) != len(self._blockers.get(position, ())):
            self.prepare([(position, ori)])
            nodes = self._exact[position]
        return nodes[ori][0]

    def refresh(self):
        """Bring every per-heading vertex already worked out up to date with the pieces added since, in one
        exact test (called once a plan is committed, instead of vertex by vertex during the next search)."""
        if self.oriented and self._exact:
            self.prepare([(position, next(iter(nodes))) for position, nodes in self._exact.items()
                          if nodes and self._current.get(position) != len(self._blockers.get(position, ()))])

    def prepare(self, requests):
        """Bring the per-heading safe intervals of every ``(position, ori)`` in ``requests`` up to date, with
        one exact test for all of them (the search asks for all of a state's neighbours at once)."""
        todo, touched = [], []
        for position, ori in requests:
            blockers = self._blockers.get(position, ())
            nodes = self._exact.get(position)
            if nodes is not None and ori in nodes and self._current.get(position) == len(blockers):
                continue
            if nodes is None:
                nodes = self._exact[position] = {h: self._new_node(position, h) for h in self._arrival_headings(position)}
                self._dirty_into.add(position)
            if ori not in nodes:
                nodes[ori] = self._new_node(position, ori)
            for h, entry in nodes.items():
                if entry[1] < len(blockers):
                    todo.extend((position, h, k) for k in blockers[entry[1]:])
                    entry[1] = len(blockers)
            self._current[position] = len(blockers)
            touched.append(position)
        if todo:
            for (position, h, k), windows in zip(todo, self._exact_windows(todo)):
                t0 = self._pieces[k][2]
                node = self._exact[position][h][0]
                for w1, w2 in windows:
                    node.split_interval(t0 + w1, t0 + w2)
                if windows:
                    self._dirty_nodes.add(self._nid[(position, h)])

    def _arrival_headings(self, position) -> list:
        """The headings an agent has on arriving at ``position`` along a roadmap edge (worked out once per
        roadmap, for every table on it)."""
        S = self._static_arrays()
        heads = S["arrival"].get(position)
        if heads is None:
            if S["pred"] is None:
                pred = S["pred"] = [[] for _ in self.graph_map.nodes]
                for u, out in enumerate(self.graph_map.road_map):
                    for v in out:
                        pred[int(v)].append(u)
            v = int(self.graph_map.pos_index_dict[tuple(position)])
            nodes = self.graph_map.nodes
            heads = S["arrival"][position] = list(dict.fromkeys(_ori_between(nodes[u].current, position) for u in S["pred"][v]))
        return heads

    def _exact_windows(self, todo) -> list:
        """For each ``(position, heading, piece index)``: when the piece overlaps this table's agent standing
        at ``position`` with that heading, as windows from the piece's start. One exact test for all of
        them; cached per (agent, vertex, heading, piece)."""
        results, missing, standing, pieces = [None] * len(todo), [], {}, {}
        for n, (position, ori, k) in enumerate(todo):
            body, path, _, hold, head = self._pieces[k]
            mover = body if body is not None else _POINT
            key = ("exact", self._standing.key, position, ori, mover.key, path, hold,
                   None if head is None else np.asarray(head, dtype=float).tobytes())
            hit = self._cache.get(key)
            if hit is None:
                missing.append((n, key, standing.setdefault((position, ori), len(standing)), pieces.setdefault(k, len(pieces))))
            else:
                results[n] = hit
        if missing:
            # The agent stands at each (vertex, heading) for good from t = 0; each piece is started at
            # t = 0 too, so the windows come out relative to the piece's start.
            stands, ks = list(standing), list(pieces)
            body_of = lambda k: self._pieces[k][0] if self._pieces[k][0] is not None else _POINT
            agents = [self._standing] * len(stands) + [body_of(k) for k in ks]
            paths = [np.array([pos], dtype=float) for pos, _ in stands] + [np.array(self._pieces[k][1], dtype=float) for k in ks]
            heads = [_heading_of(o) for _, o in stands] + [self._pieces[k][4] for k in ks]
            holds = [float('inf')] * len(stands) + [self._pieces[k][3] for k in ks]
            pairs = [(si, len(stands) + pi) for _, _, si, pi in missing]
            i, j, t1, t2 = self.graph_map.agent_conflicts(agents, paths, t0=[0.0] * len(paths), goal_hold=holds,
                                                          heading=heads, pairs=sorted(set(pairs)), as_arrays=True)
            found = {pair: [] for pair in pairs}
            for a, b, w1, w2 in zip(np.asarray(i).tolist(), np.asarray(j).tolist(), np.asarray(t1).tolist(), np.asarray(t2).tolist()):
                found[(a, b)].append((w1, w2))
            for (n, key, _, _), pair in zip(missing, pairs):
                results[n] = found[pair]
                self._cache.get_or_compute(key, lambda pair=pair: found[pair])
        return results

    # ------------------------------------------------------------------ array copies (compiled search)
    def _new_node(self, position, ori):
        """A fresh per-heading interval list for ``(position, ori)``, with its node id."""
        node = SippNode()
        self._nid[(position, ori)] = len(self._nobj)
        self._dirty_nodes.add(len(self._nobj))
        self._nobj.append(node)
        return [node, 0]

    def _mark(self, vertices, edges):
        """Remember what changed for the next ``arrays()`` (new arrays start from what ``_block_all`` built
        and only what was blocked after it is copied in)."""
        vid, eid = self._vid, self._eid
        self._dirty_nodes.update(vid[v] for v, _, _ in vertices)
        self._dirty_edges.update(eid[e] for e, _, _ in edges)

    def _static_arrays(self):
        """What the arrays share for every table on this roadmap (move lists, edge ids), built once per map."""
        if self._static is None:
            sig = self.graph_map._roadmap_signature()
            entry = _STATIC.get(self.graph_map)
            if entry is None or entry[0] != sig:
                entry = _STATIC[self.graph_map] = (sig, self._build_static())
            self._static = entry[1]
        return self._static

    def arrays(self, speed, duration):
        """The table as arrays for ``fast_search.search_chunk``, brought up to date: ``(mv_ptr, mv_to,
        mv_dur, mv_edge, mv_node, nd_lo, nd_hi, nd_n, ed_lo, ed_hi, ed_n)``. ``duration(length)``: move times
        for an agent of ``speed``. A move whose next vertex still needs its per-heading intervals has
        ``mv_node = -1``."""
        A = self._arr
        if A is None:
            A = self._arr = self._build_arrays()
            self._dirty_into.clear()
        else:
            for k in self._dirty_nodes:
                self._write_node(A, k)
            for k in self._dirty_edges:
                self._write_edge(A, k)
            if self.oriented:
                for position in self._dirty_into:
                    self._write_into(A, position)
        self._dirty_nodes.clear(); self._dirty_edges.clear(); self._dirty_into.clear()
        dur = A["dur"].get(speed)                          # (shared by every table on the map)
        if dur is None:
            dur = A["dur"][speed] = np.array([duration(L) for L in A["mv_len"]], dtype=np.float64)
        return (A["mv_ptr"], A["mv_to"], dur, A["mv_edge"], A["mv_node"],
                A["nd_lo"], A["nd_hi"], A["nd_n"], A["ed_lo"], A["ed_hi"], A["ed_n"])

    def _build_static(self):
        gm = self.graph_map
        nodes = gm.nodes
        n = len(nodes)
        vid, eid = self._vid, self._eid
        ptr, to, edge, length, heads = [0], [], [], [], []
        for u in range(n):                                   # the moves in the order the Python search takes them
            p = tuple(nodes[u].current)
            for nb in gm.get_neighbors(u):
                q = tuple(nb.current)
                to.append(vid[q]); edge.append(eid.get((p, q), -1))
                length.append(float(gm.get_distance(p, q))); heads.append(_ori_between(p, q))
            ptr.append(len(to))
        into = [[] for _ in range(n)]
        for k, v in enumerate(to):
            into[v].append(k)
        return {"dur": {}, "mv_ptr": np.array(ptr, dtype=np.int64),
                "mv_to": np.array(to, dtype=np.int64), "mv_edge": np.array(edge, dtype=np.int64), "mv_len": length,
                "mv_head": heads, "into": into, "pred": None, "arrival": {}}

    def _build_arrays(self):
        """This table's arrays: the table ``_block_all`` built (without one: every vertex safe for good and
        every edge clear), then what was blocked after it."""
        S = self._static_arrays()
        A = dict(S)
        A["mv_node"] = S["mv_to"].copy()
        n, rows, edge_rows = len(self._vertex_keys), max(16, 2 * len(self._nobj)), max(1, len(self._edge_keys))
        built = self.sipp_graph.built
        if built is not None:
            A["nd_lo"], A["nd_hi"], A["nd_n"] = _pad(*built[:3], rows)
            A["ed_lo"], A["ed_hi"], A["ed_n"] = _pad(*built[3:], edge_rows)
            A["nd_hi"][n:, 0] = np.inf                       # (room for per-heading lists: safe for good)
            A["nd_n"][n:] = 1
        else:
            A["nd_lo"] = np.zeros((rows, 4)); A["nd_hi"] = np.zeros((rows, 4)); A["nd_hi"][:, 0] = np.inf
            A["nd_n"] = np.ones(rows, dtype=np.int64)
            A["ed_lo"] = np.zeros((edge_rows, 4)); A["ed_hi"] = np.zeros_like(A["ed_lo"])
            A["ed_n"] = np.zeros(edge_rows, dtype=np.int64)
        for k in self._dirty_nodes:
            self._write_node(A, k)
        for k in self._dirty_edges:
            self._write_edge(A, k)
        if self.oriented:
            for position in self._blockers:
                self._write_into(A, position)
        return A

    def _write_node(self, A, k):
        lst = self._node(k).interval_list
        if k >= A["nd_lo"].shape[0] or len(lst) > A["nd_lo"].shape[1]:
            rows = max(A["nd_lo"].shape[0], 2 * (k + 1))
            cols = max(A["nd_lo"].shape[1], 2 * len(lst))
            for name in ("nd_lo", "nd_hi"):
                grown = np.zeros((rows, cols)); grown[:A[name].shape[0], :A[name].shape[1]] = A[name]; A[name] = grown
            grown = np.zeros(rows, dtype=np.int64); grown[:len(A["nd_n"])] = A["nd_n"]; A["nd_n"] = grown
        A["nd_n"][k] = len(lst)
        for j, (lo, hi) in enumerate(lst):
            A["nd_lo"][k, j], A["nd_hi"][k, j] = lo, hi

    def _write_edge(self, A, k):
        rec = self._edge(k)
        m = len(rec)
        if m > A["ed_lo"].shape[1]:
            cols = 2 * m
            for name in ("ed_lo", "ed_hi"):
                grown = np.zeros((A[name].shape[0], cols)); grown[:, :A[name].shape[1]] = A[name]; A[name] = grown
        A["ed_n"][k] = m
        if m:
            A["ed_lo"][k, :m] = rec.starts
            A["ed_hi"][k, :m] = rec.ends

    def _write_into(self, A, position):
        """The interval list each move into ``position`` arrives in: the vertex's own while nothing blocks
        it, else the one for the move's heading (-1 until it is worked out)."""
        v = self._vid[position]
        blocked = position in self._blockers
        for k in A["into"][v]:
            A["mv_node"][k] = self._nid.get((position, A["mv_head"][k]), -1) if blocked else v
