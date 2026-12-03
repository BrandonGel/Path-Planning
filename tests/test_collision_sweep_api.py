"""Map-level collision queries: Agent types, sweep_paths / agent_conflicts / get_constraint_segment, and the planner sweep cache."""
import random
import unittest

import numpy as np


from path_planning.agent import Agent
from path_planning.common.world.collision_checking.sweep.agent_shape import Rectangle
from path_planning.common.world.collision_checking.sweep.disc_sweep import (
    disc_agent_conflicts, move_departure_windows, sweep_paths, wait_departure_windows)
from path_planning.multi_agent_planner.centralized.sipp.graph_generation import cached_collision_sweep
from path_planning.multi_agent_planner.sweep_cache import SweepCache, shared_sweep_cache
from path_planning.utils.util import read_graph_sampler_from_yaml, set_global_seed
from tests.helpers import MAP_2D



def build(backend):
    set_global_seed(0)
    m = read_graph_sampler_from_yaml(MAP_2D, use_discrete_space=False, sweep_backend=backend)
    m.set_roadmap_config(sample_num=250, num_neighbors=8.0, min_edge_length=0.0, max_edge_length=5.0)
    m.set_start([])
    m.set_goal([])
    m.generateRandomNodes(generate_grid_nodes=False)
    m.generate_roadmap("prm")
    m.set_collision_sweep()
    return m


def move(m, agent, p1, p2, **kw):
    """``sweep_paths`` for one move ``p1 -> p2``, or a wait held forever when ``p1 == p2``."""
    wait = tuple(p1) == tuple(p2)
    return m.sweep_paths(agent, [np.array([p1] if wait else [p1, p2])], goal_hold=np.inf if wait else 0.0, **kw)[0]


def windows(arrays):
    """``{element: [(t1, t2), ...]}`` for the vertex part and the edge part of a query result."""
    (vid, t1, t2), (src, tgt, e1, e2) = arrays
    v, e = {}, {}
    for i, a, b in zip(vid.tolist(), t1.tolist(), t2.tolist()):
        v.setdefault(i, []).append((a, b))
    for i, j, a, b in zip(src.tolist(), tgt.tolist(), e1.tolist(), e2.tolist()):
        e.setdefault((i, j), []).append((a, b))
    return v, e


class TestAgent(unittest.TestCase):
    def test_equal_types_share_a_key(self):
        a, b = Agent(Rectangle(2, 1), 1.5, 1.0, "cart"), Agent(Rectangle(2, 1), 1.5, 1.0, "cart")
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertNotEqual(a, Agent(Rectangle(2, 1), 1.5, 1.0, "truck"))
        self.assertNotEqual(a, Agent(Rectangle(2, 1.5), 1.5, 1.0, "cart"))

    def test_round_trip_and_validation(self):
        for a in (Agent.disc(0.5, 1.0), Agent(Rectangle(2, 1, 0.3, z_height=1.0), None, 0.0, "cart")):
            self.assertEqual(Agent.from_dict(a.to_dict()), a)
        self.assertTrue(Agent.disc(0.5).is_ball)
        self.assertFalse(Agent(Rectangle(2, 1)).is_ball)
        with self.assertRaises(ValueError):
            Agent(-1.0)
        with self.assertRaises(TypeError):
            Agent("disc")
        with self.assertRaises(AttributeError):
            Agent.disc(0.5).max_speed = 2.0


class TestClearance(unittest.TestCase):
    """``Agent.clearance``: a buffer that expands the body radially."""

    @classmethod
    def setUpClass(cls):
        cls.m = build("cgal")

    def test_agent_field(self):
        a = Agent(Rectangle(2, 1), clearance=0.25)
        self.assertEqual((a.clearance, Agent(Rectangle(2, 1)).clearance), (0.25, 0.0))
        self.assertAlmostEqual(a.reach, a.radius + 0.25)
        self.assertNotEqual(a, Agent(Rectangle(2, 1)))                       # part of the type's identity
        self.assertEqual(Agent.from_dict(a.to_dict()), a)
        self.assertEqual(Agent.disc(0.3, clearance=0.2).clearance, 0.2)
        with self.assertRaises(ValueError):
            Agent(0.5, clearance=-0.1)

    def test_buffered_disc_is_a_bigger_disc(self):
        rng = np.random.default_rng(0)
        paths = [np.cumsum(rng.normal(0, 1.5, (5, 2)), 0) + rng.uniform(5, 25, 2) for _ in range(10)]
        thin, wide = Agent.disc(0.3, clearance=0.2), Agent.disc(0.5)
        for x, y in zip(self.m.agent_conflicts(thin, paths, goal_hold=np.inf, as_arrays=True),
                        self.m.agent_conflicts(wide, paths, goal_hold=np.inf, as_arrays=True)):
            np.testing.assert_allclose(x, y)
        i, j = self.m.edges[5]
        path = [np.array([self.m.nodes[i].current, self.m.nodes[j].current])]
        for x, y in zip(sum(self.m.sweep_paths(thin, path)[0], ()), sum(self.m.sweep_paths(wide, path)[0], ())):
            np.testing.assert_allclose(x, y)

    def test_polygons_keep_the_sum_of_their_clearances(self):
        # Two 1 x 1 squares head-on along x, 8 apart, each moving 4 in one step: their faces meet at t = 7/8.
        paths = [np.array([[0.0, 0.0], [4.0, 0.0]]), np.array([[8.0, 0.0], [4.0, 0.0]])]
        square = Rectangle(1, 1)
        touch = self.m.agent_conflicts(Agent(square), paths, first_only=True)[(0, 1)]
        self.assertAlmostEqual(touch, 7.0 / 8.0)
        early = self.m.agent_conflicts([Agent(square, clearance=0.3), Agent(square, clearance=0.1)], paths,
                                       first_only=True)[(0, 1)]
        self.assertAlmostEqual(early, touch - 0.4 / 8.0)                     # 0.4 sooner at a closing speed of 8
        lanes = [np.array([[0.0, 0.0], [6.0, 0.0]]), np.array([[6.0, 1.2], [0.0, 1.2]])]   # faces 0.2 apart
        self.assertFalse(self.m.agent_conflicts(Agent(square, clearance=0.09), lanes))
        self.assertTrue(self.m.agent_conflicts(Agent(square, clearance=0.11), lanes))
        mixed = [Agent(square, clearance=0.05), Agent.disc(0.5, clearance=0.2)]             # 0.25 > 0.2
        self.assertTrue(self.m.agent_conflicts(mixed, lanes))

    def test_clearance_widens_the_roadmap_sweep(self):
        i, j = self.m.edges[5]
        path = [np.array([self.m.nodes[i].current, self.m.nodes[j].current])]
        plain = set(self.m.sweep_paths(Agent(Rectangle(2, 1)), path)[0][0][0].tolist())
        buffered = set(self.m.sweep_paths(Agent(Rectangle(2, 1), clearance=0.5), path)[0][0][0].tolist())
        self.assertTrue(plain < buffered)


class TestMapQueries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps = {b: build(b) for b in ("shapely", "cgal")}

    def edge_points(self, m, k=0):
        i, j = m.edges[k]
        return tuple(m.nodes[i].current), tuple(m.nodes[j].current)

    def test_ball_move_equals_legacy_query(self):
        for backend, m in self.maps.items():
            nodes = [tuple(n.current) for n in m.nodes]
            for k in range(0, 60, 3):
                p1, p2 = self.edge_points(m, k)
                lv, le = m.get_collision_sweep(p1, p2, 1.0, 0.7, use_interval=True, get_time_interval=True)
                v, e = windows(move(m, Agent.disc(0.7, 1.0), p1, p2))
                self.assertEqual({nodes[i]: w[0] for i, w in v.items()}, lv, backend)
                got = {(nodes[i], nodes[j]): w[0] for (i, j), w in e.items()}
                got.update({(p, p): w for p, w in lv.items()})          # the legacy self-loop keys
                self.assertEqual(got, le, backend)

    def test_wait_covers_forever(self):
        m = self.maps["cgal"]
        p1, _ = self.edge_points(m)
        (vid, t1, t2), _ = move(m, Agent.disc(0.5), p1, p1)
        self.assertIn(m._index_of(p1), vid.tolist())
        self.assertTrue(np.all(t1 == 0.0) and np.all(np.isinf(t2)))

    def test_both_backends_agree_for_polygons(self):
        agent = Agent(Rectangle(2, 1), 1.0, None, "cart")
        p1, p2 = self.edge_points(self.maps["cgal"], 5)
        a, b = (move(m, agent, p1, p2) for m in self.maps.values())
        for x, y in zip(a[0] + a[1], b[0] + b[1]):
            np.testing.assert_allclose(x, y, atol=1e-9)

    def test_clearance_grows_the_cover(self):
        m = self.maps["cgal"]
        agent = Agent(Rectangle(2, 1), 1.0, None, "cart")
        p1, p2 = self.edge_points(m, 5)
        plain, _ = windows(move(m, agent, p1, p2))
        grown, _ = windows(move(m, agent, p1, p2, other=0.6))
        exact, _ = windows(move(m, agent, p1, p2, other=Agent(Rectangle(1, 1)), clearance="minkowski"))
        self.assertTrue(set(plain) <= set(grown))
        self.assertTrue(set(plain) <= set(exact))
        self.assertGreater(len(grown), len(plain))
        with self.assertRaises(ValueError):
            move(m, agent, p1, p2, other=0.5, clearance="exact")

    def test_map_does_not_cache(self):
        m = self.maps["cgal"]
        p1, p2 = self.edge_points(m, 3)
        agent = Agent(Rectangle(2, 1), 1.0)
        self.assertIsNot(move(m, agent, p1, p2), move(m, agent, p1, p2))
        self.assertIsNot(m.get_collision_sweep(p1, p2, 1.0, 0.5, use_interval=True, get_time_interval=True),
                         m.get_collision_sweep(p1, p2, 1.0, 0.5, use_interval=True, get_time_interval=True))

    def test_planner_cache(self):
        m = build("cgal")
        p1, p2 = self.edge_points(m, 3)
        first = cached_collision_sweep(m, p1, p2, 1.0, 0.5)
        self.assertIs(cached_collision_sweep(m, p1, p2, 1.0, 0.5), first)            # shared across planners
        self.assertEqual(first, m.get_collision_sweep(p1, p2, 1.0, 0.5, use_interval=True, get_time_interval=True))
        self.assertIs(shared_sweep_cache(m), shared_sweep_cache(m))
        m.set_collision_sweep(force=True)                                            # rebinding renews it
        self.assertEqual(len(shared_sweep_cache(m)), 0)
        self.assertIsNot(cached_collision_sweep(m, p1, p2, 1.0, 0.5), first)
        small = SweepCache(max_entries=2)
        for k in range(3):
            small.get_or_compute(k, lambda: k)
        self.assertEqual(dict(small), {2: 2})                                        # emptied when full

    def test_sweep_paths_and_conflicts(self):
        m = self.maps["cgal"]
        p1, p2 = self.edge_points(m, 5)
        paths = [np.array([p1, p2]), np.array([p2, p1])]
        balls = [Agent.disc(0.5, 1.0), Agent.disc(0.8, 1.0)]
        self.assertEqual(len(m.sweep_paths(balls, paths)), 2)
        self.assertEqual(m.agent_conflicts(balls, paths), disc_agent_conflicts(paths, [0.5, 0.8], 1.0))
        mixed = m.agent_conflicts([balls[0], Agent(Rectangle(2, 1), 1.0)], paths)
        self.assertIn((0, 1), mixed)                                                 # head-on on one edge

    def test_prev_shifts_to_arrival(self):
        m = self.maps["cgal"]
        agent = Agent(Rectangle(2, 1), 1.0, 1.0, "cart")
        p0, p1 = self.edge_points(m, 5)
        _, p2 = self.edge_points(m, 9)
        (vid, t1, t2), (_, _, e1, _) = move(m, agent, p1, p2, prev=p0)
        self.assertTrue(np.all(t1 >= 0.0) and np.all(e1 >= 0.0) and np.all(t2 > 0.0))
        never_turns = Agent(Rectangle(2, 1), 1.0, 0.0, "cart")
        for x, y in zip(*(sum(move(m, never_turns, p1, p2, prev=q), ()) for q in (p0, None))):
            np.testing.assert_array_equal(x, y)                                      # prev ignored

    def test_constraint_segment(self):
        m = self.maps["cgal"]
        self.assertTrue(m.get_constraint_segment((0, 0), (2, 0), (2, 0), (0, 0), 1.0, 0.5))   # head-on swap
        self.assertFalse(m.get_constraint_segment((0, 0), (2, 0), (0, 3), (2, 3), 1.0, 0.5))  # parallel, apart
        # A waiter beside the end of the other's move: hit late in the step (missed when only t = 0 was checked).
        self.assertTrue(m.get_constraint_segment((4, 0.5), (4, 0.5), (0, 0), (4, 0), 1.0, 0.5))
        self.assertFalse(m.get_constraint_segment((0, 0), (1, 0), (5, 5), (6, 5), None, 0.0))

    def test_constraint_segment_any_shape(self):
        m = self.maps["cgal"]
        cart, disc = Agent(Rectangle(2, 1), 1.0, 1.0, "cart"), Agent.disc(0.4, 1.0)
        lanes = ((0, 0), (4, 0), (0, 1.2), (4, 1.2))                                  # parallel, 1.2 apart
        self.assertFalse(m.get_constraint_segment(*lanes, agents=cart))              # half-widths 0.5 clear
        self.assertTrue(m.get_constraint_segment(*lanes, agents=Agent.disc(cart.radius, 1.0)))
        wait = ((2, 1.0), (2, 1.0), (0, 0), (4, 0))                                  # a cart parked by a lane
        self.assertTrue(m.get_constraint_segment(*wait, agents=[cart, disc]))        # attitude unknown: ball
        self.assertFalse(m.get_constraint_segment(*wait, agents=[cart, disc], heading=[0.0, None]))
        self.assertTrue(m.get_constraint_segment(*wait, agents=[cart, disc], heading=[np.pi / 2, None]))


class TestPreprocessDiskCollision(unittest.TestCase):
    """``preprocess_disk_collision``: the roadmap swept once; lookups give what a sweep would."""

    @classmethod
    def setUpClass(cls):
        cls.maps = {b: build(b) for b in ("shapely", "cgal")}

    def assert_same(self, got, want, atol=0.0):
        for x, y in zip(sum(got, ()), sum(want, ())):
            np.testing.assert_allclose(x, y, rtol=0.0, atol=atol)

    def test_table_rows_are_the_sweep(self):
        for backend, m in self.maps.items():
            sweep, V = m.collision_sweep, m.collision_sweep.vertex_positions
            for velocity in (None, 1.5):
                table = sweep.preprocess_disk_collision(0.8, velocity)
                self.assertIs(sweep.disk_table(0.8, velocity), table)
                self.assertIs(sweep.preprocess_disk_collision(0.8, velocity), table)       # built once
                self.assertEqual(table.n_moves, len({(int(a), int(b)) for a, b in m.edges if a != b}))
                for a, b in list(table._move_index)[::7]:
                    self.assert_same(table.move(a, b), sweep_paths(sweep, [np.array([V[a], V[b]])], 0.8, velocity)[0])
                for v in range(0, len(V), 5):
                    (vid, _, _), (src, tgt, _, _) = sweep_paths(sweep, [V[v:v + 1]], 0.8, velocity, goal_hold=np.inf)[0]
                    covered = table.wait(v)
                    self.assert_same(((covered[0],), covered[1]), ((vid,), (src, tgt)))
            self.assertIsNone(table.move(0, 0))
            self.assertIsNone(sweep.disk_table(0.9, 1.5))

    def test_map_queries_are_unchanged(self):
        disc = Agent.disc(0.4, 1.5, clearance=0.05)
        for backend in ("shapely", "cgal"):
            plain, m = build(backend), build(backend)
            table = m.preprocess_disk_collision(disc)
            self.assertAlmostEqual(table.radius, 0.9)
            self.assertEqual(table.velocity, 1.5)
            nt = m._node_current_tuples
            looked_up = []
            lookup = m.collision_sweep.disk_lookup
            m.collision_sweep.disk_lookup = lambda *a, **k: looked_up.append(lookup(*a, **k)) or looked_up[-1]
            for a, b in list(table._move_index)[::11]:
                p, q = np.array(nt[a]), np.array(nt[b])
                for kw, atol in (({}, 0.0), ({"t0": 2.5}, 1e-12)):         # a shifted start: equal to rounding
                    self.assert_same(m.sweep_paths(disc, [np.array([p, q])], other=disc, **kw)[0],
                                     plain.sweep_paths(disc, [np.array([p, q])], other=disc, **kw)[0], atol)
                for hold in (np.inf, 3.0):
                    self.assert_same(m.sweep_paths(disc, [np.array([p])], t0=1.0, goal_hold=hold, other=disc)[0],
                                     plain.sweep_paths(disc, [np.array([p])], t0=1.0, goal_hold=hold, other=disc)[0])
                self.assertEqual(m.get_collision_sweep(nt[a], nt[b], 1.5, 0.9, True, True),
                                 plain.get_collision_sweep(nt[a], nt[b], 1.5, 0.9, True, True))
                self.assertEqual(m.get_collision_sweep(nt[a], nt[a], 1.5, 0.9, True, True),
                                 plain.get_collision_sweep(nt[a], nt[a], 1.5, 0.9, True, True))
            self.assertTrue(looked_up and all(rows is not None for rows in looked_up))
            # not in the table: swept as before (a longer path, another speed, an off-roadmap point, a body alone)
            del looked_up[:]
            a, b = next(iter(table._move_index))
            c = next(w for (u, w) in table._move_index if u == b and w != a)
            p, q, r = (np.array(nt[i]) for i in (a, b, c))
            for agent, path, kw in ((disc, [p, q, r], {"other": disc}), (disc.replace(max_speed=2.0), [p, q], {"other": disc}),
                                    (disc, [p + 0.01, q], {"other": disc}), (disc, [p, q], {})):
                self.assert_same(m.sweep_paths(agent, [np.array(path)], **kw)[0],
                                 plain.sweep_paths(agent, [np.array(path)], **kw)[0])
            self.assertTrue(all(rows is None for rows in looked_up))

    def test_tables_follow_the_roadmap(self):
        m = build("shapely")
        m.preprocess_disk_collision(radius=0.4)
        self.assertIsNotNone(m.collision_sweep.disk_table(0.8))
        m.set_collision_sweep(force=True)                                    # rebound: the tables are gone
        self.assertIsNone(m.collision_sweep.disk_table(0.8))
        with self.assertRaises(ValueError):
            m.preprocess_disk_collision(Agent(Rectangle(2, 1), 1.0))
        with self.assertRaises(ValueError):
            m.preprocess_disk_collision()

    def test_solvers_plan_the_same(self):
        from path_planning.multi_agent_planner.mapf_solver import solve_mapd, solve_mapf
        from tests.test_cbs_shapes import MOVES, agents_of, grid_map
        from tests.test_cplp import STARTS, TASKS

        base = {"agent_radius": 0.3, "agent_velocity": 1.0, "time_limit": 30, "max_iterations": 5000,
                "heuristic_type": "euclidean"}
        def mapf(name, on):
            random.seed(0)                                                   # SIPP shuffles its agent order
            return solve_mapf(grid_map(), agents_of(MOVES), {**base, "mapf_solver_name": name,
                                                             "preprocess_disk_collision": on})

        for name in ("sipp", "ccbs", "cbs"):
            runs = [mapf(name, on) for on in (False, True)]
            self.assertTrue(runs[0]["success"], name)
            self.assertEqual(runs[0]["schedule"], runs[1]["schedule"], name)
            self.assertIn("preprocess_time", runs[1])
            self.assertNotIn("preprocess_time", runs[0])
        agents = [{"name": f"a{i}", "start": s} for i, s in enumerate(STARTS)]
        mapd = {**base, "mapf_solver_name": "continuous_neural_attf", "horizon": 300}
        runs = [solve_mapd(grid_map(), agents, TASKS, [], {**mapd, "preprocess_disk_collision": on})
                for on in (False, True)]
        self.assertEqual(runs[0]["completed_tasks"], len(TASKS))
        self.assertEqual(runs[0]["schedule"], runs[1]["schedule"])
        with self.assertRaises(ValueError):                                  # point agents: nothing to preprocess
            solve_mapd(grid_map(), agents, TASKS, [], {"mapf_solver_name": "continuous_neural_attf", "horizon": 300,
                                                       "preprocess_disk_collision": True})


class TestExactDepartures(unittest.TestCase):
    """The exact mode: when two discs on two moves really meet (CPLP's pairwise intervals), in the table
    and in SIPP's ``exact_edges``."""

    @staticmethod
    def collide(a, b, u, w, radius, speeds, delta):
        """Brute force: do the discs meet when the second starts ``delta`` after the first?"""
        return bool(disc_agent_conflicts([np.array([a, b]), np.array([u, w])], [radius / 2, radius / 2], list(speeds),
                                         [10.0, 10.0 + delta], first_only=True))

    def window(self, a, b, u, w, radius, speeds=(1.0, 1.0)):
        a, b, u, w = (np.asarray(p, dtype=float) for p in (a, b, u, w))
        tau, m = np.linalg.norm(b - a) / speeds[0], np.linalg.norm(w - u) / speeds[1]
        lo, hi, hit = move_departure_windows([a], [(b - a) / tau], tau, [u], [(w - u) / m], m, radius)
        return (float(lo[0]), float(hi[0])) if hit[0] else None

    def test_hand_cases(self):
        near = lambda got, want: self.assertTrue(got is not None and np.allclose(got, want, atol=1e-6), (got, want))
        # following on one line, a full edge behind / ahead: they meet only if the gap closes below 0.6
        near(self.window((0, 0), (1, 0), (1, 0), (2, 0), 0.6), (0.4, 1.0))      # the one ahead leaves too late
        near(self.window((1, 0), (2, 0), (0, 0), (1, 0), 0.6), (-1.0, -0.4))    # the one behind leaves too early
        near(self.window((0, 0), (1, 0), (0, 0), (1, 0), 0.6), (-0.6, 0.6))     # the same edge
        near(self.window((0, 0), (1, 0), (1, 0), (0, 0), 0.6), (-1.0, 1.0))     # head-on
        self.assertIsNone(self.window((0, 0), (1, 0), (0, 0.6), (1, 0.6), 0.6))  # side by side, just touching
        self.assertIsNone(self.window((0, 0), (1, 0), (3, 0), (4, 0), 0.6))
        a, b, hit = wait_departure_windows([(0.0, 0.0)], [(-2.0, 0.0)], [(1.0, 0.0)], 4.0, 1.0)
        self.assertTrue(hit[0] and np.allclose((a[0], b[0]), (1.0, 3.0), atol=1e-6))

    def test_against_brute_force(self):
        rng = np.random.default_rng(0)
        for trial in range(60):
            dim = 2 + trial % 2
            a, b, u, w = rng.uniform(0, 4, (4, dim))
            if trial % 5 == 0:
                w = u + (b - a) * rng.uniform(0.5, 2)                        # parallel
            if trial % 7 == 0:
                u, w = b.copy(), a.copy()                                    # head-on
            speeds = rng.uniform(0.5, 2, 2) if trial % 3 else (1.0, 1.0)
            radius = rng.uniform(0.3, 1.2)
            got = self.window(a, b, u, w, radius, speeds)
            for delta in np.linspace(-9.0, 9.0, 37):
                if got is not None and min(abs(delta - got[0]), abs(delta - got[1])) < 1e-5:
                    continue
                self.assertEqual(self.collide(a, b, u, w, radius, speeds, delta),
                                 got is not None and got[0] < delta < got[1], (trial, delta, got))

    def test_against_cplp(self):
        from path_planning.multi_agent_planner.decentralized.cplp import GraphPreProcessor, RoadmapGraph

        m = build("shapely")                         # (a PRM: CPLP mirrors its interval for collinear edges)
        table = m.preprocess_disk_collision(radius=0.45, velocity=1.5, exact=True)
        gpp = GraphPreProcessor(RoadmapGraph(m, 1.5).graph, 0.45, 1.5)
        for a, b in list(table._move_index)[::97]:
            src, tgt, lo, hi = table.move_departures(a, b)
            for u, w, x, y in zip(src.tolist(), tgt.tolist(), lo.tolist(), hi.tolist()):
                np.testing.assert_allclose(gpp.edge_edge_unsafe_interval((a, b), (u, w)), (x, y), atol=1e-6)
        for v in range(0, len(m.nodes), 40):
            src, tgt, lo, hi = table.wait_departures(v)
            for u, w, x, y in zip(src.tolist(), tgt.tolist(), lo.tolist(), hi.tolist()):
                np.testing.assert_allclose(gpp.vertex_edge_unsafe_interval(v, (u, w)), (x, y), atol=1e-6)

    def test_table_and_online_agree(self):
        plain, m = build("shapely"), build("shapely")
        table = m.preprocess_disk_collision(radius=0.4, velocity=1.5)
        self.assertFalse(table.exact)
        self.assertIsNone(table.move_departures(*next(iter(table._move_index))))
        self.assertIs(m.preprocess_disk_collision(radius=0.4, velocity=1.5, exact=True), table)     # extended
        self.assertTrue(table.exact)
        nt = m._node_current_tuples
        for a, b in list(table._move_index)[::13]:
            for path in ([nt[a], nt[b]], [nt[a]]):
                got, want = m.disc_departures(path, 0.8, 1.5, 1.5), plain.disc_departures(path, 0.8, 1.5, 1.5)
                for x, y in zip(got, want):
                    np.testing.assert_array_equal(x, y)
            # never more than the covered window allows: the agent is on its edge for m from its start
            (_, _, _), (src, tgt, e1, e2) = table.move(a, b)
            covered = {(u, w): (x, y) for u, w, x, y in zip(src.tolist(), tgt.tolist(), e1.tolist(), e2.tolist())}
            V = m.collision_sweep.vertex_positions
            for u, w, lo, hi in zip(*(x.tolist() for x in table.move_departures(a, b))):
                t1, t2 = covered[(u, w)]
                self.assertGreaterEqual(lo, t1 - np.linalg.norm(V[w] - V[u]) / 1.5 - 1e-6)
                self.assertLessEqual(hi, t2 + 1e-6)
        with self.assertRaises(ValueError):
            m.disc_departures([nt[0], nt[0]], 0.8)

    def plan(self, m, moves, disc, **kw):
        from path_planning.multi_agent_planner.centralized.sipp.sipp import SippPlanner
        from tests.test_cbs_shapes import agents_of, with_body

        random.seed(0)
        agents = with_body(agents_of(moves), disc)
        plan, info = SippPlanner(m, agents, heuristic_type="euclidean", **kw).compute_plan()
        self.assertTrue(info["success"])
        return plan, sum(rows[-1]["t"] for rows in plan.values())

    def test_sipp_exact_edges(self):
        from path_planning.utils.checker import check_collision_bodies
        from tests.test_cbs_shapes import grid_map

        # a follower one cell behind its leader: no wait once the edge is closed only when they would meet
        disc, row = Agent.disc(0.3, 1.0), [((1.5, 4.5), (8.5, 4.5)), ((0.5, 4.5), (7.5, 4.5))]
        self.assertGreater(self.plan(grid_map(), row, disc)[1], 14.0 + 1e-6)
        self.assertAlmostEqual(self.plan(grid_map(), row, disc, exact_edges=True)[1], 14.0)

        rng = random.Random(1)
        cells = [(x + 0.5, y + 0.5) for x in range(9) for y in range(9)]
        for radius in (0.3, 0.5):
            disc = Agent.disc(radius, 1.0)
            for _ in range(2):
                points = rng.sample(cells, 16)
                moves = list(zip(points[:8], points[8:]))
                _, usual = self.plan(grid_map(), moves, disc)
                exact, cost = self.plan(grid_map(), moves, disc, exact_edges=True)
                self.assertLessEqual(cost, usual + 1e-6)
                self.assertEqual(check_collision_bodies(exact, {name: disc for name in exact}, grid_map(),
                                                        verbose=False), {})
                self.assertEqual(self.plan(grid_map(), moves, disc, exact_edges=True, use_numba=False)[0], exact)
                m = grid_map()
                m.preprocess_disk_collision(disc, exact=True)
                self.assertEqual(self.plan(m, moves, disc, exact_edges=True)[0], exact)
        with self.assertRaises(ValueError):
            self.plan(grid_map(), row, Agent(Rectangle(0.6, 0.4), 1.0), exact_edges=True)

    def test_solver_options(self):
        from path_planning.multi_agent_planner.mapf_solver import solve_mapd, solve_mapf
        from tests.test_cbs_shapes import MOVES, agents_of, grid_map
        from tests.test_cplp import STARTS, TASKS

        base = {"agent_radius": 0.3, "agent_velocity": 1.0, "time_limit": 30, "max_iterations": 5000,
                "heuristic_type": "euclidean"}

        def mapf(**options):
            random.seed(0)
            return solve_mapf(grid_map(), agents_of(MOVES), {**base, "mapf_solver_name": "sipp", **options})

        usual, exact, online = mapf(), mapf(preprocess_disk_collision="exact"), mapf(sipp_exact_edges=True)
        self.assertTrue(exact["success"] and not exact["collision"])
        self.assertEqual(exact["schedule"], online["schedule"])
        self.assertLessEqual(exact["flowtime"], usual["flowtime"] + 1e-6)
        agents = [{"name": f"a{i}", "start": s} for i, s in enumerate(STARTS)]
        summary = solve_mapd(grid_map(), agents, TASKS, [], {**base, "mapf_solver_name": "continuous_neural_attf",
                                                             "horizon": 300, "preprocess_disk_collision": "exact"})
        self.assertEqual(summary["completed_tasks"], len(TASKS))
        self.assertFalse(summary["collision"])
        with self.assertRaises(ValueError):
            mapf(preprocess_disk_collision="fast")
