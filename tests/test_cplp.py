"""CPLP (``decentralized/cplp``, Combrink et al.'s continuous-time prioritised lifelong planner): its graph
from a roadmap, its unsafe intervals, the waypoint tasks, and its policy in the MAPD env."""
import math
import unittest

import networkx as nx

from path_planning.agent import Agent
from path_planning.common.world.collision_checking.sweep.agent_shape import Rectangle
from path_planning.envs.mapd import MAPDParallelEnv
from path_planning.envs.mapd.policies import CPLPPolicy
from path_planning.multi_agent_planner.decentralized.cplp import CPLP, GraphPreProcessor, RoadmapGraph, Task
from path_planning.multi_agent_planner.mapf_solver import solve_mapd
from path_planning.utils.checker import check_collision_bodies
from tests.test_cbs_shapes import grid_map

AMR = Agent.disc(0.3, 1.0, type="amr")
STARTS = [(0.5, 8.5), (4.5, 8.5), (8.5, 8.5)]
TASKS = [{"task_name": f"t{i}", "start_time": 2 * i, "waypoints": [p, d]}
         for i, (p, d) in enumerate([((1.5, 1.5), (7.5, 1.5)), ((7.5, 3.5), (1.5, 3.5)), ((4.5, 1.5), (4.5, 5.5)),
                                     ((2.5, 5.5), (6.5, 5.5)), ((6.5, 0.5), (2.5, 0.5)), ((0.5, 4.5), (8.5, 4.5))])]


def line_graph(points):
    """A path graph through ``points`` (named by index), edges both ways weighing their length."""
    g = nx.DiGraph()
    for i, p in enumerate(points):
        g.add_node(i, pos=p)
    for i in range(len(points) - 1):
        w = math.dist(points[i], points[i + 1])
        g.add_edge(i, i + 1, weight=w, opposite_edge=(i + 1, i))
        g.add_edge(i + 1, i, weight=w, opposite_edge=(i, i + 1))
    return g


class TestGraph(unittest.TestCase):
    def test_roadmap_graph(self):
        roadmap = RoadmapGraph(grid_map(), speed=2.0)
        g = roadmap.graph
        self.assertEqual(g.number_of_nodes(), 81)
        for u, v, data in g.edges(data=True):
            self.assertAlmostEqual(data["weight"], math.dist(g.nodes[u]["pos"], g.nodes[v]["pos"]) / 2.0)
            self.assertTrue(g.has_edge(v, u))
        self.assertEqual(roadmap.point_of(roadmap.vertex_of((3.5, 4.5))), (3.5, 4.5))
        self.assertEqual(roadmap.point_of(roadmap.vertex_of((3.6, 4.4))), (3.5, 4.5))     # nearest node

    def test_vertex_edge_unsafe_interval(self):
        # a disc waiting at C = (0, 0) from t = 0; another crosses A (-2, 0) -> B (2, 0): it is within 2r = 1
        # of C from 1 / s to 3 / s after it starts, so it must not start in [-3 / s, -1 / s]
        g = line_graph([(-2.0, 0.0), (2.0, 0.0)])
        g.add_node("C", pos=(0.0, 0.0))
        for s in (1.0, 2.0):
            interval = GraphPreProcessor(g, 0.5, s).vertex_edge_unsafe_interval("C", (0, 1))
            self.assertAlmostEqual(interval[0], -3.0 / s)
            self.assertAlmostEqual(interval[1], -1.0 / s)


class TestTasks(unittest.TestCase):
    def planner(self, points, starts):
        g = line_graph(points)
        gpp = GraphPreProcessor(g, 0.2, 1.0)
        gpp.annotate_graph_with_ctc()
        return CPLP(g, set(starts), starts, 0.1, gpp.V_vvc, gpp.V_vec, gpp.E_vec, gpp.E_eec, gpp.dist)

    def simulate(self, planner, tasks, t_end=40.0):
        t, new = 0.0, set(tasks)
        while t < t_end:
            end = planner.plan(t + 0.1, new)
            new = set()
            if end is None:
                break
            t = max(end - 0.1, t + 0.1)
        return planner

    def test_a_passing_agent_completes_single_waypoint_tasks(self):
        p = self.simulate(self.planner([(float(x), 0.0) for x in range(6)], {"a": 0}), [(5, 0.0), (3, 0.0)])
        self.assertEqual(set(p.completed), {(5, 0.0), (3, 0.0)})        # the original's (vertex, time) tasks
        self.assertEqual({agent for _, agent in p.completed.values()}, {"a"})

    def test_waypoints_in_order_by_one_agent(self):
        p = self.simulate(self.planner([(float(x), 0.0) for x in range(6)], {"a": 0, "b": 5}),
                     [Task("ab", (4, 1), 0.0)])
        visits = p.visits["ab"]
        self.assertEqual(len(visits), 2)
        self.assertEqual(visits[0][1], visits[1][1])                   # the same agent picks up and delivers
        self.assertLess(visits[0][0], visits[1][0])
        self.assertIn("ab", p.completed)


class TestPolicy(unittest.TestCase):
    def env_run(self, agents, **kw):
        env = MAPDParallelEnv(grid_map(), TASKS, agents=agents, config={"horizon": 300, "observations": "none"})
        obs, infos = env.reset(seed=0)
        policy = CPLPPolicy(env.graph_map, env.fleet, None, **kw)
        while env.agents:
            obs, _, _, _, infos = env.step(policy.act(obs, infos, env.world()))
        return env, policy

    def test_disc_bodies(self):
        agents = [{"name": f"a{i}", "start": s, "agent": AMR} for i, s in enumerate(STARTS)]
        env, policy = self.env_run(agents)
        self.assertEqual(env.task_book.completed, len(TASKS))
        self.assertEqual(len(policy.planner.completed), len(TASKS))
        self.assertEqual(policy.held_or_delayed, 0)
        self.assertEqual(check_collision_bodies(env.schedule(), {a["name"]: AMR for a in agents}, env.graph_map,
                                                verbose=False), {})

    def test_point_agents_with_a_radius(self):
        env, policy = self.env_run([{"name": f"a{i}", "start": s} for i, s in enumerate(STARTS)], radius=0.3)
        self.assertEqual(env.task_book.completed, len(TASKS))
        self.assertEqual(check_collision_bodies(env.schedule(), {f"a{i}": Agent.disc(0.3) for i in range(3)},
                                                env.graph_map, verbose=False), {})

    def test_solve_mapd(self):
        agents = [{"name": f"a{i}", "start": s, "agent": AMR} for i, s in enumerate(STARTS)]
        summary = solve_mapd(grid_map(), agents, TASKS, [], {"mapf_solver_name": "cplp", "horizon": 300})
        self.assertEqual(summary["completed_tasks"], len(TASKS))
        self.assertFalse(summary["collision"])
        self.assertEqual(summary["mapf_solver_name"], "cplp")

    def test_arguments(self):
        with self.assertRaises(ValueError):                          # point agents need a radius
            CPLPPolicy(grid_map(), [{"name": "a", "start": STARTS[0]}])
        with self.assertRaises(ValueError):                          # unequal discs
            CPLPPolicy(grid_map(), [{"name": "a", "start": STARTS[0], "agent": AMR},
                                    {"name": "b", "start": STARTS[1], "agent": Agent.disc(0.4, 1.0)}])
        with self.assertRaises(ValueError):                          # not a disc
            CPLPPolicy(grid_map(), [{"name": "a", "start": STARTS[0], "agent": Agent(Rectangle(0.6, 0.4))}])


if __name__ == "__main__":
    unittest.main()
