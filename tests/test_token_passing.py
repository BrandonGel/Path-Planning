"""Token Passing (Lodz97's TP / k-TP / p-TP, ``decentralized/token_passing``), its policy in the MAPD env, and
the env's scheduled delays."""
import math
import unittest

from path_planning.envs.mapd import MAPDParallelEnv
from path_planning.envs.mapd.policies import TokenPassingPolicy
from path_planning.multi_agent_planner.decentralized.token_passing import MarkovChains, TokenPassing
from path_planning.multi_agent_planner.mapf_solver import solve_mapd
from tests.test_cbs_shapes import grid_map

PARKING = [(0.5, 8.5), (2.5, 8.5), (4.5, 8.5), (6.5, 8.5), (8.5, 8.5)]
AGENTS = [{"name": "a0", "start": (0.5, 8.5)}, {"name": "a1", "start": (4.5, 8.5)}, {"name": "a2", "start": (8.5, 8.5)}]
TASKS = [{"task_name": f"t{i}", "start_time": i, "waypoints": [p, d]}
         for i, (p, d) in enumerate([((1.5, 1.5), (7.5, 1.5)), ((7.5, 3.5), (1.5, 3.5)), ((4.5, 1.5), (4.5, 5.5)),
                                     ((2.5, 5.5), (6.5, 5.5)), ((6.5, 0.5), (2.5, 0.5)), ((0.5, 4.5), (8.5, 4.5))])]


def run(config=None, **options):
    return solve_mapd(grid_map(), AGENTS, TASKS, PARKING,
                      {"mapf_solver_name": "token_passing", "horizon": 400, "token_passing_options": options,
                       **(config or {})})


class TestRuns(unittest.TestCase):
    def check(self, summary):
        self.assertEqual(summary["completed_tasks"], len(TASKS))
        self.assertTrue(summary["success"])
        self.assertFalse(summary["collision"])
        self.assertEqual(summary["mapf_solver_name"], "token_passing")

    def test_tp(self):
        self.check(run())

    def test_k_tp_with_scheduled_delays(self):
        for k in (1, 2):
            self.check(run({"n_delays_per_agent": 5, "delay_interval": 60}, k=k, replan_every_k_delays=True))

    def test_p_tp(self):
        self.check(run({"delay_probability": 0.05}, p_max=0.5, pd=0.05, p_iter=2))


class TestPlanner(unittest.TestCase):
    def planner(self, **kw):
        return TokenPassing(grid_map(), [dict(a) for a in AGENTS], PARKING, **kw)

    def test_k_blocks_each_point_k_steps_either_side(self):
        tp = self.planner(k=2)
        tp.token["agents"]["a0"] = [(0.5, 8.5), (0.5, 7.5), (0.5, 6.5)]
        moving, rest = tp.get_moving_obstacles_agents(0)
        self.assertEqual(sorted(s for x, y, s in moving if (x, y) == (0.5, 7.5)), [0, 1, 2, 3])
        self.assertEqual(sorted(s for x, y, s in moving if (x, y) == (0.5, 6.5)), [0, 1, 2, 3, 4])
        self.assertEqual(rest, {(0.5, 6.5): 2})          # the path's end: blocked from its arrival on
        moving, rest = tp.get_moving_obstacles_agents(1)  # a leg starting one step later
        self.assertEqual(rest, {(0.5, 6.5): 1})
        self.assertNotIn((0.5, 8.5, 0), moving)

    def test_a_path_avoids_a_resting_end(self):
        tp = self.planner()
        tp.token["agents"]["a0"] = [(0.5, 8.5), (1.5, 8.5), (2.5, 8.5), (3.5, 8.5)]   # ends on the way
        path = tp._plan_leg("a1", (4.5, 8.5), (1.5, 8.5), {}, [], 0)
        self.assertTrue(path)
        self.assertNotIn((3.5, 8.5), path[3:])          # it may cross before a0 arrives (step 3), not after

    def test_arguments(self):
        for kw in ({"k": -1}, {"k": 1, "p_max": 0.5, "pd": 0.1}, {"p_max": 0.5}, {"p_max": 1.5}, {"pd": 1.0},
                   {"p_iter": 0, "p_max": 0.5, "pd": 0.1}):
            with self.assertRaises(ValueError, msg=kw):
                self.planner(**kw)
        with self.assertRaises(ValueError):
            TokenPassing(grid_map(), [dict(AGENTS[0], agent=object())], PARKING)

    def test_p_tp_replans_a_likely_conflict(self):
        tp = self.planner(p_max=0.01, pd=0.3, p_iter=1)
        tp.token["agents"]["a0"] = [(2.5, 4.5), (3.5, 4.5), (4.5, 4.5), (5.5, 4.5), (6.5, 4.5)]
        # a1's quickest way along row 4 follows right behind a0: likely to meet it if a0 is delayed
        self.assertIsNone(tp._plan_leg("a1", (1.5, 4.5), (7.5, 4.5), {}, [], 0))
        self.assertTrue(tp.token["prob_exceeded"])
        tp = self.planner(p_max=0.01, pd=0.3, p_iter=3)          # re-planned with the conflict point blocked
        tp.token["agents"]["a0"] = [(2.5, 4.5), (3.5, 4.5), (4.5, 4.5), (5.5, 4.5), (6.5, 4.5)]
        tp._plan_leg("a1", (1.5, 4.5), (7.5, 4.5), {}, [], 0)
        self.assertTrue(tp.token["prob_exceeded"])


class TestMarkovChains(unittest.TestCase):
    def test_no_delays_is_certain(self):
        chains = MarkovChains({"a": [(0, 0), (1, 0)]}, 0.0)
        hit = chains.conflict_prob([(2, 0), (1, 0)])
        self.assertAlmostEqual(hit["prob"], 1.0)
        self.assertEqual((hit["t_max_conf"], hit["pos_max_conf"]), (1, (1, 0)))
        self.assertEqual(chains.conflict_prob([(5, 5), (5, 6)])["prob"], 0.0)

    def test_two_step_chains(self):
        # a: (0,0) -> (1,0); the candidate: (1,0) -> (2,0); each moves on with probability 1/2 per step.
        # At step t, a is at (1,0) with probability 1 - 2^-t and the candidate still is with 2^-t; both
        # chains run until the end is reached with probability >= 0.99 (t = 1..7).
        hit = MarkovChains({"a": [(0, 0), (1, 0)]}, 0.5).conflict_prob([(1, 0), (2, 0)])
        per_step = [(1 - 0.5 ** t) * 0.5 ** t for t in range(1, 8)]
        self.assertAlmostEqual(hit["prob"], 1 - math.prod(1 - c for c in per_step))
        self.assertEqual((hit["t_max_conf"], hit["pos_max_conf"]), (1, (1, 0)))


class TestScheduledDelays(unittest.TestCase):
    def env(self, **config):
        tasks = [{"task_name": "never", "start_time": 10 ** 6, "waypoints": [(0.5, 0.5)]}]
        env = MAPDParallelEnv(grid_map(), tasks, agents=[{"name": "a", "start": (0.5, 0.5)}],
                              config={"horizon": 50, "observations": "none", **config})
        env.reset(seed=0)
        return env

    def test_held_at_its_ticks_while_moving(self):
        env = self.env(delay_times={"a": [2, 4]})
        path = [(0.5, 0.5), (1.5, 0.5), (2.5, 0.5), (3.5, 0.5), (4.5, 0.5)]
        xs = []
        for t in range(1, 8):
            env.step({"a": {"path": path} if t == 1 else {}})
            xs.append(env.poses["a"][0])
            self.assertEqual(env.world()["agents"]["a"]["delayed"], t in (2, 4) and t <= 5)
        self.assertEqual(xs, [1.5, 1.5, 2.5, 2.5, 3.5, 4.5, 4.5])

    def test_drawn_per_agent(self):
        env = self.env(n_delays_per_agent=3, delay_interval=20)
        self.assertEqual(len(env.delay_times["a"]), 3)
        self.assertTrue(all(1 <= t < 20 for t in env.delay_times["a"]))
        self.assertEqual(env.delay_times, self.env(n_delays_per_agent=3, delay_interval=20).delay_times)

    def test_random_delays_unchanged_without_a_schedule(self):
        def trace(**config):
            env = self.env(delay_probability=0.4, **config)
            path = [(0.5, 0.5)] + [(x + 0.5, 0.5) for x in range(1, 9)]
            out = []
            for t in range(12):
                env.step({"a": {"path": path} if t == 0 else {}})
                out.append(env.poses["a"])
            return out
        self.assertEqual(trace(), trace(n_delays_per_agent=0))


class TestPolicyDelayCounter(unittest.TestCase):
    def test_every_kth_delay_replans(self):
        policy = TokenPassingPolicy(grid_map(), [dict(AGENTS[0])], PARKING, k=2, replan_every_k_delays=True)
        seen = []
        policy.planner.time_forward = lambda t, positions, replan: seen.append(list(replan))
        policy.planner.token["agents"]["a0"] = [(0.5, 8.5), (0.5, 7.5), (0.5, 6.5), (0.5, 5.5)]
        world = {"t": 0, "new_tasks": [], "tasks": {}, "delayed": [],
                 "agents": {"a0": {"pose": (0.5, 8.5), "held": False, "delayed": True}}}
        for _ in range(4):
            policy.act({}, {"a0": {}}, world)
        self.assertEqual(seen, [[], ["a0"], [], ["a0"]])


if __name__ == "__main__":
    unittest.main()
