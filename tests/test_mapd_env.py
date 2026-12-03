"""The MAPD multi-agent environment (``path_planning.envs.mapd``): the PettingZoo API, task claims and
completion, low-level commands, the collision modes, episode ends, and Neural-ATTF driven through the
environment (as ``solve_mapd`` runs it), the env's task bookkeeping agreeing with the planner's."""

import os
import random
import unittest

import numpy as np
import pytest

from path_planning.agent import Agent  # noqa: E402
from path_planning.common.world.collision_checking.sweep.agent_shape import Rectangle  # noqa: E402
from path_planning.envs.mapd import MAPDParallelEnv  # noqa: E402
from path_planning.envs.mapd.policies import ContinuousNeuralATTFPolicy, GreedyPolicy, NeuralATTFPolicy  # noqa: E402
from path_planning.tasks import TaskGenerator  # noqa: E402
from path_planning.utils.checker import check_collision_bodies  # noqa: E402
from tests.test_neural_attf_shapes import RECT, _room_map  # noqa: E402

DISC = Agent.disc(0.3, 1.0)
FORK = Agent(Rectangle(0.7, 0.4), max_speed=0.5, type="forklift")


def _run(env, policy, seed=0):
    obs, infos = env.reset(seed=seed)
    while env.agents:
        obs, _, _, _, infos = env.step(policy.act(obs, infos, env.world()))
    return env


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map_ = _room_map()

    def _env(self, **config):
        agents = [{"name": "a", "start": (3.5, 3.5), "agent": DISC}, {"name": "b", "start": (9.5, 3.5), "agent": FORK}]
        tasks = [{"task_name": "t0", "start_time": 0, "waypoints": [(5.5, 5.5), (8.5, 5.5)]},
                 {"task_name": "fork", "start_time": 0, "waypoints": [(12.5, 8.5)], "types": ["forklift"]},
                 {"task_name": "late", "start_time": 3, "waypoints": [(4.5, 9.5)]}]
        return MAPDParallelEnv(self.map_, tasks, agents=agents, config={"horizon": 40, **config})

    def test_parallel_api(self):
        pytest.importorskip("pettingzoo")
        from pettingzoo.test import parallel_api_test
        parallel_api_test(self._env(), num_cycles=30)

    def test_path_action_completes_a_two_leg_task(self):
        env = self._env()
        env.reset(seed=0)
        path = [(3.5, 3.5), (4.5, 4.5), (5.5, 5.5), (6.5, 5.5), (7.5, 5.5), (8.5, 5.5)]
        _, rewards, _, _, infos = env.step({"a": {"claim": "t0", "path": path}})
        self.assertIsNone(infos["a"]["claim_error"])
        self.assertEqual(infos["a"]["consumed"], 1)               # one entry a tick (no via_t: by speed 1)
        for _ in range(3):
            env.step({})                                          # no action: keeps following the path
        _, rewards, _, _, infos = env.step({})
        self.assertEqual(infos["a"]["completed"], "t0")
        self.assertEqual(rewards["a"], 1.0)
        self.assertEqual(env.task_book.stats()["t0"]["completed"], 5)
        self.assertNotIn("a", env.task_book.claim_of)

    def test_pose_commands_are_capped_by_speed_and_complete_a_task(self):
        env = self._env()
        env.reset(seed=0)
        env.step({"b": {"claim": "fork", "pose": (12.5, 8.5)}})
        moved = sum((p - q) ** 2 for p, q in zip(env.poses["b"], (9.5, 3.5))) ** 0.5
        self.assertAlmostEqual(moved, 0.5)                        # the forklift's max_speed x dt
        done = None
        for _ in range(20):
            _, _, _, _, infos = env.step({"b": {"pose": (12.5, 8.5)}})
            done = done or infos["b"]["completed"]
        self.assertEqual(done, "fork")

    def test_velocity_command_and_static_check(self):
        env = self._env()
        env.reset(seed=0)
        env.step({"a": {"velocity": (3.0, 0.0)}})                 # capped at max_speed 1
        self.assertEqual(env.poses["a"], (4.5, 3.5))
        env.step({"a": {"pose": (4.5, 2.5)}})                    # the last free row of the room
        _, _, _, _, infos = env.step({"a": {"pose": (4.5, -3.0)}})  # into the wall below it
        self.assertTrue(infos["a"]["blocked"])
        self.assertEqual(env.poses["a"], (4.5, 2.5))

    def test_claim_rules(self):
        env = self._env()
        env.reset(seed=0)
        _, _, _, _, infos = env.step({"a": {"claim": "fork"}, "b": {"claim": "t0"}})
        self.assertIn("forklift", infos["a"]["claim_error"])      # an amr may not take the forklift task
        self.assertIsNone(infos["b"]["claim_error"])
        _, _, _, _, infos = env.step({"a": {"claim": "t0"}})
        self.assertIn("claimed by 'b'", infos["a"]["claim_error"])
        _, _, _, _, infos = env.step({"a": {"claim": "late"}})    # at t = 2: not released before t = 3
        self.assertIn("unknown task", infos["a"]["claim_error"])
        _, _, _, _, infos = env.step({"a": {"claim": "late"}})
        self.assertIsNone(infos["a"]["claim_error"])
        _, _, _, _, infos = env.step({"a": {"claim": 7}})          # gym form: index beyond the observation
        self.assertIn("observation", infos["a"]["claim_error"])

    def test_gym_action_form(self):
        env = self._env()
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs["a"]["tasks"][0, -1], 1.0)           # t0 visible to a; the forklift task is not
        self.assertEqual(obs["a"]["tasks"][1, -1], 0.0)
        env.step({"a": {"mode": 1, "target": (4.5, 3.5), "velocity": (0.0, 0.0), "claim": 1}})
        self.assertEqual(env.poses["a"], (4.5, 3.5))
        self.assertEqual(env.task_book.claim_of["a"], "t0")

    def test_truncated_at_the_horizon(self):
        env = self._env(horizon=3)
        env.reset(seed=0)
        for _ in range(2):
            _, _, term, trunc, _ = env.step({})
            self.assertFalse(trunc["a"] or term["a"])
        _, _, term, trunc, _ = env.step({})
        self.assertTrue(trunc["a"] and not term["a"])
        self.assertEqual(env.agents, [])

    def test_render_rgb_array_and_save_frames(self):
        import matplotlib
        matplotlib.use("Agg")
        from path_planning.envs.mapd import save_frames
        agents = [{"name": "a", "start": (3.5, 3.5), "agent": DISC},
                  {"name": "b", "start": (9.5, 3.5), "agent": FORK.replace(clearance=0.1)},
                  {"name": "c", "start": (3.5, 8.5)}]                    # no body: drawn as a small disc
        tasks = [{"task_name": "t0", "start_time": 0, "waypoints": [(5.5, 5.5), (8.5, 5.5)]}]
        env = MAPDParallelEnv(self.map_, tasks, agents=agents, parking=[(1.5, 1.5)], config={"horizon": 5},
                              render_mode="rgb_array", render_kwargs={"trail": 3})
        env.reset(seed=0)
        frames = [env.render()]
        env.step({"a": {"claim": "t0", "path": [(4.5, 4.5), (5.5, 5.5)]}})
        frames.append(env.render())
        self.assertEqual(frames[0].ndim, 3)
        self.assertEqual(frames[0].shape, frames[1].shape)
        self.assertEqual(frames[0].dtype, np.uint8)
        self.assertFalse(np.array_equal(frames[0], frames[1]))       # the agent moved
        renderer = env._renderer
        env.close()
        self.assertIsNone(renderer.vis)
        self.assertIsNone(MAPDParallelEnv(self.map_, tasks, agents=agents).render())   # no render_mode
        with pytest.raises(ValueError):
            MAPDParallelEnv(self.map_, tasks, agents=agents, render_mode="ansi")
        world = env.world()
        self.assertEqual(world["n_collisions"], 0)
        self.assertEqual(len(env.trail("a")), env.t + 1)
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "run.gif")
            save_frames(frames, path, fps=5)
            self.assertGreater(os.path.getsize(path), 0)

    def test_the_backend_decides_the_collision_mode(self):
        from path_planning.envs.mapd import KinematicBackend
        tasks = [{"task_name": "t0", "start_time": 0, "waypoints": [(5.5, 5.5)]}]
        agents = [{"name": "a", "start": (3.5, 3.5), "agent": DISC}]
        env = MAPDParallelEnv(self.map_, tasks, agents=agents, backend=KinematicBackend(self.map_, "report"))
        self.assertEqual(env.config["collision_mode"], "report")
        with pytest.raises(ValueError):
            MAPDParallelEnv(self.map_, tasks, agents=agents, config={"collision_mode": "terminate"},
                            backend=KinematicBackend(self.map_, "hold"))


class TestCollisionModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.map_ = _room_map()

    def _head_on(self, mode):
        agents = [{"name": "a", "start": (5.5, 7.5), "agent": DISC}, {"name": "b", "start": (9.5, 7.5), "agent": DISC}]
        env = MAPDParallelEnv(self.map_, [{"task_name": "t", "start_time": 0, "waypoints": [(15.5, 7.5)]}],
                              agents=agents, config={"collision_mode": mode, "horizon": 10})
        env.reset(seed=0)
        line = [(x + 0.5, 7.5) for x in range(5, 10)]
        actions = {"a": {"path": line}, "b": {"path": line[::-1]}}
        out = []
        while env.agents:
            out.append(env.step(actions))
            actions = {}
        return env, out

    def test_hold_keeps_the_bodies_apart(self):
        env, out = self._head_on("hold")
        self.assertTrue(any(infos["a"]["held"] for *_, infos in out))
        self.assertEqual(env.n_collisions, 0)
        self.assertEqual(check_collision_bodies(env.schedule(), {"a": DISC, "b": DISC}, self.map_, verbose=False), {})

    def test_report_counts_and_penalises(self):
        env, out = self._head_on("report")
        self.assertGreater(env.n_collisions, 0)
        self.assertTrue(any(rewards["a"] < 0 for _, rewards, *_ in out))
        self.assertTrue(env.summary()["collision"])
        self.assertEqual(len(out), 10)                            # runs to the horizon

    def test_terminate_ends_the_episode(self):
        env, out = self._head_on("terminate")
        _, _, term, _, infos = out[-1]
        self.assertTrue(term["a"])
        self.assertEqual(infos["a"]["collided_with"], ["b"])
        self.assertLess(len(out), 10)


class TestNeuralATTFThroughTheEnv(unittest.TestCase):
    """The instance of ``test_neural_attf_shapes.TestEndToEnd`` through the environment with
    ``ContinuousNeuralATTFPolicy`` (bodies, SIPP) and ``NeuralATTFPolicy`` (points, the grid planner): every task completes without overlap, and the env and the planner agree on which
    task finished when (the env counts a task done on arrival, the planner at its next tick)."""

    STARTS = [(3.5, 3.5), (17.5, 3.5), (3.5, 11.5), (17.5, 11.5)]
    PARKING = STARTS + [(10.5, 2.5), (10.5, 12.5)]
    TASKS = [
        {"task_name": "t0", "start_time": 0, "waypoints": [(4.5, 7.5), (16.5, 7.5)]},
        {"task_name": "t1", "start_time": 0, "waypoints": [(16.5, 8.5), (4.5, 8.5)]},
        {"task_name": "t2", "start_time": 1, "waypoints": [(10.5, 4.5), (10.5, 10.5)]},
        {"task_name": "t3", "start_time": 2, "waypoints": [(11.5, 10.5), (11.5, 4.5)]},
    ]

    def _compare(self, bodies, delay=0.0, dt=1.0):
        """``bodies``: the fleet's bodies (SIPP), or None for point particles (the grid planner)."""
        map_ = _room_map(max(b.reach for b in bodies) if bodies else 0.0)
        agents = [{"name": f"a{i}", "start": s, **({"agent": bodies[i % len(bodies)]} if bodies else {})}
                  for i, s in enumerate(self.STARTS)]
        env = MAPDParallelEnv(map_, self.TASKS, agents=agents, parking=self.PARKING,
                              config={"dt": dt, "delay_probability": delay, "horizon": 150})
        if bodies:
            policy = ContinuousNeuralATTFPolicy(map_, agents, self.PARKING, heuristic_type="manhattan",
                                                timestep_duration=dt)
        else:
            policy = NeuralATTFPolicy(map_, agents, self.PARKING, heuristic_type="manhattan")
        _run(env, policy, seed=3)
        self.assertEqual(env.task_book.completed, len(self.TASKS))
        # The planner sees a completion at its next tick, which the ended episode no longer runs for the
        # tasks done on the last one: every task it counted, it counted one tick after the env.
        planner_times = policy.planner.get_completed_tasks_times()
        self.assertTrue(planner_times)
        for task, t in planner_times.items():
            self.assertEqual(env.task_book.done_at[task], t - 1, task)
        summary = env.summary()
        self.assertFalse(summary["collision"])
        self.assertTrue(summary["success"])

    def test_rectangles_on_sipp(self):
        self._compare([RECT])

    def test_mixed_fleet_with_delays_and_long_ticks(self):
        self._compare([RECT, DISC], delay=0.1, dt=2.0)

    def test_points_on_the_grid_planner(self):
        self._compare(None)
        self._compare(None, delay=0.1)

    def test_the_grid_planner_is_for_points_on_a_grid(self):
        from tests.test_collision_sweep_api import build

        agents = [{"name": "a0", "start": self.STARTS[0], "agent": DISC}]
        with self.assertRaisesRegex(ValueError, "continuous_neural_attf"):       # a body
            NeuralATTFPolicy(_room_map(), agents, self.PARKING)
        prm = build("shapely")
        with self.assertRaisesRegex(ValueError, "continuous_neural_attf"):       # a continuous roadmap
            NeuralATTFPolicy(prm, [{"name": "a0", "start": tuple(prm.nodes[0].current)}], [])


class TestGeneratorAndGreedy(unittest.TestCase):
    def _greedy(self, mode):
        types = {"amr": DISC, "forklift": FORK}
        gen = TaskGenerator({"agents": {"amr": 2, "forklift": 1},
                             "tasks": {"p": {"goals": [[5.5, 9.5], [15.5, 9.5]], "types": ["forklift"]},
                                       "q": [[6.5, 4.5], [14.5, 4.5]], "r": [12.5, 11.5]},
                             "mode": "repeated", "count": 2, "frequency": 0.2}, types, random.Random(1))
        map_ = _room_map(FORK.reach)
        env = MAPDParallelEnv(map_, gen, config={"horizon": 300, "collision_mode": mode})
        return env, GreedyPolicy(map_)

    def test_generator_fleet_repeated_tasks_and_greedy_policy(self):
        env, policy = self._greedy("report")
        _run(env, policy, seed=0)
        summary = env.summary({"policy": "greedy"})
        self.assertEqual(summary["target_tasks"], 6)
        self.assertEqual(summary["completed_tasks"], 6)
        self.assertTrue(summary["success"] is False or env.n_collisions == 0)
        self.assertTrue(all(s["agent"] == "agent2" for n, s in summary["task_stats"].items() if n.startswith("p")))
        # an episode is reproducible, and the generator is not used up by it
        first = env.schedule()
        _run(env, policy, seed=0)
        self.assertEqual(env.schedule(), first)

    def test_vectorized_observations_match_build(self):
        """``ObservationBuilder`` (what the env uses) gives ``observations.build``'s values and visible
        tasks at every tick: bodies, a type-restricted task, claims, ties, small K / M."""
        from path_planning.envs.mapd import observations
        env, policy = self._greedy("report")
        env.k_tasks, env.m_agents = 2, 1
        obs, infos = env.reset(seed=0)
        checked = 0
        while env.agents:
            unclaimed = env.task_book.unclaimed()
            for name in env.agents:
                ref, visible = observations.build(env, name, unclaimed)
                self.assertEqual(env.visible[name], visible)
                for key in ref:
                    np.testing.assert_allclose(obs[name][key], ref[key], rtol=0, atol=1e-6)
                checked += 1
            obs, _, _, _, infos = env.step(policy.act(obs, infos, env.world()))
        self.assertGreater(checked, 50)

    def test_observations_none(self):
        env, policy = self._greedy("report")
        full = _run(env, policy, seed=0).schedule()
        env2, policy2 = self._greedy("report")
        env2.config["observations"] = "none"
        obs, _ = env2.reset(seed=0)
        self.assertTrue(all(o is None for o in obs.values()))
        self.assertEqual(_run(env2, policy2, seed=0).schedule(), full)
        with self.assertRaises(ValueError):
            MAPDParallelEnv(_room_map(), [{"task_name": "t", "start_time": 0, "waypoints": [(5.5, 5.5)]}],
                            agents=[{"name": "a", "start": (3.5, 3.5)}], config={"observations": "some"})

    def test_greedy_under_hold_never_overlaps(self):
        env, policy = self._greedy("hold")              # uncoordinated agents may deadlock, but never touch
        _run(env, policy, seed=0)
        self.assertFalse(env.summary()["collision"])
        self.assertEqual(env.n_collisions, 0)


if __name__ == "__main__":
    unittest.main()
