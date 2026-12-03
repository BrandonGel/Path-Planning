"""MAPD dataset generation (``data_generation/mapd_dataset_generate`` + ``scripts/generate/run_mapd_generate``):
cases per roadmap type, the largest-agent reachability check, the task options, the saved collision table,
and a generated case replayed through the planners."""
import os
import sys
import tempfile
import unittest
from collections import Counter

import numpy as np
import yaml

from path_planning.agent import Agent
from path_planning.common.world.collision_checking.sweep.agent_shape import Rectangle
from path_planning.data_generation import mapd_dataset_generate as G
from path_planning.multi_agent_planner.mapf_solver import solve_mapd
from path_planning.tasks import TaskGenerator
from path_planning.utils.util import points_to_roadmap_frame, read_mapd_from_yaml
from tests.test_cbs_shapes import grid_map

TYPES = {"amr": {"shape": "disc", "size": 0.3, "max_speed": 1.0},
         "cart": {"shape": "rectangle", "size": [0.7, 0.4], "max_speed": 0.5}}
BASE = {"map": {"bounds": [[0, 20], [0, 20]], "obstacle_density": 0.08},
        "roadmap": {"num_samples": 200},
        "agents": {"types": {"types": TYPES}, "fleet": {"amr": 3, "cart": 1}},
        "locations": {"goals": 10},
        "tasks": {"count": 20, "frequency": 0.5, "per_release": 2, "waypoints": [2, 4],
                  "type_ratio": {"amr": 0.5, "cart": 0.25, "any": 0.25}}}


def config(**sections):
    out = {key: dict(value) if isinstance(value, dict) else value for key, value in BASE.items()}
    for key, value in sections.items():
        out[key] = {**out.get(key, {}), **value} if isinstance(value, dict) else value
    return out


class TestCase(unittest.TestCase):
    def test_a_case_per_roadmap_type(self):
        for kind in ("grid", "prm", "halton", "cdt", "rrg"):
            case, map_ = G.gen_mapd_case(config(roadmap={"road_map_type": kind}), 3)
            self.assertEqual(map_.use_discrete_space, kind == "grid", kind)
            self.assertEqual(case["roadmap"]["road_map_type"], kind)
            self.assertEqual(case["largest_agent"]["type"], "cart")
            starts = [a["start"] for a in case["agents"]]
            goals, parking = case["map"]["task_endpoints"], case["map"]["non_task_endpoints"]
            self.assertEqual((len(starts), len(goals), parking[:4]), (4, 10, starts), kind)
            self.assertEqual([a["type"] for a in case["agents"]], ["amr"] * 3 + ["cart"])
            # every location is a free roadmap node, more than touching distance (twice the largest reach)
            # from the others, by half a cell
            index = map_.pos_index_dict
            points = points_to_roadmap_frame(map_, starts + goals)
            self.assertTrue(all(tuple(p) in index and not map_.in_collision(tuple(p)) for p in points), kind)
            gap = 2 * case["largest_agent"]["reach"] + 0.5
            self.assertTrue(all(np.linalg.norm(np.subtract(p, q)) >= gap - 1e-9
                                for i, p in enumerate(points) for q in points[:i]), kind)
            G._check_reachable(map_, {"all": starts + goals}, "cart", case["largest_agent"]["reach"])        # (does not raise)

    def test_same_seed_same_case(self):
        a, b = (G.gen_mapd_case(config(), 5)[0] for _ in range(2))
        self.assertEqual(a, b)
        self.assertNotEqual(a["map"]["obstacles"], G.gen_mapd_case(config(), 6)[0]["map"]["obstacles"])

    def test_tasks_follow_the_spec(self):
        case, _ = G.gen_mapd_case(config(), 3)
        tasks, goals = case["tasks"], {tuple(g) for g in case["map"]["task_endpoints"]}
        self.assertEqual(len(tasks), 20)
        self.assertEqual(Counter((t.get("types") or ["any"])[0] for t in tasks), {"amr": 10, "cart": 5, "any": 5})
        for task in tasks:
            points = [tuple(p) for p in task["waypoints"]]
            self.assertTrue(2 <= len(points) <= 4 and len(set(points)) == len(points) and set(points) <= goals)
        self.assertEqual([t["start_time"] for t in tasks], [2 * (k // 2) for k in range(20)])   # 2 every 2 ticks

    def test_point_particles(self):
        case, _ = G.gen_mapd_case(config(agents={"types": None, "fleet": 3}, tasks={"type_ratio": None}), 3)
        self.assertEqual([sorted(a) for a in case["agents"]], [["name", "start"]] * 3)
        self.assertNotIn("agent_types", case)
        self.assertEqual(case["largest_agent"], {"type": None, "reach": 0.0})

    def test_settings_are_checked(self):
        for bad in ({"roadmap": {"road_map_type": "nope"}}, {"agents": {"fleet": {"tank": 1}}},
                    {"tasks": {"type_ratio": {"tank": 1.0}}}, {"tasks": {"waypoints": 40}}):
            with self.assertRaises(ValueError, msg=bad):
                G.gen_mapd_case(config(**bad), 3)
        with self.assertRaises(ValueError):
            G.merge_config({"mapp": {}})
        with self.assertRaises(ValueError):
            G.merge_config({"map": {"density": 0.1}})


class TestReachable(unittest.TestCase):
    def test_a_walled_off_location_is_named(self):
        map_ = grid_map()
        wall = [(4, y) for y in range(9)]
        left, right = [(1.5, 1.5), (2.5, 6.5)], [(7.5, 3.5)]
        cut = G._new_map(G.merge_config(config(map={"bounds": [[0, 9], [0, 9]]}, roadmap={"road_map_type": "grid"})))
        cut.set_obstacles(obstacles=np.array(wall))
        cut.inflate_obstacles(radius=0.0)
        cut.generateRandomNodes(generate_grid_nodes=True)
        cut.generate_roadmap("grid")
        G._check_reachable(map_, {"goal": left + right}, "amr", 0.3)                  # no wall: fine
        with self.assertRaisesRegex(G.UnreachableLocations, r"amr.*cannot reach goal \[7.5, 3.5\]"):
            G._check_reachable(cut, {"goal": left + right}, "amr", 0.3)
        with self.assertRaisesRegex(G.UnreachableLocations, "not on the roadmap"):
            G._check_reachable(cut, {"goal": [(4.5, 4.5)]}, "amr", 0.3)                # inside the wall

    def test_no_usable_case_is_an_error_after_the_redraws(self):
        dense = config(map={"obstacle_density": 0.5}, locations={"max_tries": 3})
        with self.assertRaisesRegex(ValueError, "no usable case in 3 draws"):
            G.gen_mapd_case(dense, 3)
        # the same map is fine for a fleet that needs less room
        few = config(map={"obstacle_density": 0.5}, locations={"goals": 2, "max_tries": 20},
                     agents={"types": None, "fleet": 1}, tasks={"type_ratio": None, "waypoints": 2})
        self.assertEqual(len(G.gen_mapd_case(few, 3)[0]["map"]["task_endpoints"]), 2)


class TestTaskOptions(unittest.TestCase):
    POINTS = [(x + 0.5, 3.5) for x in range(9)]

    def test_defaults_are_unchanged(self):
        plain = TaskGenerator.generate(8, 1.0, endpoints=self.POINTS, seed=4).task_pool
        self.assertEqual(TaskGenerator.generate(8, 1.0, endpoints=self.POINTS, seed=4, waypoints=2).task_pool, plain)
        self.assertTrue(all(len(t["goals"]) == 2 and t["types"] is None for t in plain))

    def test_waypoints_and_type_ratio(self):
        types = {"amr": Agent.disc(0.3, 1.0, type="amr"), "cart": Agent(Rectangle(0.7, 0.4), 0.5, type="cart")}
        stream = TaskGenerator.generate(7, 1.0, endpoints=self.POINTS, agents={"amr": 1, "cart": 1}, agent_types=types,
                                        waypoints=(1, 3), type_ratio={"amr": 2, "cart": 1}, seed=1)
        self.assertEqual(Counter(t["types"][0] for t in stream.task_pool), {"amr": 5, "cart": 2})   # 4.67 / 2.33
        self.assertTrue(all(1 <= len(t["goals"]) <= 3 for t in stream.task_pool))
        for bad in ({"waypoints": 0}, {"waypoints": (3, 2)}, {"waypoints": 10}, {"type_ratio": {"amr": -1}}):
            with self.assertRaises(ValueError, msg=bad):
                TaskGenerator.generate(3, 1.0, endpoints=self.POINTS, **bad)


class TestDataset(unittest.TestCase):
    DISCS = config(agents={"types": {"types": TYPES}, "fleet": {"amr": 3}}, locations={"goals": 8},
                   tasks={"count": 8, "type_ratio": None, "waypoints": 2},
                   collision_table={"enabled": True, "exact": True}, num_cases=2)

    def test_written_cases_load_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            reports = G.generate_mapd_cases(folder, self.DISCS)
            self.assertEqual([r["case"] for r in reports], ["case_0", "case_1"])
            root = G.case_root(folder, self.DISCS)
            self.assertTrue((root / "config.yaml").exists())
            case_dir = root / "case_0"
            raw = read_mapd_from_yaml(str(case_dir / "input.yaml"))
            self.assertEqual((len(raw["agents"]), len(raw["tasks"]), len(raw["task_endpoints"])), (3, 8, 8))
            self.assertTrue(all(r["kept"] for r in G.generate_mapd_cases(folder, self.DISCS)))     # nothing redone

            loaded = G.load_mapd_case(case_dir)
            self.assertEqual(loaded["tables"], ["disk_table_r0.6_v1_exact.npz"])
            table = loaded["map_"].collision_sweep.disk_table(0.6, 1.0)
            self.assertTrue(table is not None and table.exact)
            # the table read from disk is the one a fresh build gives
            fresh = G.load_mapd_case(case_dir, load_tables=False)
            built = fresh["map_"].preprocess_disk_collision(loaded["agents"][0]["agent"], exact=True)
            for a, b in list(built._move_index)[::29]:
                for x, y in zip(sum(table.move(a, b), ()) + table.move_departures(a, b),
                                sum(built.move(a, b), ()) + built.move_departures(a, b)):
                    np.testing.assert_array_equal(x, y)
            # a table of another roadmap is refused
            other = G.load_mapd_case(root / "case_1", load_tables=False)["map_"]
            with self.assertRaisesRegex(ValueError, "another roadmap"):
                other.load_disk_collision(str(G.graph_file(case_dir, "prm").parent / loaded["tables"][0]))

            run = lambda case: solve_mapd(case["map_"], case["agents"], case["tasks"], case["parking"],
                                          {"mapf_solver_name": "continuous_neural_attf", "horizon": 600,
                                           "sipp_exact_edges": True})
            with_table, without = run(loaded), run(G.load_mapd_case(case_dir, load_tables=False))
            self.assertEqual(with_table["completed_tasks"], 8)
            self.assertFalse(with_table["collision"])
            self.assertEqual(with_table["schedule"], without["schedule"])

    def test_the_collision_table_is_for_equal_discs(self):
        with tempfile.TemporaryDirectory() as folder:
            mixed = config(collision_table={"enabled": True})
            with self.assertRaisesRegex(ValueError, "discs of one size"):
                G.generate_mapd_cases(folder, mixed)
            self.assertEqual(os.listdir(folder), [])                                   # checked before writing

    def test_the_script_writes_over_the_settings_file(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "generate"))
        import run_mapd_generate as script

        with tempfile.TemporaryDirectory() as folder:
            settings = os.path.join(folder, "gen.yaml")
            with open(settings, "w") as f:
                yaml.safe_dump(config(), f)
            args = ["-cfg", settings, "-s", os.path.join(folder, "out"), "-n", "1", "-rmt", "grid", "-d", "0.05",
                    "--points", "3", "--goals", "6", "--tasks", "5", "--waypoints", "3", "-seed", "9"]
            cfg = script.config_from(script.parse_args(args))
            self.assertEqual((cfg["roadmap"]["road_map_type"], cfg["map"]["obstacle_density"], cfg["agents"]["fleet"],
                              cfg["tasks"]["waypoints"], cfg["tasks"]["type_ratio"], cfg["seed"]),
                             ("grid", 0.05, 3, 3, None, 9))
            self.assertEqual(cfg["map"]["bounds"], [[0, 20], [0, 20]])                 # not given: the file's
            script.main(args)
            case = G.load_mapd_case(G.case_root(cfg["path"], cfg) / "case_0")
            self.assertTrue(case["map_"].use_discrete_space)
            summary = solve_mapd(case["map_"], case["agents"], case["tasks"], case["parking"], {"horizon": 600})
            self.assertEqual((summary["mapf_solver_name"], summary["completed_tasks"]), ("neural_attf", 5))


if __name__ == "__main__":
    unittest.main()
