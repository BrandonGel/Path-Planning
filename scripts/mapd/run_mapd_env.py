"""Run a policy in the MAPD multi-agent environment (``path_planning.envs.mapd``).

::

    python scripts/mapf/run_mapd_env.py --tasks config/tasks.yaml --agents config/agents.yaml \\
        [--map path_planning/maps/2d/2d_mapd.yaml] [--policy neural_attf|greedy] \\
        [--collision-mode hold|report|terminate] [--delay 0.0] [--horizon 2000] [--seed 42] [--gif] [--render]

The fleet and the task stream come from the tasks file (agent types from the agents file; none: point
particles), the parking spots from the map's ``non_task_endpoints``. Writes the solution summary to
``path_planning/maps/2d/mapd_env/solution_<tasks>_<policy>.yaml`` (and, with ``--gif``, a GIF of the env's frames:
each agent's real footprint, rotated to its heading). ``--render`` shows
the episode in a live window (closing it lets the run finish without drawing). For stepping, a video of the env's
own frames, snapshots or appearance options, use ``render_mapd_env.py`` (same scenario arguments).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_PROJECT_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_neural_attf import DEFAULT_MAP_YAML, _make_map_mapd, _to_native_yaml  # noqa: E402

from path_planning.envs.mapd import MAPDParallelEnv  # noqa: E402
from path_planning.envs.mapd.policies import GreedyPolicy, NeuralATTFPolicy  # noqa: E402
from path_planning.tasks import TaskGenerator  # noqa: E402
from path_planning.utils.util import points_to_roadmap_frame, set_global_seed, write_to_yaml  # noqa: E402


def add_scenario_args(ap) -> None:
    """The arguments that pick the scenario (map, fleet, tasks, policy, env config)."""
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--agents", default=None)
    ap.add_argument("--map", default=DEFAULT_MAP_YAML)
    ap.add_argument("--policy", choices=("neural_attf", "greedy"), default="neural_attf")
    ap.add_argument("--collision-mode", choices=("hold", "report", "terminate"), default="hold")
    ap.add_argument("--delay", type=float, default=0.0, help="per-tick probability an agent is held")
    ap.add_argument("--horizon", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--continuous", action="store_true", help="continuous roadmap (default: grid)")


def build(args):
    """``(env, policy, obs, infos, road_map)`` for the scenario in ``args`` (``add_scenario_args``), reset."""
    set_global_seed(args.seed)
    discrete = not args.continuous
    generator = TaskGenerator.from_yaml(args.tasks, args.agents, seed=args.seed)
    map_, agents, mapd, _, road_map = _make_map_mapd(args.map, discrete, generator.reach(),
                                                     register_task_endpoints=not discrete, generator=generator)
    parking = points_to_roadmap_frame(map_, mapd["non_task_endpoints"])
    map_.set_endpoints(pickups=generator.goal_points(), deliveries=[], parking=parking)

    env = MAPDParallelEnv(map_, generator, agents=agents, parking=parking,
                          config={"horizon": args.horizon, "collision_mode": args.collision_mode,
                                  "delay_probability": args.delay, "seed": args.seed})
    obs, infos = env.reset(seed=args.seed)
    if args.policy == "neural_attf":
        bodied = generator.agent_types is not None
        policy = NeuralATTFPolicy(map_, env.fleet, parking, heuristic_type="manhattan" if discrete else "euclidean",
                                  low_level="sipp" if bodied else "grid")
    else:
        policy = GreedyPolicy(map_)
    return env, policy, obs, infos, road_map


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scenario_args(ap)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--render", action="store_true", help="show the episode in a live window")
    ap.add_argument("--out", default="path_planning/maps/2d/mapd_env")
    args = ap.parse_args(argv)

    env, policy, obs, infos, _ = build(args)
    os.makedirs(args.out, exist_ok=True)
    tag = f"{os.path.splitext(os.path.basename(args.tasks))[0]}_{policy.name}"
    renderer = video = None
    if args.render or args.gif:
        from path_planning.envs.mapd import FrameRecorder, MAPDRenderer
        renderer = MAPDRenderer(env, "human" if args.render else "rgb_array", fps=env.metadata["render_fps"],
                                on_close="offscreen")
        gif = os.path.join(args.out, f"mapd_env_{tag}.gif")
        video = FrameRecorder(gif, fps=env.metadata["render_fps"]) if args.gif else None

    def draw():
        if renderer is None or not (renderer.live or video is not None):
            return 0.0
        t0 = time.perf_counter()
        img = renderer.render(frame=video is not None)
        if video is not None:
            video.add(img)
        return time.perf_counter() - t0

    drawing = draw()
    st = time.perf_counter()
    total = 0.0
    while env.agents:
        obs, rewards, _, _, infos = env.step(policy.act(obs, infos, env.world()))
        total += sum(rewards.values())
        drawing += draw()
    extra = {"policy": policy.name, "runtime": time.perf_counter() - st - drawing,     # excludes drawing
             "return": total,
             "map_yaml": args.map, "tasks_yaml": args.tasks, "agents_yaml": args.agents}
    if hasattr(policy, "stats"):
        extra.update(policy.stats())
    summary = env.summary(extra)
    print(f"{policy.name}: completed {summary['completed_tasks']}/{summary['target_tasks']} tasks in "
          f"{summary['steps']} ticks | collisions during the run {summary['collisions_during_run']} | "
          f"schedule collision {summary['collision']} | return {total:.2f} | {summary['runtime']:.2f}s")

    path = os.path.join(args.out, f"solution_{tag}.yaml")
    write_to_yaml(_to_native_yaml(summary), path)
    print(f"  saved {path}")
    if video is not None:
        video.close()
        print(f"  saved {gif} ({video.n} frames)")
    if renderer is not None:
        if renderer.live:                 # keep the last frame up until the window is closed
            import matplotlib.pyplot as plt
            plt.ioff()
            plt.show()
        renderer.close()
    env.close()
    return summary


if __name__ == "__main__":
    main()
