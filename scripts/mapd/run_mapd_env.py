"""Run a policy in the MAPD multi-agent environment (``path_planning.envs.mapd``).

::

    python scripts/mapd/run_mapd_env.py --tasks config/tasks.yaml --agents config/agents.yaml \\
        [--map path_planning/maps/2d/2d_mapd.yaml] [--policy neural_attf|continuous_neural_attf|token_passing|cplp|greedy] \\
        [--collision-mode hold|report|terminate] [--delay 0.0] [--horizon 2000] [--seed 42] [--gif] [--render]

    # a converted Kiva instance: its own agents, 500 random tasks between its task endpoints
    python scripts/mapd/run_mapd_env.py --map path_planning/maps/kiva_map/kiva-10-500-5.yaml \\
        --random-tasks 500 --task-freq 0.5 --no-inflate --horizon 5000

    # Lodz97's k-TP on it, with 10 scheduled delays per agent
    python scripts/mapd/run_mapd_env.py --map path_planning/maps/kiva_map/kiva-20-500-5.yaml \\
        --random-tasks 500 --no-inflate --horizon 5000 --policy token_passing --k 1 --n-delays-per-agent 10

The fleet and the task stream come from the tasks file (agent types from the agents file; none: point
particles), or, without ``--tasks``, from the map file: its ``agents`` (``--agent-type`` with ``--agents`` gives
them a body) and ``--random-tasks`` pickup -> delivery tasks drawn between its ``map.task_endpoints`` (as
``convert_map_files.py`` writes them), released ``--task-freq`` per tick. The parking spots are the map's
``non_task_endpoints``. Writes the solution summary to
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

from path_planning.agent.agent_types import load_agent_types  # noqa: E402
from path_planning.envs.mapd import MAPDParallelEnv  # noqa: E402
from path_planning.envs.mapd.policies import (ContinuousNeuralATTFPolicy, CPLPPolicy, GreedyPolicy,  # noqa: E402
                                              NeuralATTFPolicy, TokenPassingPolicy)
from path_planning.tasks import TaskGenerator  # noqa: E402
from path_planning.utils.util import (points_to_roadmap_frame, read_mapd_from_yaml, set_global_seed,  # noqa: E402
                                      write_to_yaml)


def add_scenario_args(ap) -> None:
    """The arguments that pick the scenario (map, fleet, tasks, policy, env config)."""
    ap.add_argument("--tasks", default=None, help="fleet + task stream file (e.g. config/tasks.yaml)")
    ap.add_argument("--agents", default=None, help="agent types file (e.g. config/agents.yaml); none: point particles")
    ap.add_argument("--map", default=DEFAULT_MAP_YAML)
    ap.add_argument("--random-tasks", type=int, default=None,
                    help="without --tasks: the map's agents and this many tasks between its task_endpoints")
    ap.add_argument("--task-freq", type=float, default=0.5, help="--random-tasks released per tick")
    ap.add_argument("--agent-type", default=None, help="--random-tasks with --agents: the map agents' type")
    ap.add_argument("--no-inflate", action="store_true",
                    help="do not inflate obstacles (point agents; keeps cells beside shelves, e.g. Kiva endpoints, free)")
    ap.add_argument("--observations", choices=("none", "full"), default="none",
                    help="per-agent observations (the shipped policies read none; full is slower)")
    ap.add_argument("--policy", choices=("neural_attf", "continuous_neural_attf", "token_passing", "cplp", "greedy"),
                    default="neural_attf",
                    help="neural_attf: grid, point particles; continuous_neural_attf: SIPP, for agents with bodies "
                         "(--agents) or a continuous roadmap (--continuous)")
    cp = ap.add_argument_group("cplp (Combrink et al.'s continuous-time prioritised planner; equal discs)")
    cp.add_argument("--cplp-radius", type=float, default=None, help="disc radius of point agents (bodies: theirs)")
    cp.add_argument("--cplp-speed", type=float, default=None, help="speed of point agents (default 1; bodies: theirs)")
    cp.add_argument("--cplp-delta", type=float, default=None,
                    help="how far ahead plans start (default max(N^1.5, 100) / 1000, as the original)")
    ap.add_argument("--preprocess-disk-collision", nargs="?", const="sweep", default=None, choices=("sweep", "exact"),
                    help="sweep the roadmap once for the fleet (equal disc bodies) before planning, as CPLP "
                         "preprocesses its graph; the plans are the same. 'exact': also the exact pairwise "
                         "intervals, which the SIPP low level then plans with (plans change: fewer waits)")
    tp = ap.add_argument_group("token_passing (Lodz97's TP / k-TP / p-TP; point agents, grid)")
    tp.add_argument("--k", type=int, default=0, help="k-TP: paths robust to k delays")
    tp.add_argument("--p-max", type=float, default=1.0, help="p-TP: largest conflict probability allowed")
    tp.add_argument("--pd", type=float, default=None, help="p-TP: the delay probability its chains assume")
    tp.add_argument("--p-iter", type=int, default=1, help="p-TP: re-plans allowed per path")
    tp.add_argument("--replan-every-k-delays", action="store_true", help="k-TP: re-plan an agent every k delays")
    tp.add_argument("--task-swaps", action="store_true",
                    help="TPTS: an idle agent may take a task whose agent has not reached its pickup yet")
    ap.add_argument("--encoder", default=None,
                    help="neural_attf, grid: a Neural A* checkpoint (e.g. logs/neural_attf/epoch=49-step=3200.ckpt) "
                         "whose U-Net guides the low-level A* (Neural STA*); none: plain STA*")
    ap.add_argument("--collision-mode", choices=("hold", "report", "terminate"), default="hold")
    ap.add_argument("--delay", type=float, default=0.0, help="per-tick probability an agent is held")
    ap.add_argument("--n-delays-per-agent", type=int, default=0,
                    help="scheduled delays: ticks drawn per agent (Lodz97's delay model)")
    ap.add_argument("--delay-interval", type=int, default=None,
                    help="scheduled delays are drawn from ticks 1 .. this - 1 (default: the horizon)")
    ap.add_argument("--horizon", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--continuous", action="store_true", help="continuous roadmap (default: grid)")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--render", action="store_true", help="show the episode in a live window")
    ap.add_argument("--out", default="path_planning/maps/2d/mapd_env")


def make_generator(args) -> TaskGenerator:
    """The fleet and task stream: ``--tasks`` (and ``--agents``), or the map's agents with ``--random-tasks``."""
    if args.tasks:
        if args.random_tasks:
            raise SystemExit("give --tasks or --random-tasks, not both")
        return TaskGenerator.from_yaml(args.tasks, args.agents, seed=args.seed)
    if not args.random_tasks:
        raise SystemExit("give --tasks FILE, or --random-tasks N for a map with task_endpoints and agents")
    mapd = read_mapd_from_yaml(args.map)
    ends, fleet = mapd["task_endpoints"], mapd["agents"]
    if not ends or not fleet:
        raise SystemExit(f"--random-tasks needs map.task_endpoints and agents in {args.map} "
                         "(convert_map_files.py writes them)")
    if args.agents and not args.agent_type:
        raise SystemExit("--random-tasks with --agents needs --agent-type (the map's agents have no type)")
    agents = [{"name": a["name"], "start": list(a["start"]), **({"type": args.agent_type} if args.agent_type else {})}
              for a in fleet]
    return TaskGenerator.generate(args.random_tasks, args.task_freq, endpoints=ends, agents=agents,
                                  agent_types=load_agent_types(args.agents) if args.agents else None, seed=args.seed)


def scenario_tag(args) -> str:
    """The output-name stem: the tasks file's name, or the map's with the random task count."""
    if args.tasks:
        return os.path.splitext(os.path.basename(args.tasks))[0]
    return f"{os.path.splitext(os.path.basename(args.map))[0]}_random{args.random_tasks}"


def build(args, generator: TaskGenerator | None = None):
    """``(env, policy, obs, infos, road_map)`` for the scenario in ``args`` (``add_scenario_args``), reset.
    ``generator``: the fleet and task stream (default: ``make_generator(args)``)."""
    set_global_seed(args.seed)
    discrete = not args.continuous
    generator = generator or make_generator(args)
    map_, agents, mapd, _, road_map = _make_map_mapd(args.map, discrete, generator.reach(),
                                                     register_task_endpoints=not discrete, generator=generator,
                                                     inflate=not args.no_inflate)
    parking = points_to_roadmap_frame(map_, mapd["non_task_endpoints"])
    map_.set_endpoints(pickups=generator.goal_points(), deliveries=[], parking=parking)

    env = MAPDParallelEnv(map_, generator, agents=agents, parking=parking,
                          config={"horizon": args.horizon, "collision_mode": args.collision_mode,
                                  "delay_probability": args.delay, "seed": args.seed,
                                  "n_delays_per_agent": args.n_delays_per_agent, "delay_interval": args.delay_interval,
                                  "observations": args.observations})
    obs, infos = env.reset(seed=args.seed)
    if args.preprocess_disk_collision:
        try:
            table = map_.preprocess_disk_collision([a.get("agent") for a in env.fleet],
                                                   exact=args.preprocess_disk_collision == "exact")
        except ValueError as error:
            raise SystemExit(f"--preprocess-disk-collision: {error} (--agents / --agent-type)")
        print(f"preprocess_disk_collision: {table} in {table.build_time:.2f} s, {table.nbytes / 1e6:.1f} MB")
    if args.policy == "neural_attf":
        if generator.agent_types is not None or args.continuous or args.preprocess_disk_collision == "exact":
            raise SystemExit("--policy neural_attf plans point particles on a grid: with --agents, --continuous or "
                             "--preprocess-disk-collision exact use --policy continuous_neural_attf")
        guidance = {}
        if args.encoder:
            from path_planning.multi_agent_planner.decentralized.neural_attf.encoder import load_encoder
            from path_planning.multi_agent_planner.decentralized.neural_attf.grid_overlay import GridOverlay
            encoder, device = load_encoder(args.encoder)
            guidance = {"encoder": encoder, "device": device, "grid_overlay": GridOverlay(map_)}
        policy = NeuralATTFPolicy(map_, env.fleet, parking, heuristic_type="manhattan", **guidance)
    elif args.policy == "continuous_neural_attf":
        if args.encoder:
            raise SystemExit("--encoder guides the grid planner: use --policy neural_attf")
        policy = ContinuousNeuralATTFPolicy(
            map_, env.fleet, parking, heuristic_type="manhattan" if discrete else "euclidean",
            exact_edges=args.preprocess_disk_collision == "exact")
    elif args.policy == "token_passing":
        if generator.agent_types is not None:
            raise SystemExit("--policy token_passing plans point agents only (leave out --agents)")
        if args.continuous:
            raise SystemExit("--policy token_passing plans on grids only (leave out --continuous)")
        policy = TokenPassingPolicy(map_, env.fleet, parking, k=args.k, p_max=args.p_max, pd=args.pd,
                                    p_iter=args.p_iter, replan_every_k_delays=args.replan_every_k_delays,
                                    task_swaps=args.task_swaps, seed=args.seed)
    elif args.policy == "cplp":
        policy = CPLPPolicy(map_, env.fleet, parking, radius=args.cplp_radius, speed=args.cplp_speed,
                            delta=args.cplp_delta, dt=env.dt, seed=args.seed)
    else:
        policy = GreedyPolicy(map_)
    return env, policy, obs, infos, road_map


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scenario_args(ap)
    args = ap.parse_args(argv)

    env, policy, obs, infos, _ = build(args)
    os.makedirs(args.out, exist_ok=True)
    tag = f"{scenario_tag(args)}_{policy.name}"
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
    service = [s["completed"] - s["released"] for s in summary["task_stats"].values()]
    print(f"{policy.name}: completed {summary['completed_tasks']}/{summary['target_tasks']} tasks in "
          f"{summary['steps']} ticks ({summary['completed_tasks'] / max(summary['steps'], 1):.3f} per tick, "
          f"mean service {sum(service) / max(len(service), 1):.1f} ticks) | collisions during the run "
          f"{summary['collisions_during_run']} | schedule collision {summary['collision']} | return {total:.2f} | "
          f"{summary['runtime']:.2f}s")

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
