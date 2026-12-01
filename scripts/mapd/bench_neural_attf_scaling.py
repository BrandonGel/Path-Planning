"""Speed of Neural-ATTF (grid, point particles) in ``MAPDParallelEnv`` as the fleet grows.

Maps (``--maps``):

- ``kiva`` (default): the Kiva warehouse of the lifelong MAPF / MAPD literature (``kiva.map`` of RHCR,
  Li et al. 2021: 33 x 46, 240 shelf cells ``@``, 480 task endpoints ``e`` beside them, 192 robot home cells
  ``r``). Counts up to ``--kiva-max`` (50) run on it as is; larger counts on the same layout scaled up
  (more shelf groups and blocks, ``kiva_layout``) so the agent density matches the original at
  ``--kiva-max`` agents (or ``--density``), with at least one home cell per agent. ``--kiva-file`` checks a
  downloaded ``kiva.map`` against the generated layout and uses it.
- ``synthetic``: a generated warehouse spaced for the default obstacle inflation (``warehouse``).

Each agent starts on a home / parking cell; ``--tasks-per-agent`` x N pickup -> delivery tasks between
random endpoints are released ``N / --release-div`` per tick until all are out, and the run ends when all
are done (or at ``--horizon`` / ``--time-limit``). On the Kiva maps obstacles are not inflated (a point agent
occupies its cell, so the endpoints beside the shelves are usable, as in the original benchmark).

::

    python scripts/mapf/bench_neural_attf_scaling.py --agents 10 20 30 40 50 100 200 300 400 500 \\
        [--maps kiva|synthetic] [--kiva-file kiva.map] [--tasks-per-agent 2] [--jobs 10] [--time-limit 3600]

Each count runs in its own process (``--jobs`` at a time, single-threaded). Prints a table and writes
``results.yaml`` (and the maps / task files) to ``--out``.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import subprocess
import sys
import time

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for p in (_PROJECT_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

SHELF = 8          # shelf cells per block
GAP = 3            # crossing aisle between blocks (only its middle column is usable: see ``warehouse``)


def warehouse(n_agents: int, density: float):
    """``(width, height, obstacles, endpoints, parking)`` (cell indices) for about ``n_agents / density``
    usable cells. On the grid a point agent may not stand next to an obstacle (diagonals included: the
    roadmap inflates obstacles by one cell), so rows repeat every 6 (y % 6): 0 traffic lane, 1 endpoints,
    2 unusable, 3 shelves, 4 unusable, 5 endpoints; crossing aisles are 3 wide (the middle one usable).
    Parking columns on both sides alternate with traffic columns."""
    side = math.sqrt(n_agents / density)
    k = max(1, round((side - 1) / 6))
    height = 6 * k + 1
    c = max(1, math.ceil(n_agents / (2 * height)))            # parking columns per side
    period = SHELF + GAP
    m = max(1, round((side - 4 * c - GAP) / period))           # shelf blocks per row
    inner = period * m + GAP
    width = 4 * c + inner
    x0 = 2 * c
    obstacles, endpoints = [], []
    for y in range(height):
        for xi in range(inner):
            on_shelf = xi % period >= GAP
            if y % 6 == 3 and on_shelf:
                obstacles.append((x0 + xi, y))
            elif y % 6 in (1, 5) and on_shelf:
                endpoints.append((x0 + xi, y))
    parking = [(x, y) for y in range(height) for x in list(range(0, 2 * c, 2)) + list(range(width - 1, width - 1 - 2 * c, -2))]
    return width, height, obstacles, endpoints, parking


def usable_cells(width, height, obstacles) -> int:
    """Cells a point agent may stand on: not an obstacle nor next to one (8-neighbourhood)."""
    blocked = {(x + dx, y + dy) for x, y in obstacles for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    return sum(1 for x in range(width) for y in range(height) if (x, y) not in blocked)


KIVA_URL = "https://raw.githubusercontent.com/Jiaoyang-Li/RHCR/master/maps/kiva.map"
KIVA_GROUPS, KIVA_BLOCKS = 8, 3      # the original: 8 shelf groups (rows) x 3 shelf blocks


def kiva_layout(groups: int = KIVA_GROUPS, blocks: int = KIVA_BLOCKS) -> list:
    """The Kiva warehouse as text rows (top first): ``.`` free, ``@`` shelf, ``e`` endpoint, ``r`` home.
    ``groups`` shelf groups (``eee / @@@ / eee`` rows of ``blocks`` 10-cell blocks, a traffic row between
    groups) with ``.rr.rr.`` home columns on both sides; (8, 3) is RHCR's ``kiva.map``."""
    def row(cell):
        return ".rr.rr." + ".".join([cell * 10] * blocks) + ".rr.rr."
    width = len(row("e"))
    rows = ["." * width]
    for _ in range(groups):
        rows += [row("e"), row("@"), row("e"), "." * width]
    return rows


def read_kiva_file(path: str) -> list:
    """The grid rows of an RHCR ``.map`` file (header: ``rows,cols``, endpoints, agents, max time)."""
    with open(path) as f:
        lines = [line.rstrip("\n") for line in f]
    n_rows, n_cols = (int(v) for v in lines[0].split(","))
    rows = lines[4:4 + n_rows]
    if len(rows) != n_rows or any(len(r) != n_cols or set(r) - set(".@er") for r in rows):
        raise ValueError(f"{path}: not an RHCR grid of {n_rows} x {n_cols} cells of . @ e r")
    return rows


def kiva_cells(rows):
    """``(width, height, obstacles, endpoints, homes)`` (cell indices, y up) of Kiva text rows."""
    height, width = len(rows), len(rows[0])
    cells = {"@": [], "e": [], "r": []}
    for i, line in enumerate(rows):
        for x, ch in enumerate(line):
            if ch in cells:
                cells[ch].append((x, height - 1 - i))
    return width, height, cells["@"], cells["e"], cells["r"]


def kiva_scaled(n_agents: int, density: float):
    """The Kiva layout with enough groups / blocks for ``n_agents`` at ``density`` agents per free cell
    (and a home per agent), the closest to the original's aspect ratio among the sizes that fit."""
    target = n_agents / density
    aspect0 = len(kiva_layout()[0]) / len(kiva_layout())
    best = None
    for groups in range(max(1, math.ceil(n_agents / 24)), 200):
        height = 4 * groups + 1
        for blocks in range(1, 200):
            width = 14 + 11 * blocks - 1
            free = width * height - 10 * blocks * groups
            if free < target:
                continue
            score = (free / target - 1) + abs(math.log((width / height) / aspect0))
            if best is None or score < best[0]:
                best = (score, groups, blocks)
            break
    return kiva_layout(best[1], best[2])


def make_scenario(n: int, args, out: str):
    """Write the map and tasks files for ``n`` agents; returns their paths and the map facts."""
    rng = random.Random(args.seed + n)
    if args.maps == "kiva":
        if n <= args.kiva_max:
            rows = read_kiva_file(args.kiva_file) if args.kiva_file else kiva_layout()
        else:
            rows = kiva_scaled(n, args.density or args.kiva_max / _kiva_free())
        width, height, obstacles, endpoints, parking = kiva_cells(rows)
        usable = width * height - len(obstacles)
        name = f"kiva_{n}"
    else:
        width, height, obstacles, endpoints, parking = warehouse(n, args.density or 0.05)
        usable = usable_cells(width, height, obstacles)
        name = f"warehouse_{n}"
    if len(parking) < n:
        raise ValueError(f"{n} agents but {len(parking)} home / parking cells")
    c = lambda cell: [cell[0] + 0.5, cell[1] + 0.5]
    map_path = os.path.join(out, f"{name}.yaml")
    with open(map_path, "w") as f:
        yaml.safe_dump({"map": {"dimensions": [width, height], "bounds": [[0.0, float(width)], [0.0, float(height)]],
                                "resolution": 1.0, "obs_size": 1.0, "obstacles": [c(o) for o in obstacles],
                                "goal_locations": [], "start_locations": [],
                                "non_task_endpoints": [c(p) for p in parking]},
                        "agents": [], "tasks": []}, f, default_flow_style=None)
    starts = rng.sample(parking, n)
    n_tasks = args.tasks_per_agent * n
    tasks = {}
    for i in range(n_tasks):
        a, b = rng.sample(endpoints, 2)
        tasks[f"task{i}"] = [c(a), c(b)]
    tasks_path = os.path.join(out, f"tasks_{n}.yaml")
    with open(tasks_path, "w") as f:
        yaml.safe_dump({"agents": [{"start": c(s)} for s in starts], "tasks": tasks, "mode": "singular",
                        "frequency": 1.0, "per_release": max(1, n // args.release_div), "order": "sequential"},
                       f, default_flow_style=None)
    facts = {"map": args.maps, "width": width, "height": height, "usable_cells": usable, "density": round(n / usable, 4),
             "endpoints": len(endpoints), "parking": len(parking), "tasks": n_tasks}
    return map_path, tasks_path, facts


def _kiva_free() -> int:
    width, height, obstacles, _, _ = kiva_cells(kiva_layout())
    return width * height - len(obstacles)


def build_env(map_path, tasks_path, args, inflate: bool):
    """``(env, policy, obs, infos)``: as ``run_mapd_env.build`` (grid, point particles), but without the
    obstacle inflation when ``inflate`` is False."""
    from run_mapd_env import build
    ns = argparse.Namespace(tasks=tasks_path, agents=None, map=map_path, policy="neural_attf",
                            collision_mode="hold", delay=0.0, horizon=args.horizon, seed=args.seed, continuous=False)
    if inflate:
        env, policy, obs, infos = build(ns)[:4]
        env.config["observations"] = args.observations
        obs, infos = env.reset(seed=args.seed)
        return env, policy, obs, infos
    from path_planning.envs.mapd import MAPDParallelEnv
    from path_planning.envs.mapd.policies import NeuralATTFPolicy
    from path_planning.tasks import TaskGenerator
    from path_planning.utils.util import (points_to_roadmap_frame, read_graph_sampler_from_yaml, read_mapd_from_yaml,
                                          set_global_seed)
    set_global_seed(args.seed)
    generator = TaskGenerator.from_yaml(tasks_path, None, seed=args.seed)
    map_ = read_graph_sampler_from_yaml(map_path, use_discrete_space=True)
    map_.inflate_obstacles(radius=0.0)
    map_.set_roadmap_config(sample_num=0, num_neighbors=4.0, min_edge_length=0.0, max_edge_length=1.1)
    map_.set_start([a["start"] for a in generator.agents(map_)])
    map_.set_goal([])
    map_.generateRandomNodes(generate_grid_nodes=True, roadmap_type="grid")
    map_.generate_roadmap("grid")
    parking = points_to_roadmap_frame(map_, read_mapd_from_yaml(map_path)["non_task_endpoints"])
    map_.set_endpoints(pickups=generator.goal_points(), deliveries=[], parking=parking)
    env = MAPDParallelEnv(map_, generator, parking=parking,
                          config={"horizon": args.horizon, "collision_mode": "hold", "seed": args.seed,
                                  "observations": args.observations})
    obs, infos = env.reset(seed=args.seed)
    policy = NeuralATTFPolicy(map_, env.fleet, parking, heuristic_type="manhattan", low_level="grid")
    return env, policy, obs, infos


def run_one(n: int, args) -> dict:
    """One count, in this process: the scenario through the env with Neural-ATTF."""
    map_path, tasks_path, facts = make_scenario(n, args, args.out)
    t_build = time.perf_counter()
    env, policy, obs, infos = build_env(map_path, tasks_path, args, inflate=args.maps != "kiva")
    build_s = time.perf_counter() - t_build
    act_s = step_s = 0.0
    worst_tick = 0.0
    timed_out = False
    start = time.perf_counter()
    while env.agents:
        t0 = time.perf_counter()
        actions = policy.act(obs, infos, env.world())
        t1 = time.perf_counter()
        obs, _, _, _, infos = env.step(actions)
        t2 = time.perf_counter()
        act_s += t1 - t0
        step_s += t2 - t1
        worst_tick = max(worst_tick, t2 - t0)
        if t2 - start > args.time_limit:
            timed_out = True
            break
    total = time.perf_counter() - start
    book = env.task_book
    row = {"agents": n, **facts, "observations": args.observations, "build_s": round(build_s, 3), "ticks": env.t, "completed": book.completed,
           "timed_out": timed_out, "total_s": round(total, 3), "planner_s": round(act_s, 3),
           "planner_time_forward_s": round(policy.algo_time, 3), "env_s": round(step_s, 3),
           "ms_per_tick": round(1000 * total / max(env.t, 1), 2), "worst_tick_s": round(worst_tick, 3),
           "collisions_during_run": env.n_collisions, "replans": policy.planner.get_n_replans()}
    env.close()
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", type=int, nargs="+", default=[10, 20, 30, 40, 50, 100, 200, 300, 400, 500])
    ap.add_argument("--maps", choices=("kiva", "synthetic"), default="kiva")
    ap.add_argument("--kiva-file", default=None, help="a downloaded RHCR kiva.map (checked against the layout)")
    ap.add_argument("--kiva-max", type=int, default=50, help="largest count run on the original Kiva map")
    ap.add_argument("--density", type=float, default=None,
                    help="agents per free cell of the scaled maps (kiva: the original's at --kiva-max; synthetic: 0.05)")
    ap.add_argument("--observations", choices=("full", "none"), default="none",
                    help="the env's observations (Neural-ATTF reads world() only)")
    ap.add_argument("--tasks-per-agent", type=int, default=2)
    ap.add_argument("--release-div", type=int, default=10, help="tasks released per tick = agents / this")
    ap.add_argument("--horizon", type=int, default=5000)
    ap.add_argument("--time-limit", type=float, default=3600.0, help="wall seconds per run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--out", default=None, help="default logs/bench_neural_attf_scaling_<maps>")
    ap.add_argument("--one", type=int, default=None, help=argparse.SUPPRESS)   # worker mode
    args = ap.parse_args(argv)
    args.out = args.out or f"logs/bench_neural_attf_scaling_{args.maps}_obs_{args.observations}"
    os.makedirs(args.out, exist_ok=True)
    if args.kiva_file and read_kiva_file(args.kiva_file) != kiva_layout():
        raise ValueError(f"{args.kiva_file} differs from the Kiva layout (kiva_layout())")

    if args.one is not None:
        row = run_one(args.one, args)
        with open(os.path.join(args.out, f"result_{args.one}.yaml"), "w") as f:
            yaml.safe_dump(row, f)
        return row

    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    base = [sys.executable, os.path.abspath(__file__), "--maps", args.maps, "--kiva-max", str(args.kiva_max),
            "--observations", args.observations,
            "--tasks-per-agent",
            str(args.tasks_per_agent), "--release-div", str(args.release_div), "--horizon", str(args.horizon),
            "--time-limit", str(args.time_limit), "--seed", str(args.seed), "--out", args.out]
    base += ["--density", str(args.density)] if args.density else []
    base += ["--kiva-file", args.kiva_file] if args.kiva_file else []
    pending = sorted(args.agents, reverse=True)          # longest first
    running = {}
    while pending or running:
        while pending and len(running) < args.jobs:
            n = pending.pop(0)
            log = open(os.path.join(args.out, f"log_{n}.txt"), "w")
            running[n] = (subprocess.Popen(base + ["--one", str(n)], stdout=log, stderr=subprocess.STDOUT, env=env), log)
        for n, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                print(f"  {n} agents: exit {proc.returncode}", flush=True)
                del running[n]
        time.sleep(1.0)

    rows = []
    for n in sorted(args.agents):
        path = os.path.join(args.out, f"result_{n}.yaml")
        if os.path.exists(path):
            with open(path) as f:
                rows.append(yaml.safe_load(f))
    with open(os.path.join(args.out, "results.yaml"), "w") as f:
        yaml.safe_dump(rows, f, sort_keys=False)
    cols = ["agents", "map", "width", "height", "density", "tasks", "completed", "ticks", "total_s", "planner_s", "env_s",
            "ms_per_tick", "worst_tick_s", "collisions_during_run", "timed_out"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r[c]) for c in cols))
    return rows


if __name__ == "__main__":
    main()
