"""
Run Neural-ATTF on a life-long MAPD instance with a *randomly generated* task
stream. Reads the map, agents, parking endpoints and the
``start_locations`` / ``goal_locations`` / ``n_tasks`` / ``task_freq`` /
``n_delays_per_agent`` config from ``2d_mapd.yaml``, but ignores that file's
predefined ``tasks``.

Each generated task draws one random ``goal_locations`` pair and one random
``start_locations`` pair, following the route
``start_pair[0] -> goal_pair[0] -> goal_pair[1] -> start_pair[1]`` (two
pickup->delivery legs after expansion). Arrival times are spaced by
``1/task_freq``; ``n_delays_per_agent`` maps to a global per-step
``delay_probability = n_delays_per_agent / horizon``.

Usage:
    python scripts/mapd/run_neural_attf_random.py [--map path/to/mapd.yaml]

Outputs:
    figs/neural_attf/neural_attf_random_<mode>.png
    figs/neural_attf/neural_attf_random_<mode>.gif
    path_planning/maps/2d/neural_attf/solution_random_<mode>.yaml
"""

from __future__ import annotations

import os
import random
import sys

# Make the source tree importable when the package is installed non-editably, and
# allow importing the shared helpers from the sibling ``run_neural_attf`` script.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from path_planning.tasks import TaskGenerator
from path_planning.utils.util import points_to_roadmap_frame, set_global_seed
from scripts.mapd.run_neural_attf import (_make_map_mapd, _map_tag, _map_yaml_from_argv, _run_tasks,  # noqa: E402
                                          _show_endpoints, _solve_and_save, _task_files_from_argv)


def _run_random(
    map_yaml: str,
    use_discrete_space: bool = True,
    horizon: int = 2000,
    seed: int = 42,
    # Obstacle inflation accounts for the agent footprint (see _make_map_mapd).
    agent_radius: float = 1.0,
    out_dir_figs: str = "figs/neural_attf",
    out_dir_yaml: str = "path_planning/maps/2d/neural_attf",
    make_gif: bool = True,
):
    """
    Run Neural-ATTF on randomly generated MAPD tasks drawn from the instance's
    ``start_locations`` / ``goal_locations`` pairs (the file's predefined ``tasks``
    are ignored).
    """
    mode = "discrete" if use_discrete_space else "continuous"
    tag = f"random_{mode}{_map_tag(map_yaml)}"
    print(f"\n=== Neural-ATTF (random MAPD) | {os.path.basename(map_yaml)} | mode={mode} ===")

    rng = random.Random(seed)
    map_, agents, mapd, nodes, road_map = _make_map_mapd(map_yaml, use_discrete_space, agent_radius)

    n_tasks, task_freq = int(mapd["n_tasks"]), mapd["task_freq"]
    n_delays_per_agent = int(mapd.get("n_delays_per_agent", 0))
    delay_probability = (n_delays_per_agent / horizon) if horizon > 0 else 0.0

    # Random multi-leg tasks (start pair -> goal pair -> back), released task_freq per tick.
    tasks = TaskGenerator.generate(n_tasks, task_freq, start_pairs=mapd["start_locations"],
                                   goal_pairs=mapd["goal_locations"], seed=seed)
    parking_pts = points_to_roadmap_frame(map_, mapd["non_task_endpoints"])
    n_waypoints = _show_endpoints(map_, tasks, parking_pts)
    print(
        f"  {len(agents)} agents | {n_tasks} tasks ({n_waypoints} waypoints) "
        f"| task_freq={task_freq} | delay_probability={delay_probability:g}"
    )

    _solve_and_save(
        map_=map_,
        agents=agents,
        tasks=tasks,
        parking_pts=parking_pts,
        nodes=nodes,
        road_map=road_map,
        tag=tag,
        use_discrete_space=use_discrete_space,
        agent_radius=agent_radius,
        horizon=horizon,
        rng=rng,
        out_dir_figs=out_dir_figs,
        out_dir_yaml=out_dir_yaml,
        make_gif=make_gif,
        delay_probability=delay_probability,
        extra_summary={
            "map_yaml": map_yaml,
            "n_tasks": n_tasks,
            "task_freq": task_freq,
            "n_delays_per_agent": n_delays_per_agent,
            "delay_probability": delay_probability,
        },
    )


def main():
    set_global_seed(42)
    # CLI: `python run_neural_attf_random.py [--map path/to/mapd.yaml] [--tasks tasks.yaml [--agents agents.yaml]]`
    # With --tasks the fleet and the tasks come from that file (see run_neural_attf.py), not from random draws.
    map_yaml = _map_yaml_from_argv()
    tasks_yaml, agents_yaml = _task_files_from_argv()
    if tasks_yaml:
        _run_tasks(map_yaml, tasks_yaml, agents_yaml, use_discrete_space=True, horizon=2000, seed=42)
        return
    _run_random(
        map_yaml=map_yaml,
        use_discrete_space=True,
        horizon=2000,
        seed=42,
        make_gif=True,
    )


if __name__ == "__main__":
    main()
