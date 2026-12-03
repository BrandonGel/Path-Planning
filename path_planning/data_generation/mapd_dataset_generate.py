"""MAPD (lifelong pickup and delivery) dataset generation: random maps with a roadmap, a fleet of typed agents,
goal locations, parking and a task stream. The MAPD counterpart of ``dataset_ground_truth_map`` (which makes
the MAPF cases); driven by ``scripts/generate/run_mapd_generate.py`` and ``config/mapd_gen.yaml``.

One case (``gen_mapd_case``):

1. a map with obstacles of the asked density, inflated for the largest agent;
2. a start per agent (also its parking spot), extra parking spots and the goal locations, on free cells;
3. the roadmap (``grid``, ``prm``, ``cdt``, ``rrg``, ``halton``, ...), with those locations as nodes;
4. the check that the largest agent can travel between all of them (redrawn a few times, else an error);
5. the tasks: each visits some goal locations in a random order, some limited to one agent type.

A case is written as ``case_K/input.yaml`` (the format of ``maps/2d/2d_mapd.yaml``, read by
``util.read_mapd_from_yaml``) with its roadmap ``case_K/maps/<type>/graph_map.pkl`` and, for a fleet of
equal-size discs when asked, the precomputed disc collision table beside it. ``load_mapd_case`` reads one
back as what ``solve_mapd`` / ``MAPDParallelEnv`` take.
"""
from __future__ import annotations

import copy
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

from path_planning.agent.agent_types import load_agent_types
from path_planning.cluster.embeddings import symmetric_roadmap_csr
from path_planning.common.environment.map.graph_sampler import GraphSampler
from path_planning.common.environment.map.graph_sampler_base import validate_roadmap_type
from path_planning.tasks import TaskGenerator
from path_planning.utils.util import (
    _to_native_yaml, obstacles_world_to_grid, points_to_roadmap_frame, set_global_seed)

#: Every setting and its default (``config/mapd_gen.yaml`` has the same layout).
DEFAULTS = {
    "seed": 42,
    "path": "benchmark/mapd",
    "num_cases": 10,
    "num_workers": 1,
    "generate_new_graph": False,
    "map": {"bounds": [[0, 32], [0, 32]], "resolution": 1.0, "obstacle_density": 0.1, "obs_size": 1.0},
    "roadmap": {"road_map_type": "prm", "use_discrete_space": False, "num_samples": 1000, "num_neighbors": 13.0,
                "min_edge_len": 1e-10, "max_edge_len": 5.0, "generate_boundary_nodes": False,
                "sampling_dist_dict": {}},
    "agents": {"types": None, "fleet": 4},
    "locations": {"goals": 20, "extra_parking": 0, "min_separation": None, "max_tries": 20},
    "collision_table": {"enabled": False, "exact": False},
    "tasks": {"count": 50, "frequency": 0.5, "per_release": 1, "distribution": "uniform", "waypoints": 2,
              "type_ratio": None},
}


class UnreachableLocations(ValueError):
    """A drawn case whose locations the largest agent cannot all travel between."""


def merge_config(config: dict | None) -> dict:
    """``config`` over ``DEFAULTS`` (section by section); unknown keys raise."""
    merged = copy.deepcopy(DEFAULTS)
    for key, value in (config or {}).items():
        if key not in merged:
            raise ValueError(f"mapd_gen: unknown setting {key!r}; the settings are {sorted(merged)}")
        if isinstance(merged[key], dict):
            unknown = set(value or {}) - set(merged[key])
            if unknown:
                raise ValueError(f"mapd_gen: unknown {key} settings {sorted(unknown)}; they are {sorted(merged[key])}")
            merged[key].update(value or {})
        else:
            merged[key] = value
    return merged


def read_mapd_gen_config(path) -> dict:
    with open(path, "r") as f:
        return merge_config(yaml.safe_load(f) or {})


# ---------------------------------------------------------------------- the fleet
def fleet_of(config: dict) -> tuple:
    """``(agents, agent_types, type_table)``: the fleet as ``[{name, type}]`` (``[{name}]`` for point
    particles), ``{type: Agent}`` (None: point particles) and the types as written in YAML.

    ``agents.fleet``: ``{type: number}`` with ``agents.types`` (an agent-types file or its content), or a
    number of point particles."""
    spec = config["agents"]
    fleet, source = spec["fleet"], spec["types"]
    if isinstance(fleet, int):
        if fleet < 1:
            raise ValueError(f"mapd_gen: agents.fleet must be >= 1, got {fleet}")
        return [{"name": f"agent{i}"} for i in range(fleet)], None, None
    if not isinstance(fleet, dict) or not fleet or source is None:
        raise ValueError("mapd_gen: agents.fleet is {type: number} with agents.types (a file or a table), "
                         "or a number of point particles")
    if not isinstance(source, dict):
        with open(source, "r") as f:
            source = yaml.safe_load(f) or {}
    table = source.get("types", source)
    types = load_agent_types(table)
    missing = [kind for kind in fleet if kind not in types]
    if missing:
        raise ValueError(f"mapd_gen: agents.fleet names unknown types {missing}; the types are {sorted(types)}")
    kinds = [kind for kind, n in fleet.items() for _ in range(int(n))]
    if not kinds:
        raise ValueError("mapd_gen: the fleet is empty")
    return ([{"name": f"agent{i}", "type": kind} for i, kind in enumerate(kinds)],
            {kind: types[kind] for kind in fleet}, {kind: table[kind] for kind in fleet})


def largest_agent(agent_types: dict | None) -> tuple:
    """``(type name, reach)`` of the agent that needs the most room (``(None, 0.0)`` for point particles):
    the largest bounding radius + clearance, so a body that is not a disc counts as its bounding disc."""
    if not agent_types:
        return None, 0.0
    name = max(agent_types, key=lambda kind: (agent_types[kind].reach, kind))
    return name, float(agent_types[name].reach)


def disc_tables_of(agent_types: dict | None) -> list:
    """The bodies to precompute a disc collision table for: one per speed of a fleet of equal-size discs.
    Raises if the fleet is not one (the table is for homogeneous discs)."""
    bodies = list((agent_types or {}).values())
    if not bodies or any(not b.is_ball for b in bodies) or len({round(b.reach, 9) for b in bodies}) != 1:
        raise ValueError("mapd_gen: collision_table needs a fleet of discs of one size (radius + clearance); "
                         "turn it off for this fleet")
    by_speed = {}
    for body in bodies:
        by_speed.setdefault(body.max_speed, body)
    return list(by_speed.values())


def disc_table_file(folder, body, exact: bool) -> Path:
    speed = "unit" if body.max_speed is None else f"{body.max_speed:g}"
    return Path(folder) / f"disk_table_r{2.0 * body.reach:g}_v{speed}{'_exact' if exact else ''}.npz"


# ---------------------------------------------------------------------- one case
def _new_map(config: dict) -> GraphSampler:
    m, r = config["map"], config["roadmap"]
    kind = r["road_map_type"]
    if not validate_roadmap_type(kind):
        raise ValueError(f"mapd_gen: unknown road_map_type {kind!r}")
    if kind == "grid":                                  # every free cell a node, 4-connected (as create_map)
        return GraphSampler(bounds=m["bounds"], resolution=m["resolution"], start=[], goal=[],
                            use_discrete_space=True, sampling_dist_dict=r["sampling_dist_dict"],
                            roadmap_config=dict(sample_num=0, min_edge_length=1e-10, num_neighbors=4.0,
                                                max_edge_length=(1 + 1e-10) * m["resolution"]))
    return GraphSampler(bounds=m["bounds"], resolution=m["resolution"], start=[], goal=[],
                        use_discrete_space=bool(r["use_discrete_space"]), sampling_dist_dict=r["sampling_dist_dict"],
                        roadmap_config=dict(sample_num=r["num_samples"], min_edge_length=r["min_edge_len"],
                                            max_edge_length=r["max_edge_len"], num_neighbors=r["num_neighbors"]))


def _draw_apart(rng, cells: np.ndarray, count: int, gap: float, taken: list) -> list:
    """``count`` of ``cells`` (world points, already shuffled), each at least ``gap`` from the others and
    from ``taken``; fewer if they do not fit."""
    out = []
    for p in cells:
        if len(out) == count:
            break
        if all(math.dist(p, q) >= gap for q in taken) and all(math.dist(p, q) >= gap for q in out):
            out.append(tuple(float(c) for c in p))
    return out


def _draw_case(config: dict, agents: list, agent_types, seed: int):
    """One draw: ``(case, map_)``; ``UnreachableLocations`` when it has to be drawn again."""
    rng = np.random.default_rng(seed)
    set_global_seed(seed)                               # (the node samplers and roadmap builders draw from the global RNGs)
    m, r, loc = config["map"], config["roadmap"], config["locations"]
    kind = r["road_map_type"]
    big_name, reach = largest_agent(agent_types)
    map_ = _new_map(config)

    # 1. obstacles: cell centres, by density (a fraction of the cells, or a number of them)
    dims = tuple(int(d) for d in map_.shape)
    cells = int(np.prod(dims))
    density = float(m["obstacle_density"])
    n_obstacles = int(cells * density) if density < 1 else int(density)
    picked = rng.choice(cells, size=min(n_obstacles, cells), replace=False)
    obstacles = [[float(c) for c in map_.map_to_world(tuple(int(i) for i in np.unravel_index(k, dims)))]
                 for k in picked.tolist()]
    map_.set_obstacles(obstacles=obstacles_world_to_grid(map_, obstacles, m["obs_size"]))
    # room for the largest agent: its reach plus half a cell's diagonal (obstacles are whole cells)
    inflation = reach + math.sqrt(len(dims)) / 2.0 * float(m["resolution"])
    map_.inflate_obstacles(radius=inflation)

    # 2. starts (= parking), extra parking and goals on free cell centres, kept apart
    centres = np.array([map_.map_to_world(tuple(int(i) for i in np.unravel_index(k, dims))) for k in range(cells)],
                       dtype=float)
    # ... drawn from the largest connected free region, so that they are rarely cut off from each other
    region, _ = ndimage.label(np.array([not map_.in_collision(tuple(p)) for p in centres]).reshape(dims))
    sizes = np.bincount(region.ravel())[1:]
    free = centres[region.ravel() == 1 + int(sizes.argmax())] if len(sizes) else centres[:0]
    rng.shuffle(free)
    # by default more than touching (twice the reach) by half a cell: a planner that keeps a safety margin
    # between bodies would otherwise see a goal right beside an occupied parking spot as blocked
    gap = (float(loc["min_separation"]) if loc["min_separation"] is not None else
           max(2.0 * reach + 0.5 * float(m["resolution"]), 1e-9) if reach > 0 else 1e-9)
    n_park = len(agents) + int(loc["extra_parking"])
    parking = _draw_apart(rng, free, n_park, gap, [])
    goals = _draw_apart(rng, free, int(loc["goals"]), gap, parking)
    if len(parking) < n_park or len(goals) < int(loc["goals"]):
        raise UnreachableLocations(f"only {len(free)} connected free cells: room for {len(parking)}/{n_park} starts and "
                                   f"parking spots and {len(goals)}/{loc['goals']} goals {gap:g} apart")
    starts = parking[:len(agents)]

    # 3. the roadmap, with the locations as nodes
    discrete = map_.use_discrete_space
    map_.set_start(points_to_roadmap_frame(map_, starts))
    map_.set_goal(points_to_roadmap_frame(map_, goals + parking[len(agents):]))
    if kind == "grid":
        map_.generateRandomNodes(generate_grid_nodes=True, generate_boundary_nodes=r["generate_boundary_nodes"])
    elif kind == "rrg":                                 # grows its own nodes, from the locations as seeds
        map_.generateRandomNodes(sample_num=0)
    else:
        map_.generateRandomNodes(generate_grid_nodes=discrete, generate_boundary_nodes=r["generate_boundary_nodes"],
                                 roadmap_type=kind)
    map_.generate_roadmap(kind)
    map_.set_goal([])

    # 4. the largest agent can travel between all of them
    _check_reachable(map_, {"start": starts, "parking": parking[len(agents):], "goal": goals}, big_name, reach)

    # 5. the tasks
    t = config["tasks"]
    fleet = [dict(agent, start=list(start)) for agent, start in zip(agents, starts)]
    waypoints = t["waypoints"] if isinstance(t["waypoints"], int) else tuple(t["waypoints"])
    stream = TaskGenerator.generate(int(t["count"]), float(t["frequency"]), endpoints=[list(g) for g in goals],
                                    agents=fleet, agent_types=agent_types, per_release=int(t["per_release"]),
                                    distribution=t["distribution"], seed=seed, waypoints=waypoints,
                                    type_ratio=t["type_ratio"])
    tasks, tick = [], 0
    while stream.released < stream.target:
        tasks += stream.release(tick)
        tick += 1

    case = {
        "map": {"dimensions": list(dims), "bounds": [list(map(float, b)) for b in m["bounds"]],
                "resolution": float(m["resolution"]), "obs_size": float(m["obs_size"]), "obstacles": obstacles,
                "task_endpoints": [list(g) for g in goals], "non_task_endpoints": [list(p) for p in parking],
                # (the agents' starts are under ``agents``; these two hold point *pairs* in Neural-ATTF's files)
                "start_locations": [], "goal_locations": []},
        "agents": fleet,
        "tasks": [{"task_name": task["task_name"], "start_time": task["start_time"],
                   "waypoints": [list(p) for p in task["waypoints"]],
                   **({"types": list(task["types"])} if task.get("types") else {})} for task in tasks],
        "n_tasks": len(tasks),
        "task_freq": float(t["frequency"]),
        "task_spec": dict(t),
        "roadmap": {**{k: v for k, v in r.items() if k != "sampling_dist_dict"}, "use_discrete_space": discrete,
                    "num_nodes": len(map_.nodes), "num_edges": len(map_.edges)},
        "largest_agent": {"type": big_name, "reach": reach},
        "inflation_radius": inflation,
        "obstacle_density": density,
        "seed": seed,
    }
    return case, map_


def _check_reachable(map_, locations: dict, big_name, reach: float) -> None:
    """Every location is a node of the roadmap (built on the map inflated for the largest agent), all in
    one connected component; otherwise ``UnreachableLocations`` naming the ones cut off."""
    index = map_.pos_index_dict
    points = [(kind, tuple(p)) for kind, pts in locations.items() for p in points_to_roadmap_frame(map_, pts)]
    nodes = [index.get(p) for _, p in points]
    who = f"the largest agent ({big_name}, reach {reach:g})" if big_name else "a point agent"
    off = [f"{kind} {list(p)}" for (kind, p), i in zip(points, nodes) if i is None]
    if off:
        raise UnreachableLocations(f"not on the roadmap for {who}: {', '.join(off)}")
    csr, _ = symmetric_roadmap_csr(map_)
    _, labels = connected_components(csr, directed=False)
    labels = labels[np.asarray(nodes, dtype=int)]
    main = np.bincount(labels).argmax()
    cut = [f"{kind} {list(p)}" for (kind, p), label in zip(points, labels) if label != main]
    if cut:
        raise UnreachableLocations(f"{who} cannot reach {', '.join(cut)} from the other locations")


def gen_mapd_case(config: dict, seed: int | None = None):
    """One MAPD case from ``config`` (see ``DEFAULTS``): ``(case, map_)``, the case as written to
    ``input.yaml`` and its roadmap. Nothing is written.

    A draw whose goal, start or parking locations the largest agent cannot all travel between is drawn
    again, up to ``locations.max_tries`` times; then ``ValueError`` with the last reason (lower the
    obstacle density or the number of locations, or use smaller agents)."""
    config = merge_config(config)
    seed = int(config["seed"] if seed is None else seed)
    agents, agent_types, type_table = fleet_of(config)
    tries = max(1, int(config["locations"]["max_tries"]))
    last = None
    for attempt in range(tries):
        try:
            case, map_ = _draw_case(config, agents, agent_types, seed + 1_000_003 * attempt)
        except UnreachableLocations as error:
            last = error
            continue
        case["seed"], case["draws"] = seed, attempt + 1
        if type_table is not None:
            case["agent_types"] = {"types": copy.deepcopy(type_table)}
        return case, map_
    kind = config["roadmap"]["road_map_type"]
    hint = ("" if kind in ("grid", "prm") or "halton" in kind else
            f" ({kind} roadmaps build their own nodes and may not connect given locations: prefer grid, prm or halton)")
    raise ValueError(f"mapd_gen: no usable case in {tries} draws (seed {seed}): {last}{hint}")


# ---------------------------------------------------------------------- writing and reading
def case_root(path, config: dict) -> Path:
    """``<path>/map<W>x<H>_resolution<r>/fleet<N>_goals<G>_obst<d>``: where the cases of ``config`` go."""
    config = merge_config(config)
    m = config["map"]
    size = "x".join(f"{float(hi) - float(lo):g}" for lo, hi in m["bounds"])
    n_agents = len(fleet_of(config)[0])
    return (Path(path) / f"map{size}_resolution{float(m['resolution']):g}"
            / f"fleet{n_agents}_goals{int(config['locations']['goals'])}_obst{float(m['obstacle_density']):g}")


def graph_file(case_dir, road_map_type: str) -> Path:
    return Path(case_dir) / "maps" / road_map_type / "graph_map.pkl"


def process_single_case(job) -> dict:
    """``(case_dir, config, seed)``: write one case (``input.yaml``, the roadmap, the collision tables).
    An existing case is kept unless ``generate_new_graph``. Returns a short report."""
    case_dir, config, seed = job
    case_dir = Path(case_dir)
    kind = config["roadmap"]["road_map_type"]
    pkl = graph_file(case_dir, kind)
    if (case_dir / "input.yaml").exists() and pkl.exists() and not config["generate_new_graph"]:
        return {"case": case_dir.name, "kept": True}
    case, map_ = gen_mapd_case(config, seed)
    os.makedirs(pkl.parent, exist_ok=True)
    with open(case_dir / "input.yaml", "w") as f:
        yaml.safe_dump(_to_native_yaml(case), f, sort_keys=False)
    map_.save_graph_sampler(str(pkl))
    report = {"case": case_dir.name, "kept": False, "draws": case["draws"], "nodes": len(map_.nodes),
              "tasks": case["n_tasks"], "tables": []}
    table_spec = config["collision_table"]
    if table_spec["enabled"]:
        for body in disc_tables_of(fleet_of(config)[1]):
            table = map_.preprocess_disk_collision(body, exact=bool(table_spec["exact"]))
            file = disc_table_file(pkl.parent, body, bool(table_spec["exact"]))
            map_.save_disk_collision(str(file), body)
            report["tables"].append({"file": file.name, "build_s": round(table.build_time, 3),
                                     "MB": round(table.nbytes / 1e6, 2)})
    return report


def generate_mapd_cases(path, config: dict, num_workers: int | None = None) -> list:
    """Write ``num_cases`` cases under ``case_root(path, config)`` (case ``K`` uses seed ``seed + K``), in
    ``num_workers`` processes; returns the cases' reports. The settings are checked before anything is
    written (the fleet, the roadmap type, the collision table's fleet)."""
    config = merge_config(config)
    _, agent_types, _ = fleet_of(config)
    if not validate_roadmap_type(config["roadmap"]["road_map_type"]):
        raise ValueError(f"mapd_gen: unknown road_map_type {config['roadmap']['road_map_type']!r}")
    if config["collision_table"]["enabled"]:
        disc_tables_of(agent_types)
    root = case_root(path, config)
    os.makedirs(root, exist_ok=True)
    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(_to_native_yaml(config), f, sort_keys=False)
    jobs = [(root / f"case_{k}", config, int(config["seed"]) + k) for k in range(int(config["num_cases"]))]
    workers = int(num_workers if num_workers is not None else config["num_workers"])
    if workers > 1:
        with Pool(workers) as pool:
            reports = list(pool.imap_unordered(process_single_case, jobs))
    else:
        reports = [process_single_case(job) for job in jobs]
    return sorted(reports, key=lambda r: int(r["case"].split("_")[1]))


def load_mapd_case(case_dir, road_map_type: str | None = None, load_tables: bool = True) -> dict:
    """A written case as what ``solve_mapd`` / ``MAPDParallelEnv`` take, in the roadmap frame:
    ``map_`` (the roadmap; the saved disc collision tables loaded into it unless ``load_tables`` is False),
    ``agents`` (``name``, ``start``, and for typed fleets ``type`` and the body ``"agent"``), ``tasks``,
    ``parking``, ``goals``, ``agent_types`` (``{type: Agent}`` or None), ``tables`` (the files loaded) and
    ``case`` (the ``input.yaml`` content)."""
    case_dir = Path(case_dir)
    with open(case_dir / "input.yaml", "r") as f:
        case = yaml.safe_load(f)
    kind = road_map_type or case["roadmap"]["road_map_type"]
    pkl = graph_file(case_dir, kind)
    map_ = GraphSampler(bounds=case["map"]["bounds"], resolution=case["map"]["resolution"], start=[], goal=[])
    map_.load_graph_sampler(str(pkl))
    types = load_agent_types(case["agent_types"]) if case.get("agent_types") else None
    agents = []
    for agent in case["agents"]:
        entry = {"name": agent["name"], "start": points_to_roadmap_frame(map_, [agent["start"]])[0]}
        if types is not None:
            entry.update(type=agent["type"], agent=types[agent["type"]])
        agents.append(entry)
    tables = []
    if load_tables:
        for file in sorted(pkl.parent.glob("disk_table_*.npz")):
            map_.load_disk_collision(str(file))
            tables.append(file.name)
    tasks = [dict(task, waypoints=points_to_roadmap_frame(map_, task["waypoints"])) for task in case["tasks"]]
    return {"map_": map_, "agents": agents, "tasks": tasks, "agent_types": types, "tables": tables, "case": case,
            "parking": points_to_roadmap_frame(map_, case["map"]["non_task_endpoints"]),
            "goals": points_to_roadmap_frame(map_, case["map"]["task_endpoints"])}
