"""Generate a MAPD (lifelong pickup and delivery) dataset: random maps with a roadmap, a fleet of typed
agents, goal locations, parking and a task stream (``path_planning.data_generation.mapd_dataset_generate``).

    python scripts/generate/run_mapd_generate.py                       # config/mapd_gen.yaml as it is
    python scripts/generate/run_mapd_generate.py -s out/mapd -n 100 -rmt grid -d 0.15 -w 8
    python scripts/generate/run_mapd_generate.py --fleet amr=6 --collision-table exact

The settings come from ``-cfg`` (default ``config/mapd_gen.yaml``); a flag that is given replaces its value.
Cases go to ``<path>/map<W>x<H>_resolution<r>/fleet<N>_goals<G>_obst<d>/case_K``: ``input.yaml`` (the case),
``maps/<roadmap type>/graph_map.pkl`` (the roadmap) and, with ``--collision-table``, the disc collision table.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from path_planning.data_generation.mapd_dataset_generate import (  # noqa: E402
    case_root, generate_mapd_cases, read_mapd_gen_config)


def _fleet(items) -> dict:
    out = {}
    for item in items:
        kind, _, count = item.partition("=")
        if not kind or not count.isdigit():
            raise argparse.ArgumentTypeError(f"--fleet takes TYPE=NUMBER entries, got {item!r}")
        out[kind] = int(count)
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-cfg", "--config", default="config/mapd_gen.yaml", help="the settings file")
    ap.add_argument("-s", "--path", default=None, help="output root (created if missing)")
    ap.add_argument("-seed", "--seed", type=int, default=None)
    ap.add_argument("-n", "--num_cases", type=int, default=None)
    ap.add_argument("-w", "--num_workers", type=int, default=None)
    ap.add_argument("-gng", "--generate_new_graph", action="store_true", default=None,
                    help="overwrite cases that already exist")
    m = ap.add_argument_group("map")
    m.add_argument("-b", "--bounds", type=float, nargs="+", default=None, help="lo hi per axis, e.g. 0 32 0 32")
    m.add_argument("-r", "--resolution", type=float, default=None)
    m.add_argument("-d", "--obstacle_density", type=float, default=None,
                   help="< 1: fraction of the cells; >= 1: a number of obstacles")
    m.add_argument("--obs_size", type=float, default=None)
    r = ap.add_argument_group("roadmap")
    r.add_argument("-rmt", "--road_map_type", default=None,
                   help="grid | prm | cdt | rrg | halton | midpoints | centroids | voronoi")
    r.add_argument("-ds", "--use_discrete_space", action="store_true", default=None)
    r.add_argument("-ns", "--num_samples", type=int, default=None)
    r.add_argument("-nn", "--num_neighbors", type=float, default=None)
    r.add_argument("-min_el", "--min_edge_len", type=float, default=None)
    r.add_argument("-max_el", "--max_edge_len", type=float, default=None)
    r.add_argument("-gbn", "--generate_boundary_nodes", action="store_true", default=None)
    a = ap.add_argument_group("agents and locations")
    a.add_argument("--agents", default=None, help="agent-types file (e.g. config/agents.yaml)")
    a.add_argument("--fleet", nargs="+", default=None, metavar="TYPE=N", help="how many of each type, e.g. amr=3 forklift=1")
    a.add_argument("--points", type=int, default=None, metavar="N", help="a fleet of N point particles (no types)")
    a.add_argument("--goals", type=int, default=None, help="number of goal locations")
    a.add_argument("--extra_parking", type=int, default=None)
    a.add_argument("--max_tries", type=int, default=None, help="redraws of an unusable case before the error")
    a.add_argument("--collision-table", nargs="?", const="sweep", default=None, choices=("sweep", "exact", "off"),
                   help="precompute and save the disc collision table (equal-size discs); 'exact': with the exact "
                        "pairwise intervals")
    t = ap.add_argument_group("tasks")
    t.add_argument("--tasks", type=int, default=None, dest="count", help="number of tasks")
    t.add_argument("--frequency", type=float, default=None, help="releases per time unit")
    t.add_argument("--per_release", type=int, default=None)
    t.add_argument("--distribution", choices=("uniform", "poisson"), default=None)
    t.add_argument("--waypoints", type=int, nargs="+", default=None, metavar="N", help="goal waypoints per task: N, or MIN MAX")
    t.add_argument("--type_ratio", nargs="+", default=None, metavar="TYPE=SHARE",
                   help="share of tasks only that type may take, e.g. amr=0.6 forklift=0.2 any=0.2 ('none': all for any)")
    return ap.parse_args(argv)


def config_from(args) -> dict:
    """The settings file with the given flags written over it."""
    config = read_mapd_gen_config(args.config)
    given = {k: v for k, v in vars(args).items() if v is not None}
    for key in ("path", "seed", "num_cases", "num_workers", "generate_new_graph"):
        if key in given:
            config[key] = given[key]
    for section, keys in (("map", ("resolution", "obstacle_density", "obs_size")),
                          ("roadmap", ("road_map_type", "use_discrete_space", "num_samples", "num_neighbors",
                                       "min_edge_len", "max_edge_len", "generate_boundary_nodes")),
                          ("locations", ("goals", "extra_parking", "max_tries")),
                          ("tasks", ("count", "frequency", "per_release", "distribution"))):
        config[section].update({k: given[k] for k in keys if k in given})
    if "bounds" in given:
        b = given["bounds"]
        if len(b) % 2:
            raise SystemExit("--bounds takes lo hi per axis (an even number of values)")
        config["map"]["bounds"] = [[b[i], b[i + 1]] for i in range(0, len(b), 2)]
    if "agents" in given:
        config["agents"]["types"] = given["agents"]
    if "fleet" in given and "points" in given:
        raise SystemExit("give --fleet (typed agents) or --points (point particles), not both")
    if "fleet" in given:
        config["agents"]["fleet"] = _fleet(given["fleet"])
    if "points" in given:
        config["agents"].update(fleet=given["points"], types=None)
        config["tasks"]["type_ratio"] = None
    if "collision_table" in given:
        config["collision_table"] = {"enabled": given["collision_table"] != "off",
                                     "exact": given["collision_table"] == "exact"}
    if "waypoints" in given:
        w = given["waypoints"]
        if len(w) not in (1, 2):
            raise SystemExit("--waypoints takes N, or MIN MAX")
        config["tasks"]["waypoints"] = w[0] if len(w) == 1 else list(w)
    if "type_ratio" in given:
        ratio = given["type_ratio"]
        try:
            config["tasks"]["type_ratio"] = None if ratio == ["none"] else {
                item.partition("=")[0]: float(item.partition("=")[2]) for item in ratio}
        except ValueError:
            raise SystemExit(f"--type_ratio takes TYPE=SHARE entries, got {ratio}")
    return config


def main(argv=None):
    config = config_from(parse_args(argv))
    os.makedirs(config["path"], exist_ok=True)
    root = case_root(config["path"], config)
    print(f"MAPD dataset: {config['num_cases']} cases, {config['roadmap']['road_map_type']} roadmap -> {root}")
    reports = generate_mapd_cases(config["path"], config)
    for report in reports:
        if report["kept"]:
            print(f"  {report['case']}: kept (exists; -gng to overwrite)")
            continue
        tables = "".join(f", table {t['file']} ({t['MB']} MB, {t['build_s']} s)" for t in report["tables"])
        print(f"  {report['case']}: {report['nodes']} nodes, {report['tasks']} tasks, "
              f"{report['draws']} draw{'s' if report['draws'] != 1 else ''}{tables}")
    print(f"wrote {sum(not r['kept'] for r in reports)} cases, kept {sum(r['kept'] for r in reports)}")


if __name__ == "__main__":
    main()
