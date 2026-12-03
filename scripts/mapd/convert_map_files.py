"""Convert grid ``.map`` files into the repository's map YAML (``read_graph_sampler_from_yaml`` /
``read_mapd_from_yaml``).

::

    python scripts/mapd/convert_map_files.py path_planning/maps/kiva_map/*.map path_planning/maps/mapf_map/*.map

Each ``X.map`` becomes ``X.yaml`` next to it (``--out DIR`` to write elsewhere). Two formats are read:

- **RHCR / Neural-ATTF warehouse** (``kiva*.map``): a header ``rows,cols``, number of task endpoints,
  number of agents, max time; cells ``.`` free, ``@`` shelf, ``e`` task endpoint, ``r`` robot home. A
  header of only ``rows,cols`` and one number is read the same way (no ``e`` / ``r`` cells then).
- **Moving AI MAPF benchmark** (``type octile`` / ``height`` / ``width`` / ``map``): ``.`` (and ``G``,
  ``S``) free, every other character (``@``, ``T``, ``O``, ``W``) an obstacle.

The YAML has the grid at resolution 1 with each cell's centre as its coordinate (row 0 of the file is
the top, so ``y = rows - 1 - row``):

- ``map.obstacles``: the blocked cells;
- ``map.non_task_endpoints``: the ``r`` cells (parking / homes);
- ``map.task_endpoints``: the ``e`` cells (pickup / delivery spots; not read by the loaders, kept for
  task generation);
- ``agents``: one agent per ``r`` cell, starting on it, when the header gives exactly that many agents
  (the ``kiva-N-...`` instances); else none (``kiva.map``'s 192 homes are stations, not a fleet);
- ``source``: the original file, its format and the header values.
"""
from __future__ import annotations

import argparse
import os

import yaml

FREE_OCTILE = set(".GS")


def read_map_file(path: str) -> dict:
    """``{"format", "width", "height", "header", "cells": {"@": [...], "e": [...], "r": [...]}}``; cells as
    ``(col, row)`` with row 0 the file's top line."""
    with open(path) as f:
        lines = [line.rstrip("\r\n") for line in f]
    if lines and lines[0].startswith("type"):
        head = dict(line.split(None, 1) for line in lines[1:3])
        height, width = int(head["height"]), int(head["width"])
        start = lines.index("map") + 1
        rows = lines[start:start + height]
        fmt, header = "movingai", {"type": lines[0].split()[1], "height": height, "width": width}
        blocked = lambda ch: ch not in FREE_OCTILE
    else:
        height, width = (int(v) for v in lines[0].split(","))
        n_head = next(i for i in range(1, len(lines)) if len(lines[i]) == width and not lines[i].isdigit())
        values = [int(v) for v in lines[1:n_head]]
        rows = lines[n_head:n_head + height]
        fmt = "rhcr"
        names = ["task_endpoints", "agents", "max_time"] if len(values) == 3 else [f"value{i}" for i in range(len(values))]
        header = {"rows": height, "cols": width, **dict(zip(names, values))}
        blocked = lambda ch: ch == "@"
    if len(rows) != height or any(len(r) != width for r in rows):
        raise ValueError(f"{path}: expected {height} rows of {width} cells")
    cells = {"@": [], "e": [], "r": []}
    for i, line in enumerate(rows):
        for j, ch in enumerate(line):
            if blocked(ch):
                cells["@"].append((j, i))
            elif ch in "er":
                cells[ch].append((j, i))
    return {"format": fmt, "width": width, "height": height, "header": header, "cells": cells}


def to_yaml_dict(parsed: dict, source: str) -> dict:
    width, height, cells = parsed["width"], parsed["height"], parsed["cells"]
    centre = lambda cell: [cell[0] + 0.5, height - 1 - cell[1] + 0.5]
    homes = [centre(c) for c in cells["r"]]
    n_agents = parsed["header"].get("agents")
    agents = ([{"name": f"agent{i}", "start": list(p)} for i, p in enumerate(homes)]
              if n_agents is not None and n_agents == len(homes) and os.path.basename(source) != "kiva.map" else [])
    return {
        "map": {"dimensions": [width, height], "bounds": [[0.0, float(width)], [0.0, float(height)]],
                "resolution": 1.0, "obs_size": 1.0,
                "obstacles": [centre(c) for c in cells["@"]],
                "non_task_endpoints": homes,
                "task_endpoints": [centre(c) for c in cells["e"]],
                "start_locations": [], "goal_locations": []},
        "agents": agents,
        "tasks": [],
        "source": {"file": os.path.basename(source), "format": parsed["format"], **parsed["header"]},
    }


def convert(path: str, out_dir: str | None = None) -> tuple:
    """``(output path, the YAML data)``."""
    data = to_yaml_dict(read_map_file(path), path)
    out = os.path.join(out_dir or os.path.dirname(path), os.path.splitext(os.path.basename(path))[0] + ".yaml")
    with open(out, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=None, sort_keys=False)
    return out, data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("maps", nargs="+", help=".map files")
    ap.add_argument("--out", default=None, help="output directory (default: next to each .map)")
    args = ap.parse_args(argv)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    for path in args.maps:
        out, m = convert(path, args.out)
        print(f"{out}: {m['map']['dimensions'][0]}x{m['map']['dimensions'][1]}, {len(m['map']['obstacles'])} obstacles, "
              f"{len(m['map']['task_endpoints'])} task endpoints, {len(m['map']['non_task_endpoints'])} homes, "
              f"{len(m['agents'])} agents")


if __name__ == "__main__":
    main()
