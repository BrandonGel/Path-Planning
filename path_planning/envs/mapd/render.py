"""Drawing the MAPD environment: ``MAPDRenderer`` keeps one matplotlib figure for a whole episode.

The renderer draws from the env's public state only (``env.world()``, ``env.trail()``, ``env.graph_map``).
The map, the roadmap and the parking spots are drawn once. Each frame redraws only what changes:

- **agents**: their real footprint (polygon or disc, rotated to the heading, the clearance as a dashed
  outline) with a heading arrow and the name. The edge is red after a collision, orange when the agent was
  held or delayed last tick;
- the agent's **kept path** (thin line) and its recent **trail** (faded);
- **open tasks**: their waypoints joined by a dashed line, in the colour of the agent that claimed them
  (grey: unclaimed); reached waypoints are faded, the next one is a large dot, and a dotted line joins the
  claimer to it;
- a status line: tick, time, completed / target tasks, open tasks, collisions.

``mode="human"`` shows a live window (``env.render()`` is then called by ``reset`` and ``step``);
``mode="rgb_array"`` returns ``(H, W, 3)`` uint8 frames. Only x and y are drawn (a 3D map is shown from
above). ``FrameRecorder`` streams frames to a .gif / .mp4 as they come; ``save_frames`` writes a list.

::

    env = MAPDParallelEnv(map_, generator, render_mode="human", render_kwargs={"fps": 10})
    # or, for any env:
    renderer = MAPDRenderer(env, "rgb_array")
    with FrameRecorder("run.mp4", fps=10) as video:
        video.add(renderer.render())          # after each reset / step
"""
from __future__ import annotations

import math

import numpy as np

from path_planning.envs.mapd.actions import points_of
from path_planning.envs.mapd.observations import yaw_of

RENDER_MODES = ("human", "rgb_array")
ON_CLOSE = ("reopen", "offscreen")


class MAPDRenderer:
    """See the module docstring.

    - ``roadmap``: draw the roadmap edges (``graph_map.edges``).
    - ``trail``: how many past ticks of each agent's motion to draw (0: none).
    - ``show_paths`` / ``show_tasks`` / ``show_labels``: draw the kept paths, the open tasks, the names.
    - ``point_radius``: the drawn size of agents without a body (default: a quarter of the map's
      resolution, or 0.25).
    - ``fps``: frames per second of the live window (``human``).
    - ``figsize``: the figure size in inches (default from the map's aspect ratio).
    - ``on_close``: what ``render`` does once the user closed the live window: ``"reopen"`` a new one, or
      go ``"offscreen"`` (``mode`` becomes ``"rgb_array"``; frames can still be taken).
    """

    def __init__(self, env, mode: str = "rgb_array", roadmap: bool = True, trail: int = 20,
                 show_paths: bool = True, show_tasks: bool = True, show_labels: bool = True,
                 point_radius: float | None = None, fps: float = 10.0, figsize: tuple | None = None,
                 on_close: str = "reopen"):
        if mode not in RENDER_MODES:
            raise ValueError(f"render mode must be one of {RENDER_MODES}, got {mode!r}")
        if on_close not in ON_CLOSE:
            raise ValueError(f"on_close must be one of {ON_CLOSE}, got {on_close!r}")
        self.env, self.mode, self.on_close = env, mode, on_close
        self.roadmap, self.trail = roadmap, int(trail)
        self.show_paths, self.show_tasks, self.show_labels = show_paths, show_tasks, show_labels
        res = getattr(env.graph_map, "resolution", None)
        self.point_radius = float(point_radius) if point_radius is not None else 0.25 * float(res or 1.0)
        self.fps, self.figsize = float(fps), figsize
        self.colors = {name: f"C{k % 10}" for k, name in enumerate(env.possible_agents)}
        self._footprints = {}
        self.vis = None
        self._dynamic = []

    # ------------------------------------------------------------------ public
    @property
    def live(self) -> bool:
        """Whether the live window is showing (``human`` mode and not closed by the user)."""
        if self.mode != "human" or self.vis is None:
            return False
        import matplotlib.pyplot as plt
        return plt.fignum_exists(self.vis.fig.number)

    def render(self, frame: bool = False):
        """Draw the env's current state. Returns the image in ``rgb_array`` mode, or with ``frame=True``
        (the live window is updated as well); else None."""
        if self.mode == "human" and self.vis is not None and not self.live:
            self.close()                                       # the user closed the window
            if self.on_close == "offscreen":
                import matplotlib.pyplot as plt
                self.mode = "rgb_array"
                plt.ioff()
        if self.vis is None:
            self._setup()
        self._draw()
        want = frame or self.mode == "rgb_array"
        img = self._grab() if want else None
        if self.mode == "human":
            import matplotlib.pyplot as plt
            if not want:
                self.vis.fig.canvas.draw_idle()
            plt.pause(1.0 / self.fps if self.fps > 0 else 1e-3)
        return img

    def close(self) -> None:
        if self.vis is not None:
            self.vis.close()
            self.vis = None
        self._dynamic = []

    # ------------------------------------------------------------------ static layer
    def _grab(self) -> np.ndarray:
        canvas = self.vis.fig.canvas
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()

    def _setup(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection

        from path_planning.common.visualizer.visualizer_2d import Visualizer2D
        if self.mode == "human":
            plt.ion()
        gm = self.env.graph_map
        (x0, x1), (y0, y1) = [tuple(map(float, b)) for b in list(gm.bounds)[:2]]
        figsize = self.figsize or _figsize(x1 - x0, y1 - y0)
        self.vis = Visualizer2D(figsize=figsize)
        vis, ax = self.vis, self.vis.ax
        vis.plot_grid_map(gm)
        z = vis.zorder
        if self.roadmap and len(getattr(gm, "edges", [])):
            pts = np.array([tuple(float(c) for c in n.current)[:2] for n in gm.nodes], dtype=float)
            edges = np.asarray(gm.edges, dtype=int)
            ax.add_collection(LineCollection(pts[edges], colors="#e377c2", linewidths=0.5, alpha=0.3,
                                             zorder=z["road_map"]))
        parking = self.env.world()["parking"]
        if parking:
            park = np.asarray(parking, dtype=float)
            ax.scatter(park[:, 0], park[:, 1], marker="s", s=30, facecolors="none", edgecolors="0.4",
                       linewidths=1.0, zorder=z["road_map"] + 1)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_autoscale_on(False)
        ax.set_axis_off()
        vis.fig.subplots_adjust(left=0.01, right=0.99, bottom=0.04, top=0.93)
        vis.fig.text(0.01, 0.01, "edge: red = collided, orange = held / delayed   "
                     "task: dot = next waypoint, faded = reached, grey = unclaimed",
                     fontsize=7, color="0.3")
        if self.mode == "human":
            vis.fig.show()
        self._dynamic = []

    # ------------------------------------------------------------------ dynamic layer
    def _add(self, artists) -> None:
        """Keep artist(s) (one, or the list ``ax.plot`` returns) for removal at the next frame."""
        self._dynamic.extend(artists if isinstance(artists, list) else [artists])

    def _draw(self) -> None:
        from matplotlib.patches import FancyArrow, Polygon as PolygonPatch

        for artist in self._dynamic:
            artist.remove()
        self._dynamic = []
        ax, z = self.vis.ax, self.vis.zorder
        world = self.env.world()
        tasks = world["tasks"]

        if self.show_tasks:
            labels = self.show_labels and len(tasks) <= 40
            for task_name, task in tasks.items():
                waypoints = np.asarray(task["waypoints"], dtype=float)[:, :2]
                k = task["next_wp"]
                claimer = task["claimed_by"]
                color = self.colors[claimer] if claimer is not None else "0.55"
                if k > 0:
                    self._add(ax.plot(waypoints[:k + 1, 0], waypoints[:k + 1, 1], ":", color=color, lw=0.8, alpha=0.35,
                                      zorder=z["path_2d"]))
                    self._add(ax.scatter(waypoints[:k, 0], waypoints[:k, 1], marker="o", s=18, color=color, alpha=0.3,
                                         zorder=z["path_2d"]))
                self._add(ax.plot(waypoints[k:, 0], waypoints[k:, 1], "--", color=color, lw=1.0, alpha=0.8,
                                  zorder=z["path_2d"]))
                self._add(ax.scatter(waypoints[k + 1:, 0], waypoints[k + 1:, 1], marker="x", s=28, color=color,
                                     zorder=z["path_2d"] + 1))
                self._add(ax.scatter([waypoints[k, 0]], [waypoints[k, 1]], marker="o", s=60, color=color,
                                     edgecolors="k", linewidths=0.6, zorder=z["path_2d"] + 2))
                if labels:
                    self._add(ax.annotate(task_name, waypoints[k], xytext=(4, 4), textcoords="offset points",
                                          fontsize=6, color=color, zorder=z["robot_text"]))

        for name, agent in world["agents"].items():
            color = self.colors[name]
            p = np.asarray(agent["pose"], dtype=float)[:2]
            if self.trail > 0:
                past = np.asarray(self.env.trail(name, self.trail + 1), dtype=float)
                if len(past) > 1:
                    self._add(ax.plot(past[:, 0], past[:, 1], color=color, lw=3, alpha=0.25,
                                      solid_capstyle="round", zorder=z["traj"]))
            if self.show_paths and agent["path"]:
                pts = np.vstack([p] + [np.asarray(points_of(w), dtype=float)[:, :2] for w in agent["path"]])
                self._add(ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.0, alpha=0.7, zorder=z["traj"] + 1))
            claim = tasks.get(agent["claim"]) if agent["claim"] is not None else None
            if claim is not None:
                target = claim["waypoints"][claim["next_wp"]]
                self._add(ax.plot([p[0], target[0]], [p[1], target[1]], ":", color=color, lw=1.0, alpha=0.8,
                                  zorder=z["traj"] + 2))

            yaw = yaw_of(agent["heading"])
            agent_body = agent["body"]
            outline, inflated = self._footprint(agent_body)
            edge, lw = ("red", 2.5) if agent["collided"] else \
                ("orange", 2.0) if agent["held"] or agent["delayed"] else ("k", 0.8)
            self._add(ax.add_patch(PolygonPatch(_place(outline, p, yaw), closed=True, facecolor=color, alpha=0.85,
                                                edgecolor=edge, linewidth=lw, zorder=z["robot_circle"])))
            if inflated is not None:
                self._add(ax.add_patch(PolygonPatch(_place(inflated, p, yaw), closed=True, fill=False,
                                                    edgecolor=color, linestyle="--", linewidth=0.8,
                                                    zorder=z["robot_circle"])))
            length = max(agent_body.reach if agent_body is not None else 0.0, self.point_radius) * 1.2
            self._add(ax.add_patch(FancyArrow(p[0], p[1], length * math.cos(yaw), length * math.sin(yaw),
                                              width=0.12 * length, head_width=0.4 * length,
                                              head_length=0.35 * length, length_includes_head=True,
                                              color="k", zorder=z["robot_orient"])))
            if self.show_labels:
                self._add(ax.annotate(name, p, xytext=(5, -9), textcoords="offset points", fontsize=7,
                                      color="k", zorder=z["robot_text"]))

        target = world["target"]
        ax.set_title(f"t = {world['t']}  ({world['t'] * world['dt']:g} time units)   tasks {world['completed']}/"
                     f"{target if target is not None else '-'}   open {len(tasks)}   "
                     f"collisions {world['n_collisions']}", fontsize=10)

    def _footprint(self, agent_body):
        """``(body outline, clearance outline or None)`` in the body frame, the shape's orientation applied."""
        key = agent_body.key if agent_body is not None else None
        if key not in self._footprints:
            self._footprints[key] = _footprints(agent_body, self.point_radius)
        return self._footprints[key]


def _footprints(agent_body, point_radius):
    from shapely import Point
    from shapely import affinity

    from path_planning.common.world.collision_checking.shapely.shapely_util import (as_footprint,
                                                                                 shape_orientation)
    if agent_body is None:
        return _ring(Point(0.0, 0.0).buffer(point_radius, quad_segs=16)), None
    try:
        poly = as_footprint(agent_body.shape)
        turn = shape_orientation(agent_body.shape)
        if turn:
            poly = affinity.rotate(poly, turn, origin=(0.0, 0.0), use_radians=True)
    except (ValueError, NotImplementedError, TypeError):      # e.g. a 3D shape: its bounding disc
        poly = Point(0.0, 0.0).buffer(agent_body.radius, quad_segs=16)
    inflated = _ring(poly.buffer(agent_body.clearance, quad_segs=16)) if agent_body.clearance > 0 else None
    return _ring(poly), inflated


def _ring(poly) -> np.ndarray:
    return np.asarray(poly.exterior.coords, dtype=float)[:-1]


def _place(outline, p, yaw) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack([p[0] + c * outline[:, 0] - s * outline[:, 1],
                            p[1] + s * outline[:, 0] + c * outline[:, 1]])


def _figsize(width, height, longest=9.0) -> tuple:
    if width <= 0 or height <= 0:
        return (longest, longest)
    if width >= height:
        return (longest, max(3.0, longest * height / width + 0.6))
    return (max(3.0, longest * width / height), longest + 0.6)


class FrameRecorder:
    """Streams ``(H, W, 3)`` frames to a video as they are added: ``.gif`` (pillow) or ``.mp4`` and the like
    (ffmpeg, written frame by frame, so a long episode is not held in memory). All frames must have the size
    of the first. Use as a context manager, or call ``close()``."""

    def __init__(self, path: str, fps: float = 10.0):
        self.path, self.fps = path, float(fps)
        self.n = 0
        self._fig = self._image = self._writer = None

    def add(self, frame) -> None:
        import matplotlib.pyplot as plt
        from matplotlib import animation

        frame = np.asarray(frame)
        if self._writer is None:
            h, w = frame.shape[:2]
            self._fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
            ax = self._fig.add_axes([0, 0, 1, 1])
            ax.set_axis_off()
            self._image = ax.imshow(frame)
            gif = self.path.lower().endswith(".gif")
            self._writer = animation.PillowWriter(fps=self.fps) if gif else animation.FFMpegWriter(fps=self.fps)
            self._writer.setup(self._fig, self.path, dpi=100)
        else:
            self._image.set_data(frame)
        self._writer.grab_frame()
        self.n += 1

    def close(self) -> None:
        if self._writer is not None:
            import matplotlib.pyplot as plt
            self._writer.finish()
            plt.close(self._fig)
            self._fig = self._image = self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def save_frames(frames, path: str, fps: float = 10.0) -> None:
    """Write ``rgb_array`` frames as a video: ``.gif`` (pillow) or ``.mp4`` and the like (ffmpeg)."""
    with FrameRecorder(path, fps) as video:
        for frame in frames:
            video.add(frame)
    if video.n == 0:
        raise ValueError("save_frames: no frames")
