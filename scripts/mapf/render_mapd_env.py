"""Render a MAPD environment episode: a live window, a video, and/or PNG snapshots.

Runs a policy through ``MAPDParallelEnv`` (same scenario arguments as ``run_mapd_env.py``) and draws it
with ``MAPDRenderer``: agent footprints and headings, kept paths, trails, open tasks and their claimers.

::

    # live window (the default when no output is given); the last frame stays open at the end
    python scripts/mapf/render_mapd_env.py --tasks config/tasks.yaml --agents config/agents.yaml

    # step through it: a key press or click advances one tick
    python scripts/mapf/render_mapd_env.py --tasks config/tasks.yaml --agents config/agents.yaml --step

    # video of ticks 50-150, every 2nd tick, without a window
    python scripts/mapf/render_mapd_env.py --tasks config/tasks.yaml --agents config/agents.yaml \\
        --no-show --video run.mp4 --start 50 --stop 150 --every 2

    # PNG snapshots at chosen ticks
    python scripts/mapf/render_mapd_env.py --tasks config/tasks.yaml --agents config/agents.yaml \\
        --no-show --snapshots figs/mapd --at 0 40 100

Closing the live window stops drawing; the episode still runs to the end and the summary is printed.
"""
from __future__ import annotations

import argparse
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (_PROJECT_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_mapd_env import add_scenario_args, build  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_scenario_args(ap)
    out = ap.add_argument_group("output")
    out.add_argument("--no-show", action="store_true", help="no live window")
    out.add_argument("--step", action="store_true", help="live window: wait for a key press / click each tick")
    out.add_argument("--video", default=None, help="write the frames to this .gif / .mp4")
    out.add_argument("--snapshots", default=None, help="directory for PNG frames (all drawn ticks, or --at)")
    out.add_argument("--at", type=int, nargs="+", default=None, help="ticks to snapshot (with --snapshots)")
    out.add_argument("--start", type=int, default=0, help="first tick to draw")
    out.add_argument("--stop", type=int, default=None, help="last tick to draw (default: the end)")
    out.add_argument("--every", type=int, default=1, help="draw every N-th tick")
    out.add_argument("--fps", type=float, default=10.0, help="live window / video frames per second")
    out.add_argument("--no-hold", action="store_true", help="close the live window when the episode ends")
    look = ap.add_argument_group("appearance")
    look.add_argument("--trail", type=int, default=20, help="past ticks of motion to draw (0: none)")
    look.add_argument("--no-paths", action="store_true", help="hide the agents' kept paths")
    look.add_argument("--no-tasks", action="store_true", help="hide the open tasks")
    look.add_argument("--no-labels", action="store_true", help="hide agent and task names")
    look.add_argument("--no-roadmap", action="store_true", help="hide the roadmap edges")
    look.add_argument("--figsize", type=float, nargs=2, default=None, metavar=("W", "H"))
    args = ap.parse_args(argv)

    show = not args.no_show
    if not show and not args.video and not args.snapshots:
        ap.error("nothing to do: --no-show needs --video and/or --snapshots")
    if args.at and not args.snapshots:
        ap.error("--at needs --snapshots")
    if not show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from path_planning.envs.mapd import MAPDRenderer, save_frames

    env, policy, obs, infos, _ = build(args)
    renderer = MAPDRenderer(env, "human" if show else "rgb_array", roadmap=not args.no_roadmap,
                            trail=args.trail, show_paths=not args.no_paths, show_tasks=not args.no_tasks,
                            show_labels=not args.no_labels, fps=args.fps,
                            figsize=tuple(args.figsize) if args.figsize else None)
    if args.snapshots:
        os.makedirs(args.snapshots, exist_ok=True)
    at = set(args.at or [])
    frames, saved = [], 0

    def in_range(t) -> bool:
        inside = t >= args.start and (args.stop is None or t <= args.stop)
        return inside and (t - args.start) % max(args.every, 1) == 0

    def draw(t) -> None:
        nonlocal show, saved
        if show and renderer.vis is not None and not plt.fignum_exists(renderer.vis.fig.number):
            print("window closed: no more live drawing (the episode keeps running)")
            show = False
            renderer.close()
            renderer.mode = "rgb_array"                   # keep recording off-screen
            plt.ioff()
        ranged = in_range(t)
        live, record = show and ranged, bool(args.video) and ranged
        snap = bool(args.snapshots) and (t in at if at else ranged)
        if not (live or record or snap):
            return
        renderer.render()                                 # live: updates the window
        if live and args.step:
            plt.waitforbuttonpress()
        if record or snap:
            img = renderer.frame()
            if record:
                frames.append(img)
            if snap:
                plt.imsave(os.path.join(args.snapshots, f"t{t:05d}.png"), img)
                saved += 1

    draw(env.t)
    while env.agents:
        obs, _, _, _, infos = env.step(policy.act(obs, infos, env.world()))
        draw(env.t)

    summary = env.summary({"policy": policy.name})
    print(f"{policy.name}: completed {summary['completed_tasks']}/{summary['target_tasks']} tasks in "
          f"{summary['steps']} ticks | collisions during the run {summary['collisions_during_run']}")
    if args.video and frames:
        save_frames(frames, args.video, fps=args.fps)
        print(f"  saved {args.video} ({len(frames)} frames)")
    if args.snapshots:
        print(f"  saved {saved} PNG(s) in {args.snapshots}")
    if show and not args.no_hold and renderer.vis is not None and plt.fignum_exists(renderer.vis.fig.number):
        plt.ioff()
        plt.show()
    renderer.close()
    env.close()
    return summary


if __name__ == "__main__":
    main()
