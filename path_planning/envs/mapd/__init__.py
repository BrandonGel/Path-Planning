"""Lifelong MAPD as a multi-agent gym environment (PettingZoo ``ParallelEnv``); see ``env``.

The environment runs without extra packages (PettingZoo's base class is used when installed); its
Gymnasium spaces need ``gymnasium`` (the ``marl`` extra)."""
from path_planning.envs.mapd.backends import Backend, KinematicBackend, StepResult
from path_planning.envs.mapd.tasks import TaskBook


def __getattr__(name):
    if name in ("MAPDParallelEnv", "make_env"):
        from path_planning.envs.mapd import env
        return getattr(env, name)
    if name in ("MAPDRenderer", "FrameRecorder", "save_frames"):
        from path_planning.envs.mapd import render
        return getattr(render, name)
    raise AttributeError(name)


__all__ = ["MAPDParallelEnv", "make_env", "MAPDRenderer", "FrameRecorder", "save_frames", "Backend",
           "KinematicBackend", "StepResult", "TaskBook"]
