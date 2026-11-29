"""Policies that drive ``MAPDParallelEnv``: ``act(obs, infos, world) -> {agent: action}``."""
from path_planning.envs.mapd.policies.greedy import GreedyPolicy
from path_planning.envs.mapd.policies.neural_attf import NeuralATTFPolicy

__all__ = ["GreedyPolicy", "NeuralATTFPolicy"]
