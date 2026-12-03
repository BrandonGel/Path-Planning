"""Continuous Neural-ATTF (token passing with a SIPP low level; points or bodies, any roadmap) as a policy
of ``MAPDParallelEnv``. It drives the environment exactly as ``NeuralATTFPolicy`` does (see there)."""
from __future__ import annotations

from path_planning.envs.mapd.policies.neural_attf import NeuralATTFPolicy
from path_planning.multi_agent_planner.decentralized.continuous_neural_attf import ContinuousNeuralATTF


class ContinuousNeuralATTFPolicy(NeuralATTFPolicy):
    """``graph_map``, ``agents`` (the env's ``fleet``) and ``parking`` as for ``ContinuousNeuralATTF``; the
    other keyword arguments go to it (``heuristic_type``, ``timestep_duration``, ``exact_edges``, ...)."""

    name = "continuous_neural_attf"
    planner_class = ContinuousNeuralATTF

    def stats(self) -> dict:
        p = self.planner
        return {**super().stats(), "low_level_iterations": p.get_sipp_iterations(),
                "low_level_calls": p.get_sipp_calls()}
