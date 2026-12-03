"""Neural-ATTF on a grid for point particles (https://github.com/BrandonGel/Neural-ATTF), laid out as its
``Simulation/``: ``ATTF.py`` (the planner), ``CBS/`` (the low-level A* and its environment) and
``encoder.py`` (Neural STA*'s U-Net). For continuous roadmaps and agents with bodies see
``continuous_neural_attf``."""
from path_planning.multi_agent_planner.decentralized.neural_attf.ATTF import NeuralATTF

__all__ = ["NeuralATTF"]
