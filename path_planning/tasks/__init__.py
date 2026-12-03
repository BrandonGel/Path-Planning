"""Fleets and task streams: from files (``config/agents.yaml``, ``config/tasks.yaml``), random
(``TaskGenerator.generate``) or a list made beforehand (``TaskGenerator.from_list``)."""
from path_planning.tasks.task_generator import TaskGenerator

__all__ = ["TaskGenerator"]
