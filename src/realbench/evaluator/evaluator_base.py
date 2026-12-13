import traceback
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from realbench.data_model.simulation import RewardInfo
from realbench.data_model.tasks import Task
from realbench.utils.errors import error_detail, safe_error_text

TrajectoryItemType = TypeVar("TrajectoryItemType")


def evaluation_error_info(error: Exception) -> dict:
    """Classify a scoring failure without replacing its completed conversation."""
    components = {
        "/gaia2/scoring.py": "env_assertion",
        "/gaia2/compact_replies.py": "reply_assertion",
        "/environment/replay.py": "env_assertion",
    }
    component = next(
        (
            name
            for frame in traceback.extract_tb(error.__traceback__)
            for filename, name in components.items()
            if frame.filename.endswith(filename)
        ),
        "unknown",
    )
    return {
        "error_type": type(error).__name__,
        "message": safe_error_text(str(error)),
        "component": component,
        "error_detail": error_detail(error, include_message=True),
    }


class EvaluatorBase(ABC, Generic[TrajectoryItemType]):
    """
    Base class for all Evaluators.
    Evaluators are responsible for evaluating a simulation.
    """

    @classmethod
    @abstractmethod
    def calculate_reward(
        cls,
        task: Task,
        full_trajectory: list[TrajectoryItemType],
        **kwargs: Any,
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation.
        """
        pass
