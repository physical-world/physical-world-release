"""Reacher next-frame and rollout evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from physicalworld.datasets.reacher import reacher_observation
from physicalworld.evaluation.common import read_evaluation_sample, recorded_masks
from physicalworld.evaluation.task import NonplanningTask


class ReacherNonplanningTask(NonplanningTask):
    """Reacher side of the evaluation: recorded joint torques; padding actions are zero."""

    def read(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        return {**read_evaluation_sample(self.collection, sample, self.image_size, self.normalization,
                                         reacher_observation, hold_action=False),
                "masks": recorded_masks(self.collection, sample)}
