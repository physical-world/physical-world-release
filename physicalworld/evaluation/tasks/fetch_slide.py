"""FetchSlide next-frame and rollout evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from physicalworld.datasets.fetch_slide import fetch_conditions
from physicalworld.evaluation.common import read_condition_sample, recorded_masks
from physicalworld.evaluation.task import NonplanningTask


class FetchSlideNonplanningTask(NonplanningTask):
    """FetchSlide side of the evaluation: every window shares the episode's recorded hit."""

    def read(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        condition = fetch_conditions(self.collection, [sample["episode_id"]])[0]
        return {**read_condition_sample(self.collection, sample, self.image_size, self.normalization, condition),
                "masks": recorded_masks(self.collection, sample)}
