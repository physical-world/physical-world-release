"""PushT next-frame and rollout evaluation."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from physicalworld.evaluation.targets import target_episode_ids
from physicalworld.datasets.pusht import pusht_observation
from physicalworld.evaluation.common import evaluation_samples, read_evaluation_sample
from physicalworld.evaluation.segmentation import read_evaluation_masks, remap_masks
from physicalworld.evaluation.task import NonplanningTask


class PushTNonplanningTask(NonplanningTask):
    """PushT side of the evaluation.

    One pass over the target episodes, in target order, yields the windows of
    each protocol. Fixed-horizon windows are ``windows_per_episode`` random
    starts per episode, drawn by one generator across episodes. The recorded
    masks are remapped to the labels of ``config.classes`` by
    ``config.recorded_mask_labels``.

    Config keys: those of :class:`NonplanningTask`, ``windows_per_episode``
    and ``recorded_mask_labels``.
    """

    def samples(self, targets: Mapping[str, Any], protocol: str, num_hist: int,
                window_frames: int | None, seed: int) -> Iterator[dict[str, Any]]:
        initial = self.config.rollout_initial_frames
        return evaluation_samples(self.collection, target_episode_ids(targets), protocol, frameskip=self.frameskip,
                                  num_hist=num_hist, fixed_horizon=self.config.fixed_horizon_tokens,
                                  windows_per_episode=self.config.windows_per_episode, seed=seed, fixed_start=None,
                                  fixed_horizon_initial_frames=initial.fixed_horizon, init_context=initial.open_loop,
                                  window_frames=window_frames)

    def read(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        masks = read_evaluation_masks(self.collection, sample)
        return {**read_evaluation_sample(self.collection, sample, self.image_size, self.normalization,
                                         pusht_observation, hold_action=True),
                "masks": remap_masks(masks, self.config.recorded_mask_labels)}
