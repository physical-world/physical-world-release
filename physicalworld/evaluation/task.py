"""Interface between the shared next-frame and rollout evaluation and one environment.

The loop in :mod:`physicalworld.evaluation.nonplanning` is written once. A
:class:`NonplanningTask` supplies what differs between environments: which
windows are evaluated and how a window is read. Its config
(the ``nonplanning`` section of ``configs/evaluation/<environment>.yaml``) names the segmentation classes and
whether metrics are pooled over windows.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

from physicalworld.evaluation.targets import target_episode_ids
from physicalworld.evaluation.common import evaluation_samples

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from physicalworld.datasets.common import ZarrEpisodes
    from physicalworld.datasets.pusht import PushTManifest

    Episodes = PushTManifest | ZarrEpisodes

PROTOCOLS = ("teacher_forced", "fixed_horizon", "open_loop")


class NonplanningTask:
    """One environment's side of the evaluation.

    By default teacher forcing covers every window of each target episode, in
    episode order, and each rollout protocol evaluates one window per target:
    fixed-horizon windows start at the target's ``current_row`` (0 when
    absent), open-loop windows at the first frame. Subclasses implement
    :meth:`read`.

    Args:
        collection: Episode collection the targets were sampled from.
        normalization: Training statistics of the evaluated model.
        image_size: Side length of the model's input images.
        frameskip: Simulator controls per world-model token.
        config: The composed ``nonplanning`` section: ``classes`` (mask label
            of each segmentation class), ``pooled``, ``fixed_horizon_tokens``,
            ``windows_per_episode`` (fixed-horizon windows drawn per target
            episode; ``None``: one, at the target's start) and
            ``rollout_initial_frames`` (observed frames before a
            ``fixed_horizon`` and an ``open_loop`` rollout).

    Attributes:
        classes: Segmentation class name to mask label.
        pooled: Whether metrics pool all windows (teacher forcing weighted by
            batch size, IoU from summed pixel counts, rollout image metrics
            over the whole sequence) instead of averaging batches and steps
            with equal weight.
    """

    def __init__(self, collection: Episodes, normalization: Mapping[str, Any],
                 image_size: int, frameskip: int, config: DictConfig) -> None:
        self.collection = collection
        self.normalization = normalization
        self.image_size = image_size
        self.frameskip = frameskip
        self.config = config
        self.classes = dict(config.classes)
        self.pooled = bool(config.pooled)

    def samples(self, targets: Mapping[str, Any], protocol: str, num_hist: int,
                window_frames: int | None, seed: int) -> Iterator[dict[str, Any]]:
        """Yield the windows of one protocol in evaluation order.

        Args:
            targets: Target manifest.
            protocol: One of :data:`PROTOCOLS`.
            num_hist: History length of the model.
            window_frames: Frames of the windows a Long History model's
                padded, variable-length histories extend, or ``None`` for other
                models.
            seed: Seed of random window choices.

        Yields:
            Windows as produced by
            :func:`physicalworld.evaluation.common.evaluation_samples`.
        """
        initial = self.config.rollout_initial_frames
        options = dict(frameskip=self.frameskip, num_hist=num_hist, fixed_horizon=self.config.fixed_horizon_tokens,
                       windows_per_episode=self.config.windows_per_episode, seed=seed,
                       fixed_horizon_initial_frames=initial.fixed_horizon, init_context=initial.open_loop,
                       window_frames=window_frames)
        if protocol == "teacher_forced":
            for episode in sorted(set(target_episode_ids(targets))):
                yield from evaluation_samples(self.collection, [episode], protocol, fixed_start=None, **options)
            return
        for target in targets["targets"]:
            yield from evaluation_samples(self.collection, [target["source_episode"]], protocol,
                                          fixed_start=target.get("current_row", 0), **options)

    def read(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Read one window.

        Returns:
            ``sample`` with the model ``observation``, the normalized
            ``action`` groups, the ``state`` and the segmentation ``masks`` of
            the target frames.
        """
        raise NotImplementedError
