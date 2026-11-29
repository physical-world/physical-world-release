"""Dataset construction shared by the trainers.

The DINO-WM, LeWM and LeWM decoder trainers build their windows, Privileged
Physics labels and Context clips here; the physics estimator uses the same
Context sampler. A reduced run (inspection) keeps the first window of each of
the first ``training.batch_size`` episodes of every split. The values that
differ between environments and methods come from each trainer's
configuration and are passed in explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from torch.utils.data import Subset

from physicalworld.datasets.context import ContextDataset, ContextSampler, SameEpisodeContexts, clip_steps
from physicalworld.datasets.physics import PrivilegedPhysicsDataset

if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset

    from physicalworld.env.registry import EnvSpec, Episodes


def first_groups(collection: Episodes, episode_ids: Sequence[int], count: int) -> list[int]:
    """Keep the episodes of the first ``count`` dynamics groups.

    Groups are ordered by their first episode in ``episode_ids``. Every kept
    group keeps all of its episodes, so Context donors within a group are
    unchanged.

    Args:
        collection: Episode collection.
        episode_ids: Episodes to filter, in collection order.
        count: Number of groups to keep.

    Returns:
        The kept episodes, in their original order.

    Raises:
        ValueError: ``count`` is not between 1 and the number of groups.
    """
    groups = [int(group) for group in collection.dynamics_ids(episode_ids)]
    order = list(dict.fromkeys(groups))
    if not 0 < count <= len(order):
        raise ValueError(f"train_groups must be in [1, {len(order)}]")
    keep = set(order[:count])
    return [episode for episode, group in zip(episode_ids, groups) if group in keep]


def context_settings(config: Any, bound: Any) -> dict[str, Any] | None:
    """Return the training Context clip settings of a run, or ``None`` for a model without clips.

    Args:
        config: Composed training configuration; reads ``context``
            (``fixed_start_step`` and ``train``).
        bound: Model configuration; reads ``frameskip`` and ``context``
            (``frames``, ``min_frames``).

    Returns:
        The settings of :func:`build_context_sampler`.
    """
    if bound.context is None:
        return None
    return dict(frames=int(bound.context.frames), frameskip=int(bound.frameskip),
                fixed_start_step=config.context.fixed_start_step,
                min_episode_length_steps=int(config.context.train.min_episode_length_steps),
                min_frames=bound.context.min_frames, same_episode=bool(config.context.train.same_episode))


def build_context_sampler(collection: Episodes, episode_ids: Sequence[int],
                          context: Mapping[str, Any]) -> ContextSampler:
    """Build the sampler that picks a Context clip for a target episode.

    Args:
        collection: Episode collection.
        episode_ids: Episodes of one split; donors are drawn among them.
        context: ``frames`` (tokens per clip, the longest one for
            variable-length clips) ``frameskip`` steps apart,
            ``fixed_start_step`` (the first step of every clip, or ``None``
            for a random start), the donors' ``min_episode_length_steps``,
            ``min_frames`` (variable-length clips of ``min_frames`` up to
            ``frames`` frames, or ``None``) and ``same_episode``.

    Returns:
        ``SameEpisodeContexts`` when ``same_episode`` is set, otherwise a
        ``ContextSampler`` that pairs episodes within ``collection.dynamics_ids``
        groups.

    Raises:
        ValueError: Variable-length clips with donors shorter than the
            longest clip.
    """
    length = clip_steps(context["frames"], context["frameskip"])
    if context["same_episode"]:
        return SameEpisodeContexts(collection, episode_ids, length, context["frameskip"])
    minimum = context["min_episode_length_steps"]
    if context["min_frames"] is not None and minimum < length:
        raise ValueError(f"Variable-length Context clips need donors of at least {length} steps; "
                         f"min_episode_length_steps is {minimum}")
    return ContextSampler(collection, episode_ids, collection.dynamics_ids(episode_ids), length,
                          context["frameskip"], context["fixed_start_step"], minimum, context["min_frames"])


def build_datasets(spec: EnvSpec, collection: Episodes, splits: Mapping[str, Sequence[int]],
                   normalization: Mapping[str, Any], *, num_frames: int, frameskip: int, image_size: int,
                   window_frames: int | None, physics: torch.Tensor | None, context: Mapping[str, Any] | None,
                   inspection_batch_size: int | None) -> dict[str, Dataset[Any]]:
    """Build the training and validation datasets of one run.

    Each split is the windows of its episodes, with the episode's Privileged
    Physics label added when ``physics`` is given and a Context clip from
    another episode of the split added when ``context`` is given.

    Args:
        spec: Environment specification.
        collection: Episode collection.
        splits: Episode IDs of each split.
        normalization: Training statistics.
        num_frames: Observed and predicted frames per window.
        frameskip: Simulator steps per world-model token.
        image_size: Side length of the model's input images.
        window_frames: Long History: the frames of the windows that are placed,
            which may run past the episode end by repeating its last frame;
            ``None`` for other models.
        physics: Privileged Physics label of every episode of the collection,
            or ``None``.
        context: Settings of :func:`build_context_sampler`, or ``None``.
        inspection_batch_size: A reduced run keeps the first window of each of
            the first ``inspection_batch_size`` episodes of every split (Context
            donors still come from the whole split); ``None`` for a full run.

    Returns:
        The dataset of each split.
    """
    datasets = {}
    for phase, ids in splits.items():
        selected = ids if inspection_batch_size is None else list(ids[:inspection_batch_size])
        windows = spec.dataset(collection, selected, num_frames, frameskip, image_size, normalization,
                               window_frames=window_frames)
        dataset = windows
        if physics is not None:
            dataset = PrivilegedPhysicsDataset(dataset, physics[selected])
        if context is not None:
            dataset = ContextDataset(dataset, build_context_sampler(collection, ids, context), spec.read_context,
                                     image_size, normalization)
        if inspection_batch_size is not None:
            dataset = Subset(dataset, [0, *windows.window_stops[:-1]])
        datasets[phase] = dataset
    return datasets
