"""Environment specification registry and lazy spec loader.

Defines :class:`EnvSpec`, which maps each physical environment to its dataset,
context, physics-conditioning, evaluation, and planning components without
eagerly importing environment modules at module import time.

Numerical hyperparameters that affect training or evaluation outcomes (such as
frameskip, context start offsets, planning seeds, and video FPS) belong in
``configs/`` rather than in :class:`EnvSpec`.

Note:
    Call :func:`get_env` inside functions rather than at module top level so
    callers and environment spec modules can share utilities without introducing
    circular imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from physicalworld.datasets.common import ZarrEpisodes
    from physicalworld.datasets.pusht import PushTManifest
    from physicalworld.evaluation.task import NonplanningTask
    from physicalworld.planning.task import PlanningTask

    Episodes = PushTManifest | ZarrEpisodes


@dataclass(frozen=True)
class EnvSpec:
    """Classes and functions of one environment. No field has a default.

    Attributes:
        name: Canonical name: ``pusht``, ``reacher``, ``fetch_slide`` or ``beerpong``.
        episodes: Episode collection class, built from the ``collection``
            section of ``configs/env/<name>.yaml`` as ``episodes(manifest=...,
            **settings)``. A
            collection's ``dynamics_ids(episode_ids)`` names the physical-parameter
            group of each episode; Context donors and targets are paired within a
            group.
        dataset: Windowed dataset class, built as ``dataset(collection, episode_ids,
            num_frames, frameskip, img_size, normalization, window_frames)``.
        normalization: ``normalization(collection) -> dict`` of training statistics.
        split: ``split(collection) -> {'train': ids, 'validation': ids}``.
        physics_labels: ``physics_labels(collection) -> (values, mean, std, names)``,
            the Privileged Physics labels for every episode as the model receives
            them, the statistics stored in the normalization and the name of each
            label.
        read_context: ``read_context(collection, record, length, frameskip, img_size,
            normalization)``, reads one Context clip.
        target_record: ``target_record(collection, workflow, protocol, episode, rng)
            -> dict | None``, one evaluation target of an episode.
        target_min_length: ``target_min_length(protocol) -> int``, the shortest
            episode, in steps, that may hold a target of the target protocol.
        planning_eligible: ``planning_eligible(collection) -> bool array`` over all
            episodes, or ``None`` when every episode may be a planning target.
        nonplanning_task: Environment side of the next-frame and rollout evaluation.
        planning_task: Environment side of planning.
    """

    name: str
    episodes: type
    dataset: type
    normalization: Callable
    split: Callable
    physics_labels: Callable
    read_context: Callable
    target_record: Callable
    target_min_length: Callable[[Mapping[str, Any]], int]
    planning_eligible: Callable | None
    nonplanning_task: type[NonplanningTask]
    planning_task: type[PlanningTask]


_MODULES = {
    name: f"physicalworld.env.specs.{name}"
    for name in ("pusht", "reacher", "fetch_slide", "beerpong")
}


def get_env(name: str) -> EnvSpec:
    """Return the ``EnvSpec`` of an environment.

    Imports ``physicalworld.env.specs.<name>`` and returns its ``SPEC``.

    Raises:
        ValueError: ``name`` is not a known environment. The message lists the
            known names.
    """
    module_path = _MODULES.get(name)
    if module_path is None:
        known = ", ".join(sorted(_MODULES))
        raise ValueError(f"Unknown environment {name!r}; expected one of: {known}")
    return importlib.import_module(module_path).SPEC


def load_collection(environment: str, settings: Mapping[str, Any], manifest: str | None = None) -> Episodes:
    """Open an episode collection of an environment.

    Args:
        environment: Environment name.
        settings: The ``collection`` section of ``configs/env/<environment>.yaml``.
        manifest: Another collection of the environment to open with the same
            settings, or ``None`` for ``settings['manifest']``.

    Returns:
        The collection. A relative manifest path is relative to the repository
        root.
    """
    from physicalworld.runtime.paths import repo_path
    arguments = dict(settings)
    arguments['manifest'] = repo_path(arguments['manifest'] if manifest is None else manifest)
    return get_env(environment).episodes(**arguments)
