"""Context clips and estimated physics that condition a model during evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalworld.datasets.context import FixedContexts
from physicalworld.evaluation.contexts import check_geometry, context_reader, context_records, donor_collection

if TYPE_CHECKING:
    import torch

    from physicalworld.env.registry import Episodes


def fixed_contexts(model: torch.nn.Module, image_size: int, context: Mapping[str, Any], frameskip: int,
                   collection: Episodes, settings: Mapping[str, Any], normalization: Mapping[str, Any],
                   assignments: Mapping[str, Any]) -> dict[str, FixedContexts]:
    """Encode the Context clip that the context manifest assigns to each target, per protocol.

    Donor clips come from a separate prompt collection when the manifest names
    one; their actions keep the target collection's normalization, as in
    prompt-strategy training.

    Args:
        model: World model that encodes the clips.
        image_size: Side length of the model's input images.
        context: The model's Context settings (``frames`` and ``min_frames``);
            checked against the manifest.
        frameskip: The model's frameskip.
        collection: Target episode collection.
        settings: The ``collection`` section, for a separate donor collection.
        normalization: Training statistics of the model.
        assignments: Context manifest.

    Returns:
        The encoded clips of each protocol.
    """
    check_geometry(assignments['geometry'], context, frameskip)
    reader = context_reader(assignments['environment'])
    donors = donor_collection(assignments, assignments['environment'], settings)
    source = collection if donors is None else donors
    return {protocol: FixedContexts(model, source, context_records(assignments, protocol), reader,
                                    assignments['geometry'], image_size, normalization)
            for protocol in assignments['protocols']}


def estimated_physics(estimator_path: str | Path, collection: Episodes, settings: Mapping[str, Any],
                      normalization: Mapping[str, Any], assignments: Mapping[str, Any],
                      device: str, physics_names: Sequence[str]) -> dict[str, Any]:
    """Estimate each target's physics from its assigned Context clip, per protocol.

    Donor clips come from a separate prompt collection when the manifest names
    one.

    Args:
        estimator_path: Physics estimator checkpoint.
        collection: Target episode collection.
        settings: The ``collection`` section, for a separate donor collection.
        normalization: Training statistics of the model, with the physics
            statistics the estimates are expressed in.
        assignments: Context manifest.
        device: Device of the estimator.
        physics_names: The Privileged Physics labels of the conditioned
            model, which the estimator must predict.

    Returns:
        The estimates of each protocol, indexable by episode.

    Raises:
        ValueError: The estimator belongs to another environment or predicts
            other physical parameters.
    """
    from physicalworld.models.estimator.estimated_physics import EstimatedPhysics
    from physicalworld.models.estimator.estimator import load_physics_estimator
    estimator, payload = load_physics_estimator(estimator_path, device)
    if payload['config']['environment'] != assignments['environment']:
        raise ValueError(f"{estimator_path} is a {payload['config']['environment']} estimator, "
                         f"not a {assignments['environment']} one")
    if list(payload['physics']['names']) != list(physics_names):
        raise ValueError(f"{estimator_path} estimates {payload['physics']['names']}, "
                         f"but the model is conditioned on {list(physics_names)}")
    check_geometry(assignments['geometry'], payload['config']['context'], payload['config']['frameskip'])
    reader = context_reader(assignments['environment'])
    donors = donor_collection(assignments, assignments['environment'], settings)
    source = collection if donors is None else donors
    return {protocol: EstimatedPhysics(estimator, payload, source, context_records(assignments, protocol), reader,
                                       normalization['physics_mean'], normalization['physics_std'])
            for protocol in assignments['protocols']}


def save_conditions(run: Path, contexts: Mapping[str, FixedContexts] | None,
                    estimates: Mapping[str, Any] | None) -> None:
    """Record the Context assignments and the physics estimates of a run, when present."""
    if contexts is not None:
        with (run / 'contexts.json').open('x') as stream:
            json.dump({key: {'assignments': value.records,
                             'encoded_shapes': {episode: list(row['ctx_emb'].shape) for episode, row in value.cache.items()}}
                       for key, value in contexts.items()}, stream, indent=2)
    if estimates is not None:
        with (run / 'estimated_physics.json').open('x') as stream:
            json.dump({key: value.estimates for key, value in estimates.items()}, stream, indent=2)
