"""Seeded or recorded evaluation donors shared by all conditioning methods."""
import json
from pathlib import Path

import numpy as np

from physicalworld.datasets.context import ContextSampler, clip_steps
from physicalworld.evaluation.targets import collection_identity, local_rng, manifest_text, target_episode_ids
from physicalworld.env.registry import get_env, load_collection
from physicalworld.runtime.paths import repo_path


def protocol_names(workflow):
    return ['planning'] if workflow == 'planning' else ['teacher_forced', 'fixed_horizon', 'open_loop']


def context_reader(environment):
    return get_env(environment).read_context


def evaluation_geometry(config):
    """Return the geometry of the evaluation Context clips of an experiment configuration.

    Args:
        config: Composed configuration; reads ``frameskip`` and the ``context`` section.

    Returns:
        ``frames`` (tokens per clip), ``frameskip``, ``fixed_start_step`` and
        the donors' ``min_episode_length_steps``.
    """
    return dict(frames=int(config.context.frames), frameskip=int(config.frameskip),
                fixed_start_step=config.context.fixed_start_step,
                min_episode_length_steps=int(config.context.eval.min_episode_length_steps))


def donor_collection(content, environment, settings):
    """The separate prompt collection a context manifest names in `donor_collection`, or None.

    Donor IDs then index that collection, an episode collection of the same environment opened with the
    target collection's ``settings``; it is checked against the recorded identity.
    Actions are still normalized with the target collection's statistics by the caller.
    """
    reference = content.get('donor_collection')
    if reference is None:
        return None
    donors = load_collection(environment, settings, reference['manifest'])
    if collection_identity(donors) != reference['data_identity']:
        raise ValueError('Donor collection differs from the one recorded in the context manifest')
    return donors


def resolve_contexts(collection, targets, geometry, workflow, source, seed, settings, frames):
    """Assign a Context clip to every target, for each protocol of the workflow.

    Args:
        collection: Target episode collection.
        targets: Target manifest.
        geometry: Evaluation clip geometry, from :func:`evaluation_geometry`.
        workflow: ``nonplanning`` or ``planning``.
        source: A context manifest to read, or ``None`` to sample one clip per
            target with ``seed``.
        seed: Sampling seed.
        settings: The ``collection`` section, for a separate donor collection.
        frames: Optional prompt length in tokens; recorded clips are cut to
            their first ``frames`` frames.

    Returns:
        The context manifest.
    """
    environment = targets['environment']
    episodes = target_episode_ids(targets)
    names = protocol_names(workflow)
    if frames is not None:
        length = clip_steps(int(frames), geometry['frameskip'])
        geometry = dict(geometry, frames=int(frames),
                        min_episode_length_steps=max(geometry['min_episode_length_steps'], length))
    result = dict(environment=environment, data_identity=collection_identity(collection), split='validation')
    if source is None:
        validation = sorted(collection.split_episode_ids()['validation'])
        conditions = collection.dynamics_ids(validation)
        sampler = ContextSampler(collection, validation, conditions,
                                 clip_steps(geometry['frames'], geometry['frameskip']), geometry['frameskip'],
                                 geometry['fixed_start_step'], geometry['min_episode_length_steps'], None)
        rows = []
        for episode in episodes:
            record = sampler.sample(episode, local_rng(seed, episode, 'context'))
            rows.append({key: int(record[key]) for key in ('target', 'donor', 'start')})
        return dict(result, geometry=geometry, protocols={name: rows for name in names}, context_seed=int(seed))
    content = json.loads(repo_path(source).read_text())
    if content['data_identity'] != collection_identity(collection) or content['environment'] != environment:
        raise ValueError('Context manifest is bound to another collection')
    if frames is None:
        if content['geometry'] != geometry:
            raise ValueError('Context geometry differs from the sampling protocol')
    else:
        recorded = content['geometry']
        if recorded['frameskip'] != geometry['frameskip'] or recorded['frames'] < geometry['frames']:
            raise ValueError('Context manifest clips cannot be cut to the requested prompt length')
        geometry = dict(recorded, frames=geometry['frames'])
    donors = donor_collection(content, environment, settings)
    assignments = {}
    for name in names:
        available = {row['target']: row for row in content['protocols'][name]}
        if len(available) != len(content['protocols'][name]):
            raise ValueError('Context manifest requires unique targets')
        assignments[name] = [available[episode] for episode in episodes]
        validate_context_records(collection, geometry, {episode: available[episode] for episode in episodes}, donors)
    result.update(geometry=geometry, protocols=assignments)
    for key in ('context_seed', 'donor_collection'):
        if content.get(key) is not None:
            result[key] = content[key]
    return result


def prepare_contexts(options, collection, targets, workflow, run):
    """Resolve the context manifest of a run and record it in the run directory.

    Args:
        options: Composed configuration of the run.
        collection: Target episode collection.
        targets: Target manifest.
        workflow: ``nonplanning`` or ``planning``.
        run: Run directory.

    Returns:
        The path of the written ``context_manifest.json`` and the manifest.
    """
    source = options.context_manifest
    manifest = resolve_contexts(collection, targets, evaluation_geometry(options), workflow, source,
                                options.context_seed, options.collection, options.context_frames)
    path = Path(run) / 'context_manifest.json'
    with path.open('x') as stream:
        stream.write(manifest_text(manifest))
    binding = Path(run) / 'sampling_sources.json'
    provenance = json.loads(binding.read_text())
    provenance['context_manifest'] = None if source is None else str(repo_path(source).resolve())
    binding.write_text(manifest_text(provenance))
    return path, manifest


def context_records(manifest, name):
    return {row['target']: row for row in manifest['protocols'][name]}


def check_geometry(geometry, context, frameskip):
    """Check that a model accepts the clips of a context manifest.

    Fixed-length models need the exact clip length; variable-length models
    accept ``min_frames`` up to ``frames`` frames.

    Args:
        geometry: The manifest's clip geometry.
        context: The model's ``context`` settings (``frames``, ``min_frames``).
        frameskip: The model's frameskip.

    Raises:
        ValueError: The model cannot take the clips.
    """
    if frameskip != geometry['frameskip']:
        raise ValueError('frameskip differs between the model and the Context clips')
    minimum = context['min_frames']
    if minimum is None:
        if context['frames'] != geometry['frames']:
            raise ValueError('Context clip length differs between the model and the sampling protocol')
    elif not minimum <= geometry['frames'] <= context['frames']:
        raise ValueError('Context clip length is outside the variable-length model range')


def validate_context_records(collection,geometry,records,donors=None):
    """Validate restored donors once at the manifest loading boundary.

    donors: optional separate prompt collection that holds the donor episodes; donors then come from its
    validation split and must share the target's dynamics group.
    """
    expected = geometry
    valid = set(collection.split_episode_ids()['validation'])
    length = clip_steps(expected['frames'], expected['frameskip'])
    minimum = expected['min_episode_length_steps']
    if donors is not None:
        donor_valid = set(donors.split_episode_ids()['validation'])
        for target,row in records.items():
            if target not in valid or row['donor'] not in donor_valid:
                raise ValueError('Fixed Context requires validation targets and validation donors')
            _,_,begin,end = donors.episode_info(row['donor'])
            if end-begin<minimum or not 0<=row['start']<=max(0,end-begin-length):
                raise ValueError('Fixed Context donor length or start differs from the bound protocol')
            if expected['fixed_start_step'] is not None and row['start']!=expected['fixed_start_step']:
                raise ValueError('Fixed Context start differs from the bound protocol')
        rows = list(records.values())
        target_groups = collection.dynamics_ids([row['target'] for row in rows])
        donor_groups = donors.dynamics_ids([row['donor'] for row in rows])
        if not (np.asarray(target_groups)==np.asarray(donor_groups)).all():
            raise ValueError('Fixed Context donor has different simulator physics')
        return
    for target,row in records.items():
        donor,start = row['donor'],row['start']
        if target==donor or target not in valid or donor not in valid:
            raise ValueError('Fixed Context requires distinct validation donors')
        _,_,begin,end = collection.episode_info(donor)
        if end-begin<minimum or not 0<=start<=max(0,end-begin-length):
            raise ValueError('Fixed Context donor length or start differs from the bound protocol')
        if expected['fixed_start_step'] is not None and start!=expected['fixed_start_step']:
            raise ValueError('Fixed Context start differs from the bound protocol')
    rows = list(records.values())
    target_groups = collection.dynamics_ids([row['target'] for row in rows])
    donor_groups = collection.dynamics_ids([row['donor'] for row in rows])
    if not (np.asarray(target_groups)==np.asarray(donor_groups)).all():
        raise ValueError('Fixed Context donor has different simulator physics')
