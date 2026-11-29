"""Deterministic evaluation selection, independent of model and global RNG state."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from physicalworld.env.registry import get_env
from physicalworld.runtime.paths import repo_path


def manifest_text(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'


def local_rng(seed, episode, purpose):
    # Stable across processes; Python's salted hash() must not seed sampling.
    digest = hashlib.sha256(f'{int(seed)}:{int(episode)}:{purpose}'.encode()).digest()
    return np.random.RandomState(int.from_bytes(digest[:4], 'little'))


def collection_identity(collection):
    metadata = collection.metadata
    return metadata.get('episode_identity_sha256') or hashlib.sha256(manifest_text(metadata).encode()).hexdigest()


def target_episode_ids(manifest):
    return [row['source_episode'] for row in manifest['targets']]


def check_target_geometry(manifest, frameskip):
    if manifest['protocol']['frameskip'] != frameskip:
        raise ValueError('Target frameskip differs from the evaluation reader and model')


def generate_targets(collection, environment, workflow, protocol, num_targets, seed):
    ids = sorted(collection.split_episode_ids()['validation'])
    groups = defaultdict(list)
    for episode, condition in target_candidates(collection, environment, workflow, protocol, ids):
        groups[condition].append(episode)
    available = sum(map(len, groups.values()))
    if num_targets < 1 or num_targets > available:
        raise ValueError(f'Requested {num_targets} targets from {available} candidates')
    queues = []
    for condition in sorted(groups):
        candidates = sorted(groups[condition])
        order = local_rng(seed, condition, 'target-order').permutation(len(candidates))
        queues.append(iter([candidates[int(index)] for index in order]))
    records = []
    while queues and len(records) < num_targets:
        remaining = []
        for queue in queues:
            record = None
            for episode in queue:
                record = get_env(environment).target_record(collection, workflow, protocol, episode,
                                       local_rng(seed, episode, 'target-offset'))
                if record is not None:
                    break
            if record is not None:
                records.append(record)
                remaining.append(queue)
            if len(records) == num_targets:
                break
        queues = remaining
    if len(records) != num_targets:
        raise ValueError(f'Only {len(records)} eligible targets; requested {num_targets}')
    return dict(environment=environment, data_identity=collection_identity(collection), split='validation',
                protocol=protocol, target_seed=int(seed), targets=records)


def resolve_targets(collection, environment, workflow, protocol, path, num_targets, seed):
    """Sample ``num_targets`` targets with ``seed``, or read the manifest at ``path``.

    A manifest is read in full when ``num_targets`` is ``None`` (an
    evaluation with a target manifest); a reduced run reads its first
    ``num_targets`` targets.
    """
    if num_targets is not None and num_targets < 1:
        raise ValueError('num_targets must be positive')
    if path is None:
        return generate_targets(collection, environment, workflow, protocol, num_targets, seed)
    source = json.loads(repo_path(path).read_text())
    count = len(source['targets']) if num_targets is None else num_targets
    if count < 1 or count > len(source['targets']):
        raise ValueError('num_targets exceeds the nonempty target manifest')
    if source['environment'] != environment or source['data_identity'] != collection_identity(collection):
        raise ValueError('Target manifest is bound to another collection')
    result = dict(source, targets=source['targets'][:count])
    episodes = target_episode_ids(result)
    valid = set(collection.split_episode_ids()['validation'])
    if len(set(episodes)) != len(episodes) or any(episode not in valid for episode in episodes):
        raise ValueError('Targets must be unique validation episodes')
    return result


def prepare_targets(options, collection, environment, workflow, run):
    """Sample or read the targets of a run and record them in the run directory.

    A target manifest is evaluated in full; otherwise ``sampling.num_targets``
    targets are sampled with ``target_seed``. A reduced run keeps one target.

    Returns:
        The path of the written ``target_manifest.json``, the manifest and the
        ``sampling`` section.
    """
    protocol = OmegaConf.to_container(options.sampling, resolve=True)
    count = 1 if options.inspection else None if options.target_manifest is not None else protocol['num_targets']
    manifest = resolve_targets(collection, environment, workflow, protocol['target'][workflow],
                               options.target_manifest, count, options.target_seed)
    path = Path(run) / 'target_manifest.json'
    with path.open('x') as stream:
        stream.write(manifest_text(manifest))
    provenance = dict(target_manifest=None if options.target_manifest is None
                      else str(repo_path(options.target_manifest).resolve()))
    (Path(run) / 'sampling_sources.json').write_text(manifest_text(provenance))
    return path, manifest, protocol


def target_candidates(collection, environment, workflow, protocol, ids):
    spec = get_env(environment)
    conditions = collection.dynamics_ids(ids)
    eligible = None
    if workflow == 'planning' and spec.planning_eligible is not None:
        eligible = spec.planning_eligible(collection)
    for episode, condition in zip(ids, conditions):
        _, _, begin, end = collection.episode_info(episode)
        if eligible is not None and not eligible[episode]:
            continue
        if end - begin >= spec.target_min_length(protocol):
            yield episode, int(condition)
