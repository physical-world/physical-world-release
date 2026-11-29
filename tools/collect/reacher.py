"""Paper damping-only Reacher collection with IID uniform controls."""

from itertools import groupby

import numpy as np

from physicalworld.env.reacher import ReacherEnv


PARAM_NAMES = ('link1_len', 'link1_mass', 'joint1_damping',
               'link2_len', 'link2_mass', 'joint2_damping')
DEFAULTS = (.12, .04188790204786391, .01, .10, .03560471674068432, .01)


def sample_table(n_dynamics, seed):
    """Draw the damping of each dynamics row by stratified sampling.

    Both joint dampings are stratified over ``[0.005, 0.02)`` independently;
    the other parameters keep ``DEFAULTS``.

    Args:
        n_dynamics: Number of dynamics rows.
        seed: Seed of the table.

    Returns:
        The parameters of each row and their raw and normalized arrays with the
        normalization statistics.
    """
    rng = np.random.default_rng(seed)
    unit = np.empty((n_dynamics, 2))
    for column in range(2):
        unit[:, column] = (rng.permutation(n_dynamics) + rng.random(n_dynamics)) / n_dynamics
    unit = unit[rng.permutation(n_dynamics)]
    values = np.tile(DEFAULTS, (n_dynamics, 1))
    values[:, [2, 5]] = .005 + unit * .015
    params = [dict(zip(PARAM_NAMES, map(float, row))) for row in values]
    raw = values.astype(np.float32)
    mean = raw.astype(np.float64).mean(0)
    std = raw.astype(np.float64).std(0)
    safe_std = np.where(std < 1e-8, 1, std)
    normed = ((raw.astype(np.float64) - mean) / safe_std).astype(np.float32)
    return dict(params=params, raw=raw, normed=normed,
                mean=mean.astype(np.float32), std=safe_std.astype(np.float32))


def episode_identity(dynamics_id, episode_index, seed, n_dynamics, seed_index_offset):
    """Seeds and split of one episode.

    Args:
        dynamics_id: Dynamics row.
        episode_index: Index of the episode within its dynamics row.
        seed: Seed of the collection.
        n_dynamics: Number of dynamics rows; the last tenth is validation.
        seed_index_offset: Shift of the dynamics index in the episode seeds.

    Returns:
        The episode identity.
    """
    # seed_index_offset shifts only the episode seeds (initial pose and actions), not the damping row or split,
    # so a collection can avoid reusing the main collection's seeds (which use dynamics indices 0-149).
    episode_seed = seed * 1_000_003 + (dynamics_id + seed_index_offset) * 10_007 + episode_index * 97
    return dict(dynamics_id=dynamics_id, episode_index_in_dynamics=episode_index,
                episode_seed=episode_seed, policy_seed=episode_seed + 17,
                split=int(dynamics_id >= round(.9 * n_dynamics)))


def episode_inputs(identity, length):
    """Initial joint state and the ``length`` uniform controls of an episode."""
    rng = np.random.default_rng(identity['episode_seed'])
    rng.integers(0, 2**31 - 1)
    qpos = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-np.deg2rad(160), np.deg2rad(160))], dtype=np.float32)
    actions = np.random.default_rng(identity['policy_seed']).uniform(-1, 1, (length, 2)).astype(np.float32)
    return np.r_[qpos, np.zeros(2, dtype=np.float32)], actions


def collect_episode(table, identity, length, image_size):
    """Simulate and render one episode of ``length`` controls."""
    dynamics = identity['dynamics_id']
    env = ReacherEnv(table['params'][dynamics], image_size)
    initial, actions = episode_inputs(identity, length)
    rgb, state = env.reset(initial)
    images, states = [], []
    for action in actions:
        images.append(rgb)
        states.append(state)
        rgb, state = env.step(action)
    states = np.stack(states)
    zeros = np.zeros_like(actions)
    return dict(img=np.stack(images), state=states, velocity=states[:, 2:].copy(),
                action=actions, executed_action=actions.copy(), policy_action=actions.copy(),
                raw_action_noise=zeros, action_noise=zeros.copy(),
                dynamics_id=np.full(length, dynamics, dtype=np.int64),
                physics_params_raw=np.broadcast_to(table['raw'][dynamics], (length, 6)).copy(),
                physics_params_normed=np.broadcast_to(table['normed'][dynamics], (length, 6)).copy(),
                noise_sigma=np.zeros(length, dtype=np.float32), noise_rho=np.zeros(length, dtype=np.float32),
                policy_subgoal=np.full((length, 2), np.nan, dtype=np.float32),
                policy_subgoal_resampled=np.zeros(length, dtype=bool))


def episode_masks(table, identity, episode, image_size):
    """Segmentation masks of every frame of an episode."""
    import mujoco
    env = ReacherEnv(table['params'][identity['dynamics_id']], image_size)
    masks = []
    for state in episode['state']:
        env.reset(state)
        segmentation = env.physics.render(height=image_size, width=image_size,
                                          camera_id=0, segmentation=True)
        ids, types = segmentation[..., 0], segmentation[..., 1]
        mask = np.zeros((image_size, image_size), dtype=np.uint8)
        for name, label in [('root', 1), ('arm', 1), ('hand', 2), ('finger', 2)]:
            geom = env.physics.model.name2id(name, 'geom')
            mask[(types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids == geom)] = label
        masks.append(mask)
    return np.stack(masks)


def _simulate(task):
    """One episode and its masks; a pure function of (table, identity), so worker order does not matter."""
    table, identity, length, image_size = task
    episode = collect_episode(table, identity, length, image_size)
    return episode, episode_masks(table, identity, episode, image_size)


def _chunked(pool, tasks, size):
    """Ordered results with at most two chunks in memory: the next chunk runs while this one is written."""
    from itertools import islice
    tasks = iter(tasks)
    chunk = list(islice(tasks, size))
    pending = pool.map_async(_simulate, chunk) if chunk else None
    while pending is not None:
        results = pending.get()
        chunk = list(islice(tasks, size))
        pending = pool.map_async(_simulate, chunk) if chunk else None
        yield from results


def collect(output, dynamics_ids, episode_indices, episodes_per_dynamics,
            length, image_size, n_dynamics, seed, workers, seed_index_offset):
    """Collect the episodes of the given dynamics rows and episode indices into ``output``.

    Args:
        output: Zarr store to create below ``logs/``.
        dynamics_ids: Dynamics rows to collect, or ``None`` for all.
        episode_indices: Episode indices per row, or ``None`` for all.
        episodes_per_dynamics: Episodes per dynamics row.
        length: Controls per episode.
        image_size: Side length of the rendered frames.
        n_dynamics: Number of dynamics rows.
        seed: Seed of the collection.
        workers: Processes that simulate episodes; 0 simulates in this process.
        seed_index_offset: Shift of the dynamics index in the episode seeds.

    Returns:
        The collection manifest.
    """
    from tools.collect.common import collection_indices
    dynamics_ids = collection_indices(dynamics_ids, n_dynamics, 'dynamics_ids')
    episode_indices = collection_indices(episode_indices, episodes_per_dynamics, 'episode_indices')
    config = dict(dynamics_ids=list(dynamics_ids), episode_indices=list(episode_indices),
                  length=length, image_size=image_size, n_dynamics=n_dynamics, seed=seed)
    if seed_index_offset:
        config['seed_index_offset'] = seed_index_offset
    table = sample_table(n_dynamics, seed)
    identities = [episode_identity(dynamics, index, seed, n_dynamics, seed_index_offset)
                  for dynamics in config['dynamics_ids'] for index in config['episode_indices']]
    return collect_table(output, table, identities, config, sampling=None, workers=workers)


def collect_table(output, table, identities, config, *, sampling, workers):
    """Simulate the given episodes and write the store, its masks and its manifest.

    Args:
        output: Zarr store to create below ``logs/``.
        table: Dynamics table from ``sample_table``.
        identities: Episode identities, grouped by dynamics row.
        config: Collection settings recorded with the store; reads ``length``,
            ``image_size`` and ``seed``.
        sampling: Sampling tables of an extrapolation collection, or ``None``.
        workers: Processes that simulate episodes; 0 simulates in this process.

    Returns:
        The collection manifest.
    """
    import zarr
    from pathlib import Path
    from tools.collect.common import prepare_output, append_episode, save_run, write_json, CollectionLog
    sampling_path = Path(output).with_suffix('.sampling.json')
    if sampling is not None and (sampling_path.exists() or sampling_path.is_symlink()):
        raise FileExistsError(sampling_path)
    path = prepare_output(output)
    groups = [(dynamics, list(rows)) for dynamics, rows in
              groupby(identities, key=lambda row: row['dynamics_id'])]
    env = 'reacher_extrapolation' if sampling is not None else 'reacher'
    with CollectionLog(path, env, len(groups), sum(len(rows) for _, rows in groups)) as progress:
        save_run(path, config)
        length, image_size = config['length'], config['image_size']
        root = zarr.open_group(str(path), mode='w-')
        mask_path = path.with_name(path.stem + '_mask.zarr')
        masks = zarr.open_group(str(mask_path), mode='w-')
        attrs = dict(schema_version='reacher_wthe.v4', env_name='reacher', policy='lewm_random',
                     frameskip=2, ep_len=length, img_size=image_size, seed=config['seed'],
                     param_names=list(PARAM_NAMES), physics_param_mean=table['mean'].tolist(),
                     physics_param_std=table['std'].tolist(), noise=dict(mode='none', rho=0.0, sigmas=[0.0]))
        if sampling is not None:
            attrs['sampling_tables'] = sampling
            write_json(sampling_path, sampling)
        root.attrs.update(attrs)
        masks.attrs.update(format_version='reacher_wthe.segmentation.v1',
                           labels={'0': 'background', '1': 'root+arm', '2': 'hand+finger'})
        recorded = []
        frames = 0
        # workers > 0 simulates episodes in forked processes, written in the serial order.
        tasks = ((table, identity, length, image_size) for _, rows in groups for identity in rows)
        pool = None
        if workers:
            import multiprocessing
            pool = multiprocessing.get_context('fork').Pool(workers)
        results = _chunked(pool, tasks, workers) if pool else map(_simulate, tasks)
        for dynamics, rows in groups:
            progress.start_group(dynamics)
            group_frames = frames
            for identity in rows:
                progress.episode = identity['episode_index_in_dynamics']
                episode, mask = next(results)
                frames += length
                metadata = dict(episode_ends=np.int64(frames), episode_dynamics_id=np.int64(identity['dynamics_id']),
                                episode_index_in_dynamics=np.int64(identity['episode_index_in_dynamics']),
                                episode_seed=np.int64(identity['episode_seed']), split=np.int8(identity['split']),
                                episode_noise_sigma=np.float32(0), episode_noise_rho=np.float32(0),
                                episode_gain_scale=np.float32(np.nan), episode_kp=np.float32(np.nan), episode_kd=np.float32(np.nan))
                append_episode(root, episode, metadata)
                append_episode(masks, {'img_mask': mask}, metadata)
                recorded.append(dict(identity, split='validation' if identity['split'] else 'train'))
            progress.complete_group(len(rows), frames - group_frames)
        if pool:
            pool.close()
            pool.join()
        manifest = dict(format_version='reacher_wthe.collection_manifest.v1', schema_version=attrs['schema_version'],
                        attrs=attrs, zarr_path=str(path), mask_zarr_path=str(mask_path), n_frames=frames,
                        n_episodes=len(recorded), physics_params_by_dynamics=table['params'], episode_identities=recorded)
        write_json(path.with_suffix('.manifest.json'), manifest)
        return manifest


def main():
    import hydra
    from omegaconf import OmegaConf
    from tools.collect.common import name_recipes_from_entry
    name_recipes_from_entry()
    @hydra.main(version_base=None, config_path='../../configs', config_name='entry/collect/reacher/release')
    def run(cfg):
        collect(**OmegaConf.to_container(cfg, resolve=True))
    run()


if __name__ == '__main__':
    main()
