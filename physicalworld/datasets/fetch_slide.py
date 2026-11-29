"""FetchSlide data: the collection and its windows, Context clips, physics labels and evaluation targets."""


import numpy as np
import torch
from physicalworld.datasets.common import ConstantConditionDataset, ZarrEpisodes
from physicalworld.datasets.context import read_condition_context
from physicalworld.datasets.physics import frame_statistics


class FetchSlideEpisodes(ZarrEpisodes):
    """FetchSlide collection whose short episodes are left out of training and its statistics.

    Args:
        manifest: Path of the ``.zarr`` collection.
        min_episode_length_steps: Shortest episode kept in the splits of
            :func:`fetch_episode_ids` and in the physics statistics.
    """

    def __init__(self, manifest, min_episode_length_steps):
        super().__init__(manifest)
        self.min_episode_length_steps = min_episode_length_steps


def fetch_episode_ids(collection):
    """Return the training and validation episodes of at least ``min_episode_length_steps`` steps."""
    lengths = np.diff(np.r_[0, collection.episode_ends])
    return {name: [i for i in ids if lengths[i] >= collection.min_episode_length_steps]
            for name, ids in collection.split_episode_ids().items()}


def fetch_conditions(collection, episode_ids):
    """Two recorded 4D hit rows, flattened once per episode; no retraction rows."""
    starts = np.r_[0, collection.episode_ends[:-1]][episode_ids]
    rows = (starts[:, None] + np.arange(2)).reshape(-1)
    return torch.from_numpy(collection.frames['action'].oindex[rows]).float().reshape(-1, 8)


def fetch_normalization(collection):
    conditions = fetch_conditions(collection, fetch_episode_ids(collection)['train'])
    return dict(action_mean=conditions.mean(0), action_std=conditions.std(0).clamp_min(1e-6),
                action_episode_count=len(conditions))


class FetchSlideDataset(ConstantConditionDataset):
    def raw_conditions(self):
        return fetch_conditions(self.manifest, self.episode_ids)


def fetch_target(collection, workflow, protocol, episode, rng):
    """The recorded hit of ``episode``; for planning, only episodes whose puck settles with an aligned tail."""
    _, _, begin, end = collection.episode_info(episode)
    meta = collection.root['meta']
    record = dict(source_episode=episode, dynamics_id=int(collection.dynamics[episode]),
                  episode_index_in_dynamics=int(meta['episode_index_in_dynamics'][episode]),
                  episode_length=end-begin)
    if workflow != 'planning':
        return record
    goal = end-begin-1
    last = goal // protocol['frameskip'] * protocol['frameskip']
    current, final, wm = collection.root['data/state'].oindex[[begin, end-1, begin+last]]
    tail_error = float(np.linalg.norm(final[3:5]-wm[3:5]))
    if tail_error > protocol['tail_alignment_limit_m']:
        return None
    record.update(collection.episode_physics(episode))
    record.update(current_row=0, goal_row=goal, last_wm_row=last,
                  wm_horizon_tokens=last//protocol['frameskip'], tail_alignment_raw_steps=goal-last,
                  goal_puck_x=float(final[3]), goal_puck_y=float(final[4]),
                  current_state=current.tolist(), goal_state=final.tolist(),
                  tail_puck_xy_delta_m=tail_error, terminal_reason='settled',
                  gt_action_xy=meta['episode_action_xy'][episode].tolist())
    for key in ('terminal_step', 'retraction_start_step', 'retraction_step', 'park_position'):
        record[key] = np.asarray(meta[key][episode]).tolist()
    return record


def fetch_slide_physics_labels(collection):
    """Mass, friction and fluid density of every episode, normalized with frame-weighted training statistics.

    Returns:
        ``(values, mean, std, names)``.
    """
    names = ['mass','friction','fluid_density']
    starts = np.r_[0,collection.episode_ends[:-1]]
    raw = torch.from_numpy(np.column_stack([collection.root['data'][key].oindex[starts] for key in names])).float()
    lengths = np.diff(np.r_[0,collection.episode_ends])
    mean,std = frame_statistics(raw,lengths,(collection.split==0)&(lengths>=collection.min_episode_length_steps))
    return (raw-mean)/std,mean,std,names


def read_fetch_context(manifest,record,length,frameskip,image_size,normalization):
    from physicalworld.datasets.fetch_slide import fetch_conditions
    raw = fetch_conditions(manifest,[record['donor']])[0]
    return read_condition_context(manifest,record,length,frameskip,image_size,normalization,raw)


def fetch_planning_eligible(collection):
    """Mask of the episodes eligible as planning targets: those in which the puck came to rest."""
    settled = collection.metadata["attrs"]["terminal_codes"]["settled"]
    return collection.root["meta/terminal_reason"][:] == settled
