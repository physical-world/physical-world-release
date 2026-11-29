"""Reacher data: the collection and its windows, Context clips, physics labels and evaluation targets."""

import numpy as np
import torch

from physicalworld.datasets.common import ZarrEpisodes, _read_window, preprocess_rgb, WindowDataset
from physicalworld.datasets.physics import frame_statistics


class ReacherEpisodes(ZarrEpisodes):
    in_memory = ("state", "action")



def reacher_normalization(collection):
    """Float32 sample statistics over training controls, matching the binding."""
    lengths = np.diff(np.r_[0, collection.episode_ends])
    training = np.repeat(collection.split == 0, lengths)
    actions = torch.from_numpy(collection.frames["action"][:][training]).float()
    return {"action_mean": actions.mean(0), "action_std": actions.std(0).clamp_min(1e-6),
            "action_frame_count": len(actions)}


def reacher_observation(rgb, raw_state, image_size, normalization):
    """Visual-only observations; preserve qpos/qvel solely for replay."""
    return {"visual": preprocess_rgb(rgb, image_size)}, raw_state


class ReacherDataset(WindowDataset):
    """Reacher controls pack five consecutive 2D actions; state is not an input."""

    observation = staticmethod(reacher_observation)
    hold_action = False


def reacher_target(collection, workflow, protocol, episode, rng):
    """One random start row of ``episode`` and the goal row ``goal_horizon_tokens`` tokens later, for both workflows."""
    _, _, begin, end = collection.episode_info(episode)
    gap = protocol['goal_horizon_tokens'] * protocol['frameskip']
    offset = int(rng.randint(end - begin - gap))
    rows = collection.root['data/state'].oindex[[begin + offset, begin + offset + gap]]
    return dict(source_episode=episode, dynamics_id=int(collection.dynamics[episode]),
                episode_seed=int(collection.seeds[episode]), current_row=offset, goal_row=offset + gap,
                history_rows=[offset], current_state=rows[0].tolist(), goal_state=rows[1].tolist())


def reacher_physics_labels(collection):
    """Joint dampings of every episode, normalized with their frame-weighted training statistics.

    Returns:
        ``(values, mean, std, names)``.
    """
    names = ['joint1_damping','joint2_damping']
    table = torch.tensor([[row[name] for name in names]
                          for row in collection.metadata['physics_params_by_dynamics']],dtype=torch.float32)
    raw = table[torch.from_numpy(collection.dynamics)]
    lengths = np.diff(np.r_[0,collection.episode_ends])
    mean,std = frame_statistics(raw,lengths,collection.split==0)
    return (raw-mean)/std,mean,std,names


def read_reacher_context(manifest,record,length,frameskip,image_size,normalization):
    from physicalworld.datasets.common import preprocess_rgb
    path,_,begin,end = manifest.episode_info(record['donor'])
    window = _read_window(manifest.data(path),begin+record['start'],length//frameskip,
                          frameskip,normalization['action_mean'],normalization['action_std'],episode_stop=end)
    return {'ctx_visual':preprocess_rgb(window['rgb'],image_size),'ctx_act':window['action']}
