"""BeerPong data: the collection and its windows, Context clips, physics labels and evaluation targets."""
from functools import cached_property

import numpy as np

from physicalworld.datasets.common import ZarrEpisodes
from physicalworld.datasets.context import read_condition_context


class BeerPongEpisodes(ZarrEpisodes):
    @cached_property
    def episode_actions(self):
        """One raw throw per episode, read once instead of per sample."""
        return self.root['meta/episode_action'][:]

    def episode_physics(self, episode_id):
        return {name: float(self.root[f'meta/episode_{name}'][episode_id])
                for name in ('contact_damping', 'cup_body_y')}


import torch
from physicalworld.datasets.common import ConstantConditionDataset


def beerpong_conditions(collection, episode_ids):
    return torch.from_numpy(collection.episode_actions[episode_ids]).float()


def beerpong_normalization(collection):
    actions = beerpong_conditions(collection, collection.split_episode_ids()['train'])
    return dict(action_mean=actions.mean(0), action_std=actions.std(0).clamp_min(1e-6),
                action_episode_count=len(actions))


class BeerPongDataset(ConstantConditionDataset):
    def raw_conditions(self):
        return beerpong_conditions(self.manifest, self.episode_ids)


def beerpong_target(collection, workflow, protocol, episode, rng):
    """The recorded throw of ``episode``; for planning, a replay of it must land in the cup and end within
    ``gt_replay_endpoint_limit_m`` of the recorded ball position."""
    meta = collection.root['meta']
    record = dict(source_episode=episode, dynamics_id=int(collection.dynamics[episode]),
                  episode_index_in_dynamics=int(meta['episode_index_in_dynamics'][episode]))
    if workflow != 'planning':
        return record
    from physicalworld.env.beerpong import BeerPongEnv
    _, _, begin, end = collection.episode_info(episode)
    goal = collection.root['data/state'][end-1]
    action = meta['episode_action'][episode]
    physics = collection.episode_physics(episode)
    env = BeerPongEnv(physics)
    try:
        replay = env.rollout(action)
    finally:
        env.close()
    error = float(np.linalg.norm(replay['qpos'][-1, 7:10]-goal[7:10]))
    if not replay['final_in_cup'] or error > protocol['gt_replay_endpoint_limit_m']:
        return None
    record.update(physics)
    record.update(gt_action=action.tolist(), current_row=0, goal_row=end-begin-1,
                  wm_horizon_tokens=(end-begin-1)//protocol['frameskip'],
                  goal_ball_xyz=goal[7:10].tolist(), gt_replay_endpoint_error_m=error)
    return record


def beerpong_physics_labels(collection):
    """Contact damping of every episode, normalized with episode-weighted training statistics.

    Returns:
        ``(values, mean, std, names)``.
    """
    raw = torch.from_numpy(collection.root['meta/episode_contact_damping'][:]).float().reshape(-1,1)
    training = raw[collection.split==0]
    mean,std = training.mean(0),training.std(0).clamp_min(1e-6)
    return (raw-mean)/std,mean,std,['contact_damping']


def read_beerpong_context(manifest,record,length,frameskip,image_size,normalization):
    from physicalworld.datasets.beerpong import beerpong_conditions
    raw = beerpong_conditions(manifest,[record['donor']])[0]
    return read_condition_context(manifest,record,length,frameskip,image_size,normalization,raw)


def beerpong_planning_eligible(collection):
    """Mask of the episodes eligible as planning targets: those in which the ball landed in the cup."""
    return collection.root['meta/episode_final_in_cup'][:]
