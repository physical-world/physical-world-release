"""Physics conditions: labels attached to the observations and their training statistics."""
import torch
from torch.utils.data import Dataset

from physicalworld.env.registry import get_env


def frame_statistics(raw, lengths, training):
    """Mean and standard deviation of per-episode labels, weighting every episode by its frames."""
    values = torch.repeat_interleave(raw[training],torch.from_numpy(lengths[training]),dim=0)
    return values.mean(0),values.std(0).clamp_min(1e-6)


def physics_observation(observation,physics):
    """Append physical coordinates after base proprio, or use physics alone."""
    condition = physics.to(observation['visual']).expand(*observation['visual'].shape[:-3],-1)
    proprio = torch.cat((observation['proprio'],condition),dim=-1) if 'proprio' in observation else condition
    return {**observation,'proprio':proprio}


class PrivilegedPhysicsDataset(Dataset):
    """Reuse the existing windows and align one physical label with each episode.

    The window geometry (``locate``, ``episode_ids``, ``num_frames``,
    ``frameskip``, ``manifest``) is exposed so that a ``ContextDataset`` can
    wrap this dataset.
    """
    def __init__(self,windows,physics):
        self.windows = windows
        self.physics = physics
        self.locate = windows.locate
        self.episode_ids = windows.episode_ids
        self.num_frames = windows.num_frames
        self.frameskip = windows.frameskip
        self.manifest = windows.manifest

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,index):
        position,_ = self.windows.locate(index)
        observation,action,state = self.windows[index]
        return physics_observation(observation,self.physics[position]),action,state


def privileged_physics(collection,environment):
    """Return the Privileged Physics labels of every episode and their training statistics.

    Args:
        collection: Episode collection.
        environment: Environment name.

    Returns:
        The labels, ``{'physics_mean', 'physics_std'}`` and the name of each label.
    """
    values,mean,std,names = get_env(environment).physics_labels(collection)
    return values,{'physics_mean':mean,'physics_std':std},names
