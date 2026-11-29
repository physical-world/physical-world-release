"""PushT environment specification for :mod:`physicalworld.env.registry`."""

from physicalworld.datasets.pusht import (
    PushTDataset,
    PushTManifest,
    pusht_normalization,
    pusht_physics_labels,
    pusht_target,
    read_pusht_context,
)
from physicalworld.datasets.common import goal_target_min_length
from physicalworld.env.registry import EnvSpec
from physicalworld.evaluation.tasks.pusht import PushTNonplanningTask
from physicalworld.planning.tasks.pusht import PushTPlanningTask

SPEC = EnvSpec(
    name='pusht',
    episodes=PushTManifest,
    dataset=PushTDataset,
    normalization=pusht_normalization,
    split=PushTManifest.split_episode_ids,
    physics_labels=pusht_physics_labels,
    read_context=read_pusht_context,
    target_record=pusht_target,
    target_min_length=goal_target_min_length,
    planning_eligible=None,
    nonplanning_task=PushTNonplanningTask,
    planning_task=PushTPlanningTask,
)
