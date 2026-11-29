"""Reacher environment specification for :mod:`physicalworld.env.registry`."""

from physicalworld.datasets.reacher import (
    ReacherDataset,
    ReacherEpisodes,
    reacher_normalization,
    reacher_physics_labels,
    reacher_target,
    read_reacher_context,
)
from physicalworld.datasets.common import goal_target_min_length
from physicalworld.env.registry import EnvSpec
from physicalworld.evaluation.tasks.reacher import ReacherNonplanningTask
from physicalworld.planning.tasks.reacher import ReacherPlanningTask

SPEC = EnvSpec(
    name='reacher',
    episodes=ReacherEpisodes,
    dataset=ReacherDataset,
    normalization=reacher_normalization,
    split=ReacherEpisodes.split_episode_ids,
    physics_labels=reacher_physics_labels,
    read_context=read_reacher_context,
    target_record=reacher_target,
    target_min_length=goal_target_min_length,
    planning_eligible=None,
    nonplanning_task=ReacherNonplanningTask,
    planning_task=ReacherPlanningTask,
)
