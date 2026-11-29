"""BeerPong environment specification for :mod:`physicalworld.env.registry`."""

from physicalworld.datasets.beerpong import (
    BeerPongDataset,
    BeerPongEpisodes,
    beerpong_normalization,
    beerpong_physics_labels,
    beerpong_planning_eligible,
    beerpong_target,
    read_beerpong_context,
)
from physicalworld.datasets.common import whole_episode_target_min_length
from physicalworld.env.registry import EnvSpec
from physicalworld.evaluation.tasks.beerpong import BeerPongNonplanningTask
from physicalworld.planning.tasks.beerpong import BeerPongPlanningTask

SPEC = EnvSpec(
    name="beerpong",
    episodes=BeerPongEpisodes,
    dataset=BeerPongDataset,
    normalization=beerpong_normalization,
    split=BeerPongEpisodes.split_episode_ids,
    physics_labels=beerpong_physics_labels,
    read_context=read_beerpong_context,
    target_record=beerpong_target,
    target_min_length=whole_episode_target_min_length,
    planning_eligible=beerpong_planning_eligible,
    nonplanning_task=BeerPongNonplanningTask,
    planning_task=BeerPongPlanningTask,
)
