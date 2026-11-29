"""FetchSlide environment specification for :mod:`physicalworld.env.registry`."""

from physicalworld.datasets.fetch_slide import (
    FetchSlideDataset,
    FetchSlideEpisodes,
    fetch_episode_ids,
    fetch_normalization,
    fetch_planning_eligible,
    fetch_slide_physics_labels,
    fetch_target,
    read_fetch_context,
)
from physicalworld.datasets.common import whole_episode_target_min_length
from physicalworld.env.registry import EnvSpec
from physicalworld.evaluation.tasks.fetch_slide import FetchSlideNonplanningTask
from physicalworld.planning.tasks.fetch_slide import FetchSlidePlanningTask

SPEC = EnvSpec(
    name="fetch_slide",
    episodes=FetchSlideEpisodes,
    dataset=FetchSlideDataset,
    normalization=fetch_normalization,
    split=fetch_episode_ids,
    physics_labels=fetch_slide_physics_labels,
    read_context=read_fetch_context,
    target_record=fetch_target,
    target_min_length=whole_episode_target_min_length,
    planning_eligible=fetch_planning_eligible,
    nonplanning_task=FetchSlideNonplanningTask,
    planning_task=FetchSlidePlanningTask,
)
