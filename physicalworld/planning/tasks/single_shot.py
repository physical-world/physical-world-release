"""Single-shot planning: one proposal per target, executed as a whole episode."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from physicalworld.datasets.common import preprocess_rgb
from physicalworld.planning.task import Episode, PlanningTask

if TYPE_CHECKING:
    import numpy.typing as npt

    from physicalworld.planning.task import Observation


class SingleShotPlanningTask(PlanningTask):
    """Planning from recorded frames with one proposal that sets the whole episode.

    Start and goal are recorded frames of one episode, and the model receives
    the proposal as a constant action condition over the target's
    ``wm_horizon_tokens``. The simulator is built only to execute the final
    plan, so an episode is finished after its first round. Subclasses
    implement :meth:`to_execution`, :meth:`execute` and :meth:`outcome`;
    :meth:`execute` returns the simulator's trajectory fields as its info.
    """

    def start(self, target: Mapping[str, Any]) -> Episode:
        _, _, begin, _ = self.collection.episode_info(target['source_episode'])
        rows = np.array([target['current_row'], target['goal_row']]) + begin
        images = preprocess_rgb(self.collection.root['data/img'].oindex[rows], self.image_size)
        return Episode(target=target, env=None, initial={'visual': images[:1]}, goal={'visual': images[1:]},
                       rgb=None, state=None, goal_state=None)

    def observation(self, rgb: npt.NDArray[np.uint8], state: npt.NDArray[np.floating] | None) -> Observation:
        return {'visual': preprocess_rgb(rgb, self.image_size)}

    def finished(self, episode: Episode) -> bool:
        return bool(episode.rounds)

    def arrays(self, episode: Episode) -> dict[str, npt.NDArray]:
        played = episode.rounds[0]
        return dict(played.info, rgb=played.rgb)

    def reference_frames(self, episode: Episode) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        recorded = self.collection.read_episode(episode.target['source_episode'])['rgb']
        return recorded, recorded[episode.target['goal_row']]
