"""FetchSlide planning: one hit position, executed as a whole episode."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from physicalworld.env.fetch_slide import FetchSlideEnv
from physicalworld.planning.tasks.single_shot import SingleShotPlanningTask

if TYPE_CHECKING:
    from physicalworld.planning.task import Episode


class FetchSlidePlanningTask(SingleShotPlanningTask):
    """FetchSlide side of planning.

    A proposal is one hit position, clipped to ``[hit_low, hit_high]``. The
    model's 8D action holds it in both the hit and the follow-through slots. An
    episode succeeds when the puck ends within ``success_threshold_m`` metres
    of the goal position.

    Config keys: ``hit_low``, ``hit_high``, ``success_threshold_m`` and
    ``video_fps``.
    """

    def __init__(self, collection, normalization, image_size, frameskip, config):
        super().__init__(collection, normalization, image_size, frameskip, config)
        self.proposal_dim = len(config.hit_low)

    def to_execution(self, proposals: torch.Tensor, episode: Episode) -> torch.Tensor:
        mean = self.normalization['action_mean'].to(proposals)
        std = self.normalization['action_std'].to(proposals)
        hit = proposals[..., 0, :] * std[:2] + mean[:2]
        hit = torch.maximum(torch.minimum(hit, hit.new_tensor(list(self.config.hit_high))),
                            hit.new_tensor(list(self.config.hit_low)))
        raw = proposals.new_zeros(*hit.shape[:-1], 8)
        raw[..., :2] = hit
        raw[..., 4:6] = hit
        condition = ((raw - mean) / std).unsqueeze(-2)
        return condition.expand(*condition.shape[:-2], episode.target['wm_horizon_tokens'], 8)

    def execute(self, episode: Episode, execution: torch.Tensor):
        mean, std = self.normalization['action_mean'][:2], self.normalization['action_std'][:2]
        raw_actions = (execution[0, 0, :2] * std.to(execution) + mean.to(execution)).cpu().numpy()
        env = FetchSlideEnv(self.collection.read_episode(episode.target['source_episode'])['physics'], render_size=self.image_size)
        try:
            trajectory = env.rollout(raw_actions)
            rgb = env.render_qposes(trajectory['qpos'])
        finally:
            env.close()
        return raw_actions, rgb, trajectory['state'], trajectory

    def outcome(self, episode: Episode, rounds: int) -> dict[str, Any]:
        final = episode.rounds[rounds - 1].info['final_state']
        goal = np.asarray([episode.target['goal_puck_x'], episode.target['goal_puck_y']])
        error = float(np.linalg.norm(np.asarray(final)[3:5] - goal))
        return dict(success=error <= self.config.success_threshold_m, endpoint_error_m=error)
