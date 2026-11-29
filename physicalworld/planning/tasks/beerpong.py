"""BeerPong planning: one throw, executed as a whole episode."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from physicalworld.env.beerpong import BeerPongEnv, render_qpos
from physicalworld.planning.tasks.single_shot import SingleShotPlanningTask

if TYPE_CHECKING:
    from physicalworld.planning.task import Episode


class BeerPongPlanningTask(SingleShotPlanningTask):
    """BeerPong side of planning.

    A proposal is one throw, clipped to ``[throw_low, throw_high]``. An episode
    succeeds when the ball is in the cup at the end of the episode.

    Config keys: ``throw_low``, ``throw_high`` and ``video_fps``.
    """

    def __init__(self, collection, normalization, image_size, frameskip, config):
        super().__init__(collection, normalization, image_size, frameskip, config)
        self.proposal_dim = len(config.throw_low)

    def to_execution(self, proposals: torch.Tensor, episode: Episode) -> torch.Tensor:
        mean = self.normalization['action_mean'].to(proposals)
        std = self.normalization['action_std'].to(proposals)
        raw = proposals[..., 0, :] * std + mean
        raw = torch.maximum(torch.minimum(raw, raw.new_tensor(list(self.config.throw_high))),
                            raw.new_tensor(list(self.config.throw_low)))
        condition = ((raw - mean) / std).unsqueeze(-2)
        return condition.expand(*condition.shape[:-2], episode.target['wm_horizon_tokens'], 2)

    def execute(self, episode: Episode, execution: torch.Tensor):
        mean, std = self.normalization['action_mean'], self.normalization['action_std']
        raw_actions = (execution[0, 0] * std.to(execution) + mean.to(execution)).cpu().numpy()
        env = BeerPongEnv(self.collection.read_episode(episode.target['source_episode'])['physics'], render_size=self.image_size)
        try:
            trajectory = env.rollout(raw_actions)
            rgb = env.render_qposes(render_qpos(trajectory['qpos']))
        finally:
            env.close()
        return raw_actions, rgb, trajectory['qpos'], trajectory

    def outcome(self, episode: Episode, rounds: int) -> dict[str, Any]:
        played, target = episode.rounds[rounds - 1], episode.target
        final = played.info['qpos'][-1, 7:10]
        return dict(success=bool(played.info['final_in_cup']), ever_in_cup=bool(played.info['ever_in_cup']),
                    off_table=bool(played.info['off_table']),
                    goal_endpoint_error_m=float(np.linalg.norm(final - np.asarray(target['goal_ball_xyz']))),
                    throw_error=float(np.linalg.norm(played.raw_actions - np.asarray(target['gt_action']))))
