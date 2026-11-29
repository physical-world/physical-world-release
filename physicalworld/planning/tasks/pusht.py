"""PushT planning: relative cursor proposals executed step by step."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from physicalworld.datasets.pusht import pusht_observation
from physicalworld.env.pusht import PushTEnv
from physicalworld.planning.actions import PushTActionConverter, pusht_proposal_statistics
from physicalworld.planning.task import Episode, PlanningTask

if TYPE_CHECKING:
    import numpy.typing as npt
    from omegaconf import DictConfig

    from physicalworld.datasets.pusht import PushTManifest
    from physicalworld.planning.task import Observation


class PushTPlanningTask(PlanningTask):
    """PushT side of planning.

    Proposals are increments of the cursor target relative to the agent's
    current position. The goal is the last frame of a simulator replay of the
    recorded controls from the target's current row to its goal row. An
    episode succeeds when the agent and block positions together are within
    ``success_position_threshold_px`` pixels of the goal state and the block
    angle is within ``success_angle_threshold_rad`` radians of it. A proposal
    token packs ``frameskip`` cursor increments.

    Config keys: ``action_scale_px`` (pixels per proposal unit),
    ``success_position_threshold_px``, ``success_angle_threshold_rad`` and
    ``video_fps``.
    """

    def __init__(self, collection: PushTManifest, normalization: Mapping[str, Any],
                 image_size: int, frameskip: int, config: DictConfig) -> None:
        super().__init__(collection, normalization, image_size, frameskip, config)
        relative_mean, relative_std = pusht_proposal_statistics(collection, config.action_scale_px)
        self.converter = PushTActionConverter(frameskip, config.action_scale_px, relative_mean, relative_std,
                                              normalization['action_mean'], normalization['action_std'])
        self.proposal_dim = frameskip * len(normalization['action_mean'])

    def start(self, target: Mapping[str, Any]) -> Episode:
        path, _, begin, _ = self.collection.episode_info(target['source_episode'])
        data = self.collection.group(path)['data']
        first, last = begin + target['current_row'], begin + target['goal_row']
        if int(data['cog_seed'][first]) != target['cog_seed']:
            raise ValueError('Target cog_seed disagrees with the recorded episode')
        physical = dict(cog_seed=target['cog_seed'], cog_local_normed=data['cog_local_normed'][first])
        # The recorded state has no agent velocity; the episode starts at rest.
        initial = np.concatenate((data['state'][first], np.zeros(2))).astype(np.float32)
        env = PushTEnv(render_size=self.image_size)
        replay_rgb, replay_state = env.rollout(initial, data['action'][first:last].astype(np.float32), **physical)
        rgb, state = env.reset(initial, **physical)
        return Episode(target=target, env=env, initial=self.observation(rgb[None], state[None]),
                       goal=self.observation(replay_rgb[-1:], replay_state[-1:]), rgb=rgb, state=state,
                       goal_state=replay_state[-1], info=dict(rows=(path, first, last), goal_rgb=replay_rgb[-1]))

    def observation(self, rgb: npt.NDArray[np.uint8], state: npt.NDArray[np.floating] | None) -> Observation:
        observation, _ = pusht_observation(rgb, torch.from_numpy(state[:, :5]), self.image_size, self.normalization)
        return observation

    def to_execution(self, proposals: torch.Tensor, episode: Episode) -> torch.Tensor:
        anchor = torch.as_tensor(episode.state[None, :2], device=proposals.device)
        return self.converter.proposal_to_execution(proposals, anchor)

    def execute(self, episode: Episode, execution: torch.Tensor):
        images, states = [episode.rgb], [episode.state]
        raw_actions = self.converter.execution_to_absolute(execution)[0].cpu().numpy()
        for action in raw_actions:
            rgb, state = episode.env.step(action)
            images.append(rgb)
            states.append(state)
        return raw_actions, np.stack(images), np.stack(states), {}

    def outcome(self, episode: Episode, rounds: int) -> dict[str, Any]:
        # Slices keep every error a float32 array, so each value equals the batched float32 computation.
        delta = episode.goal_state - self.state_after(episode, rounds)
        agent, block, joint = (np.linalg.norm(delta[part], axis=-1) for part in (slice(0, 2), slice(2, 4), slice(0, 4)))
        angle = np.abs((delta[4:5] + np.pi) % (2 * np.pi) - np.pi)[0]
        aligned = angle < self.config.success_angle_threshold_rad
        return dict(success=bool(joint < self.config.success_position_threshold_px and aligned),
                    block_success=bool(block < self.config.success_position_threshold_px and aligned),
                    agent_position_error=float(agent), block_position_error=float(block),
                    joint_position_error=float(joint), block_angle_error=float(angle))

    def arrays(self, episode: Episode) -> dict[str, npt.NDArray]:
        return dict(super().arrays(episode), goal_state=episode.goal_state)

    def reference_frames(self, episode: Episode) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        path, first, last = episode.info['rows']
        return self.collection.group(path)['data/img'][first:last + 1], episode.info['goal_rgb']
