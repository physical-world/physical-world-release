"""Reacher planning: clipped joint torques executed step by step."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from physicalworld.datasets.reacher import reacher_observation
from physicalworld.env.reacher import ReacherEnv
from physicalworld.planning.task import Episode, PlanningTask

if TYPE_CHECKING:
    import numpy.typing as npt

    from physicalworld.planning.task import Observation


class ReacherPlanningTask(PlanningTask):
    """Reacher side of planning.

    Proposals are normalized torques, clipped to ``[control_low, control_high]``;
    a proposal token packs ``frameskip`` torques.
    Start and goal are recorded states of one episode. An episode succeeds when
    both joint angles, without wrapping, are within ``success_threshold_deg``
    degrees of the goal state.

    Config keys: ``control_low``, ``control_high``, ``success_threshold_deg``,
    ``start_velocity`` and ``video_fps``. ``start_velocity`` is ``'zero'`` to
    start from the recorded joint angles at rest, or ``'recorded'`` to keep the
    recorded joint velocities.
    """

    def __init__(self, collection, normalization, image_size, frameskip, config):
        super().__init__(collection, normalization, image_size, frameskip, config)
        if config.start_velocity not in ('zero', 'recorded'):
            raise ValueError(f'start_velocity must be zero or recorded, not {config.start_velocity!r}')
        self.proposal_dim = frameskip * len(normalization['action_mean'])

    def raw_actions(self, execution: torch.Tensor) -> torch.Tensor:
        """Return the clipped torques ``(..., controls, 2)`` of model actions."""
        mean = self.normalization['action_mean'].to(execution)
        std = self.normalization['action_std'].to(execution)
        raw = execution.reshape(*execution.shape[:-2], -1, 2) * std + mean
        return raw.clamp(self.config.control_low, self.config.control_high)

    def start(self, target: Mapping[str, Any]) -> Episode:
        episode = self.collection.read_episode(target['source_episode'])
        goal_state = episode['state'][target['goal_row']]
        goal = self.observation(episode['rgb'][target['goal_row']:target['goal_row'] + 1], goal_state[None])
        env = ReacherEnv(episode['physics'], render_size=self.image_size)
        start = np.array(episode['state'][target['current_row']], copy=True)
        if self.config.start_velocity == 'zero':
            start[2:] = 0
        rgb, state = env.reset(start)
        return Episode(target=target, env=env, initial=self.observation(rgb[None], state[None]), goal=goal,
                       rgb=rgb, state=state, goal_state=goal_state)

    def observation(self, rgb: npt.NDArray[np.uint8], state: npt.NDArray[np.floating] | None) -> Observation:
        observation, _ = reacher_observation(rgb, torch.from_numpy(state), self.image_size, self.normalization)
        return observation

    def to_execution(self, proposals: torch.Tensor, episode: Episode) -> torch.Tensor:
        raw = self.raw_actions(proposals)
        mean = self.normalization['action_mean'].to(raw)
        std = self.normalization['action_std'].to(raw)
        return ((raw - mean) / std).reshape_as(proposals)

    def execute(self, episode: Episode, execution: torch.Tensor):
        images, states = [episode.rgb], [episode.state]
        raw_actions = self.raw_actions(execution)[0].cpu().numpy()
        for action in raw_actions:
            rgb, state = episode.env.step(action)
            images.append(rgb)
            states.append(state)
        return raw_actions, np.stack(images), np.stack(states), {}

    def outcome(self, episode: Episode, rounds: int) -> dict[str, Any]:
        delta = np.asarray(self.state_after(episode, rounds), dtype=float) - np.asarray(episode.goal_state, dtype=float)
        errors = np.abs(delta[:2])
        wrapped = np.abs(np.arctan2(np.sin(delta[:2]), np.cos(delta[:2])))
        threshold = np.deg2rad(self.config.success_threshold_deg)
        return dict(success=bool(np.all(errors < threshold)), wrapped_success=bool(np.all(wrapped < threshold)),
                    max_joint_error=float(errors.max()), joint1_error=float(errors[0]), joint2_error=float(errors[1]),
                    qpos_l2=float(np.linalg.norm(delta[:2])), qvel_l2=float(np.linalg.norm(delta[2:])))

    def reference_frames(self, episode: Episode) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        recorded = self.collection.read_episode(episode.target['source_episode'])['rgb']
        return recorded[episode.target['current_row']:], recorded[episode.target['goal_row']]

    def close(self, episode: Episode) -> None:
        episode.env.physics.free()
