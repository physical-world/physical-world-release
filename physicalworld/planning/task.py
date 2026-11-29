"""Interface between the shared planning loop and one environment.

The planning loop in :mod:`physicalworld.planning.planner` and the export in
:mod:`physicalworld.planning.export` are written once. Everything that differs
between environments is a method of :class:`PlanningTask`: how a target becomes
a simulator episode, how observations are built, how CEM proposals become model
actions and simulator controls, and how the result of an episode is measured.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    import numpy.typing as npt
    from omegaconf import DictConfig

    from physicalworld.datasets.common import ZarrEpisodes
    from physicalworld.datasets.pusht import PushTManifest

    Episodes = PushTManifest | ZarrEpisodes
    Observation = dict[str, torch.Tensor]


@dataclass
class Round:
    """What one planning round of one target planned and executed.

    Attributes:
        index: Round number, starting at 0.
        current: Model input the round planned from, batched ``(1, T, ...)``.
        history_actions: Normalized actions linking the frames of ``current``,
            ``(1, T - 1, D)``, or ``None`` when ``current`` has one frame.
        selected: Final CEM mean, ``(1, horizon, action_dim)``.
        execution: Normalized model actions that were executed, ``(1, H, D)``.
        raw_actions: Simulator controls that were executed.
        rgb: Rendered frames, starting with the frame before the first control.
        state: Simulator states aligned with ``rgb``.
        info: Simulator outcome of the round, as returned by the simulator.
    """

    index: int
    current: Observation
    history_actions: torch.Tensor | None
    selected: torch.Tensor
    execution: torch.Tensor
    raw_actions: npt.NDArray[np.floating]
    rgb: npt.NDArray[np.uint8]
    state: npt.NDArray[np.floating]
    info: dict[str, Any]


@dataclass
class Episode:
    """One planning target while it is being solved.

    Attributes:
        target: The target's row in the target manifest. Its
            ``source_episode`` is the episode index in the collection, by
            which privileged physics and Context clips are looked up.
        env: Simulator of a closed-loop task, or ``None`` when the task builds
            its simulator only to execute the final plan.
        initial: Model observation of the start condition, unbatched ``(1, ...)``
            on the CPU.
        goal: Goal observation. :meth:`PlanningTask.start` returns it unbatched
            on the CPU; the export adds the physics condition, batches it and
            moves it to the model device.
        rgb: Latest observed frame, or ``None`` before the first execution of
            a task that plans from recorded frames.
        state: Latest simulator state, or ``None`` like ``rgb``.
        goal_state: Goal simulator state, or ``None`` when success is not
            measured against a recorded state.
        info: Values the task keeps for its own later methods.
        physics: Physics condition of the episode, or ``None``.
        context: Context clip of the episode, or ``None``.
        current: Model input history on the model device, ``(1, T, ...)``. Set
            by the planning loop.
        history_actions: Normalized actions linking the frames of ``current``.
            Set by the planning loop.
        rounds: Completed rounds, in order.
    """

    target: Mapping[str, Any]
    env: Any
    initial: Observation
    goal: Observation
    rgb: npt.NDArray[np.uint8] | None
    state: npt.NDArray[np.floating] | None
    goal_state: npt.NDArray[np.floating] | None
    info: dict[str, Any] = field(default_factory=dict)
    physics: torch.Tensor | None = None
    context: Mapping[str, torch.Tensor] | None = None
    current: Observation | None = None
    history_actions: torch.Tensor | None = None
    rounds: list[Round] = field(default_factory=list)


class PlanningTask:
    """One environment's side of planning.

    Subclasses implement every method that raises ``NotImplementedError``.

    Args:
        collection: Episode collection the targets were sampled from.
        normalization: Training statistics of the evaluated model.
        image_size: Side length of the model's input images.
        frameskip: Simulator controls per world-model token.
        config: The composed ``planning.task`` section.

    Attributes:
        video_fps: Frame rate of the planning videos, from ``config``.
        proposal_dim: Width of one CEM proposal token, set by each subclass.
    """

    proposal_dim: int

    def __init__(self, collection: Episodes, normalization: Mapping[str, Any],
                 image_size: int, frameskip: int, config: DictConfig) -> None:
        self.collection = collection
        self.normalization = normalization
        self.image_size = image_size
        self.frameskip = frameskip
        self.config = config
        self.video_fps: int = config.video_fps

    def start(self, target: Mapping[str, Any]) -> Episode:
        """Turn one target into an episode at its start condition.

        Args:
            target: One row of the target manifest.

        Returns:
            The episode, with ``initial`` and ``goal`` unbatched on the CPU.
        """
        raise NotImplementedError

    def observation(self, rgb: npt.NDArray[np.uint8],
                    state: npt.NDArray[np.floating] | None) -> Observation:
        """Build model observations from frames and states.

        Args:
            rgb: Frames, ``(T, H, W, 3)``.
            state: Simulator states, ``(T, S)``, or ``None``.

        Returns:
            Unbatched observation tensors with leading dimension ``T``.
        """
        raise NotImplementedError

    def to_execution(self, proposals: torch.Tensor, episode: Episode) -> torch.Tensor:
        """Convert CEM proposals to normalized model actions.

        Args:
            proposals: ``(candidates, horizon, action_dim)`` in proposal
                coordinates.
            episode: The episode the proposals are for.

        Returns:
            Model actions ``(candidates, H, D)`` that respect the simulator's
            control limits.
        """
        raise NotImplementedError

    def execute(self, episode: Episode, execution: torch.Tensor,
                ) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.uint8],
                           npt.NDArray[np.floating], dict[str, Any]]:
        """Run model actions in the simulator.

        Args:
            episode: The episode to advance. A closed-loop task steps
                ``episode.env`` in place.
            execution: Normalized model actions, ``(1, H, D)``.

        Returns:
            The simulator controls, the rendered frames starting with the frame
            before the first control, the simulator states aligned with the
            frames, and the simulator's other outcome fields.
        """
        raise NotImplementedError

    def outcome(self, episode: Episode, rounds: int) -> dict[str, Any]:
        """Measure the episode after its first ``rounds`` rounds.

        Args:
            episode: A planned episode.
            rounds: Number of executed rounds to measure after, at most
                ``len(episode.rounds)``; 0 measures the start condition.

        Returns:
            ``success`` and the environment's error metrics, as JSON values.
        """
        raise NotImplementedError

    def finished(self, episode: Episode) -> bool:
        """Return whether the episode needs no further planning round."""
        return self.outcome(episode, len(episode.rounds))['success']

    def arrays(self, episode: Episode) -> dict[str, npt.NDArray]:
        """Return the arrays stored in the episode's ``.npz`` file."""
        rgb, state, _ = self.trajectory(episode)
        return dict(rgb=rgb, state=state)

    def reference_frames(self, episode: Episode) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """Return the recorded frames and the goal frame shown in the planning video."""
        raise NotImplementedError

    def close(self, episode: Episode) -> None:
        """Release the episode's simulator."""

    @staticmethod
    def trajectory(episode: Episode) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.floating], torch.Tensor | None]:
        """Concatenate the frames, states and executed model actions of all rounds.

        An episode without rounds yields its start frame and state and ``None``
        for the actions.
        """
        rounds = episode.rounds
        if not rounds:
            return episode.rgb[None], episode.state[None], None
        rgb = np.concatenate([rounds[0].rgb[:1], *[row.rgb[1:] for row in rounds]])
        state = np.concatenate([rounds[0].state[:1], *[row.state[1:] for row in rounds]])
        return rgb, state, torch.cat([row.execution for row in rounds], 1)

    @staticmethod
    def state_after(episode: Episode, rounds: int) -> npt.NDArray[np.floating]:
        """Return the simulator state after the first ``rounds`` rounds."""
        if rounds:
            return episode.rounds[rounds - 1].state[-1]
        return episode.rounds[0].state[0] if episode.rounds else episode.state
