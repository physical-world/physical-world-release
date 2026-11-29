"""Closed-loop CEM planning shared by every environment.

One round plans every target with CEM, executes the selected actions in the
simulator and appends the observed frames to the model's history. Planning
once and executing the whole episode is the ``rounds=1`` case.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from physicalworld.datasets.physics import physics_observation
from physicalworld.planning.candidates import rollout_candidates
from physicalworld.planning.cem import cem_plan
from physicalworld.planning.task import Round

if TYPE_CHECKING:
    from physicalworld.planning.task import Episode, Observation, PlanningTask


def append_feedback(current: Observation, history_actions: torch.Tensor | None,
                    feedback: Observation, taken: torch.Tensor, num_hist: int,
                    ) -> tuple[Observation, torch.Tensor | None]:
    """Append observed frames to the model input and keep the actions that link them.

    Args:
        current: Batched model input ``(1, T, ...)``. Keys starting with
            ``ctx_`` are Context inputs and are kept unchanged.
        history_actions: Actions linking the frames of ``current``, or ``None``.
        feedback: Unbatched observations of the executed frames.
        taken: Executed model actions, ``(1, H, D)``.
        num_hist: Number of frames the model takes as history.

    Returns:
        The last ``num_hist`` frames and the ``num_hist - 1`` actions linking
        them, or ``None`` for the actions when one frame is kept.
    """
    device = current['visual'].device
    conditions = {key: value for key, value in current.items() if key.startswith('ctx_')}
    current = {key: torch.cat((current[key], value[None].to(device)), dim=1)[:, -num_hist:]
               for key, value in feedback.items()}
    current.update(conditions)
    complete = taken if history_actions is None else torch.cat((history_actions, taken), dim=1)
    needed = current['visual'].shape[1] - 1
    return current, complete[:, -needed:] if needed else None


@torch.inference_mode()
def plan(model: torch.nn.Module, task: PlanningTask, episodes: Sequence[Episode],
         generator: torch.Generator, *, rounds: int, horizon_tokens: int, action_dim: int,
         num_samples: int, topk: int, opt_steps: int, var_scale: float, alpha: float,
         chunk_size: int | None, check_before_first_round: bool, group_by: str | None,
         active: Sequence[bool]) -> None:
    """Plan and execute every episode, appending one ``Round`` per executed round.

    Random draws come from ``generator`` in a fixed order: round, then group in
    ascending key order, then CEM iteration, then target in the given order.
    Targets that are inactive still draw, so a target's noise does not depend on
    which other targets are active. A round in which no target is active draws
    nothing and ends the loop.

    Args:
        model: World model in eval mode.
        task: The environment's planning task.
        episodes: Episodes returned by ``task.start``, with ``goal`` on the
            model device. ``current`` and ``history_actions`` are set here.
        generator: CPU generator that supplies all CEM noise.
        rounds: Maximum number of planning rounds.
        horizon_tokens: CEM proposal length in world-model tokens.
        action_dim: CEM proposal width.
        num_samples: Candidates per CEM iteration.
        topk: Elites per CEM iteration.
        opt_steps: CEM iterations per round.
        var_scale: Initial proposal standard deviation.
        alpha: Weight of the proprioceptive term in the goal cost.
        chunk_size: Candidates scored per model call, or ``None`` for all at
            once. It changes floating-point results on the GPU.
        check_before_first_round: Whether a target that is already finished
            before the first round is left unplanned.
        group_by: Target field whose equal values are planned together, or
            ``None`` to plan all targets as one group.
        active: Initial activity of each episode; ``False`` skips the episode
            while keeping its random draws.
    """
    device = next(model.parameters()).device
    for episode in episodes:
        current = episode.initial
        if episode.physics is not None:
            current = physics_observation(current, episode.physics)
        if episode.context is not None:
            current = {**current, **episode.context}
        episode.current = {key: value[None].to(device) for key, value in current.items()}
    active = list(active)
    keys = [0 if group_by is None else episode.target[group_by] for episode in episodes]
    groups = [[i for i, key in enumerate(keys) if key == group] for group in sorted(set(keys))]

    def score(proposals: torch.Tensor, episode: Episode) -> torch.Tensor:
        execution = task.to_execution(proposals, episode)
        return torch.cat([rollout_candidates(model, episode.current, episode.goal, chunk, alpha,
                                             episode.history_actions)[1]['total']
                          for chunk in execution.split(chunk_size or len(execution))])

    for index in range(rounds):
        if index or check_before_first_round:
            for i, episode in enumerate(episodes):
                active[i] = active[i] and not task.finished(episode)
        if not any(active):
            break
        selected = {}
        for group in groups:
            means = cem_plan([lambda proposals, episode=episodes[i]: score(proposals, episode) for i in group],
                             horizon=horizon_tokens, action_dim=action_dim, num_samples=num_samples, topk=topk,
                             opt_steps=opt_steps, var_scale=var_scale, device=device, generator=generator,
                             active=[active[i] for i in group])
            selected.update({i: means[j:j + 1] for j, i in enumerate(group)})
        for i, episode in enumerate(episodes):
            if not active[i]:
                continue
            execution = task.to_execution(selected[i], episode)
            raw_actions, rgb, state, info = task.execute(episode, execution)
            episode.rounds.append(Round(index, episode.current, episode.history_actions, selected[i],
                                        execution, raw_actions, rgb, state, info))
            episode.rgb, episode.state = rgb[-1], state[-1]
            if index + 1 < rounds and not task.finished(episode):
                step = task.frameskip
                feedback = task.observation(rgb[step::step], state[step::step])
                if episode.physics is not None:
                    feedback = physics_observation(feedback, episode.physics)
                episode.current, episode.history_actions = append_feedback(
                    episode.current, episode.history_actions, feedback, execution, model.num_hist)
