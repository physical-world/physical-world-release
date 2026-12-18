"""Planning evaluation export shared by every environment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from omegaconf import OmegaConf
import torch

from physicalworld.datasets.physics import physics_observation
from physicalworld.planning.planner import plan
from physicalworld.planning.video import planning_video

if TYPE_CHECKING:
    from physicalworld.planning.task import Episode, PlanningTask

ROOT = Path(__file__).resolve().parents[2]


def episode_record(task: PlanningTask, index: int, episode: Episode, rounds: int) -> dict[str, Any]:
    """Return the ``per_target`` record of one planned episode.

    ``outcomes[k]`` measures the episode within ``k + 1`` rounds. An episode
    stops early only when it is finished, so an episode that stopped before
    round ``k + 1`` keeps the outcome of its last round. ``success`` is the
    outcome of the first round.
    """
    outcomes = [task.outcome(episode, min(k, len(episode.rounds))) for k in range(1, rounds + 1)]
    return dict(target=index, source_episode=episode.target['source_episode'], success=outcomes[0]['success'],
                executed_controls=sum(len(row.rgb) - 1 for row in episode.rounds),
                controls=[row.raw_actions.tolist() for row in episode.rounds], outcomes=outcomes)


def summarize(records: Sequence[Mapping[str, Any]], rounds: int) -> dict[str, Any]:
    """Average the success and every metric of the records' outcomes.

    Returns:
        ``success_rate`` of the first round, ``success_rate_by_round`` and
        ``mean_by_round``, whose entry ``k`` averages the outcomes within
        ``k + 1`` rounds.
    """
    by_round = [[row['outcomes'][k] for row in records] for k in range(rounds)]
    means = [{key: float(np.mean([outcome[key] for outcome in outcomes]))
              for key in outcomes[0] if key != 'success'} for outcomes in by_round]
    rates = [float(np.mean([outcome['success'] for outcome in outcomes])) for outcomes in by_round]
    return dict(success_rate=rates[0], success_rate_by_round=rates, mean_by_round=means)


@torch.inference_mode()
def export_planning(model: torch.nn.Module, task: PlanningTask, targets: Mapping[str, Any],
                    output: Path, metadata: Mapping[str, Any], search: Mapping[str, Any], *,
                    seed: int, num_visualizations: int, shard: tuple[int, int] | None,
                    physics: Any, contexts: Mapping[int, Mapping[str, torch.Tensor]] | None,
                    inspection: bool) -> dict[str, Any]:
    """Plan every target and write the results into a new directory.

    Writes ``0_result_planning.json``, one ``target_<index>.npz`` per planned
    target with the task's arrays and the executed model actions
    (``execution``), and one ``target_<index>.mp4`` for each of the first
    ``num_visualizations`` targets that were planned. The result holds the run
    description, the search and task settings, the summary of :func:`summarize` and one
    record of :func:`episode_record` per planned target under ``per_target``.

    Args:
        model: World model in eval mode on its device.
        task: The environment's planning task.
        targets: Target manifest; ``targets['targets']`` lists the targets.
        output: Directory to create. It must not exist and must be below
            ``logs/``.
        metadata: Run description copied into the result.
        search: Keyword arguments of :func:`physicalworld.planning.planner.plan`
            other than ``active``: the composed ``planning.search`` section and
            the task's ``action_dim``.
        seed: Seed of the CEM noise generator.
        num_visualizations: Number of targets to render a video for.
        shard: ``(index, count)`` to plan only targets whose position modulo
            ``count`` equals ``index``, or ``None`` for all targets.
        physics: Physics condition indexed by episode, or ``None``.
        contexts: Context clip per episode, or ``None``.
        inspection: Whether this is a reduced run; recorded in the result.

    Returns:
        The content of ``0_result_planning.json``.
    """
    output = Path(output).resolve()
    output.relative_to((ROOT / 'logs').resolve())
    output.mkdir(parents=True, exist_ok=False)
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    episodes = []
    try:
        for target in targets['targets']:
            episode = task.start(target)
            source = target['source_episode']
            episode.physics = None if physics is None else physics[source]
            episode.context = None if contexts is None else contexts[source]
            goal = episode.goal if episode.physics is None else physics_observation(episode.goal, episode.physics)
            episode.goal = {key: value[None].to(device) for key, value in goal.items()}
            episodes.append(episode)
        active = [shard is None or index % shard[1] == shard[0] for index in range(len(episodes))]
        plan(model, task, episodes, generator, active=active, **search)
        records = []
        for index, episode in enumerate(episodes):
            if not active[index]:
                continue
            records.append(episode_record(task, index, episode, search['rounds']))
            arrays = task.arrays(episode)
            if episode.rounds:
                arrays['execution'] = torch.cat([row.execution for row in episode.rounds], 1)[0].cpu().numpy()
            np.savez(output / f'target_{index:03d}.npz', **arrays)
            if index < num_visualizations and episode.rounds:
                rgb, _, actions = task.trajectory(episode)
                recorded, goal_rgb = task.reference_frames(episode)
                planning_video(output / f'target_{index:03d}.mp4', model, episode.rounds[0].current,
                               actions, recorded, rgb, goal_rgb, frameskip=task.frameskip, fps=task.video_fps)
    finally:
        for episode in episodes:
            task.close(episode)
    summary = dict(metadata, seed=seed, search=dict(search), task=OmegaConf.to_container(task.config, resolve=True),
                   inspection=inspection,
                   shard=None if shard is None else dict(index=shard[0], count=shard[1]),
                   **summarize(records, search['rounds']), per_target=records)
    with (output / '0_result_planning.json').open('x') as stream:
        json.dump(summary, stream, indent=2)
    return summary
