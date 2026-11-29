"""Next-frame and rollout evaluation shared by every environment."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any

import torch

from physicalworld.datasets.physics import physics_observation
from physicalworld.evaluation.evaluation_viz import save_sample_grid
from physicalworld.evaluation.image_metrics import image_metrics
from physicalworld.evaluation.segmentation import iou_counts, iou_from_counts, segment_images
from physicalworld.evaluation.task import PROTOCOLS
from physicalworld.runtime.checkpoints import ROOT

if TYPE_CHECKING:
    from physicalworld.evaluation.task import NonplanningTask

RESULT_NAMES = {"teacher_forced": "0_result", "fixed_horizon": "0_result_fixed_horizon_rollout",
                "open_loop": "0_result_rollout"}
# Record keys that describe a window rather than score it.
WINDOW_KEYS = {"source_episode", "windows", "variable_prefix", "start", "horizon", "sampled_rows"}


@torch.no_grad()
def predict_batch(model: torch.nn.Module, data: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Run the model on one batch of windows of the same protocol.

    Teacher forcing predicts every target frame from the recorded frames
    before it. Rollouts encode the initial frames, roll the model out over the
    recorded actions and decode the predicted latents eight steps at a time.

    Returns:
        The batched observation, the target and predicted images, the
        teacher-forcing reconstructions and losses, and the rollout latents of
        the prediction and of the recorded frames.
    """
    device = next(model.parameters()).device
    observation = {key: torch.stack([row["observation"][key] for row in data]).to(device)
                   for key in data[0]["observation"]}
    actions = torch.stack([row["action"] for row in data]).to(device)
    first = data[0]
    indices = first["target_indices"]
    target = torch.stack([observation["visual"][i, row["target_indices"]] for i, row in enumerate(data)])
    latent = target_latent = reconstructed = losses = None
    if first["protocol"] == "teacher_forced":
        _, predicted, reconstructed, _, losses = model(observation, actions, decode_images=True)
        predicted = torch.stack([predicted[i, row["target_indices"] - 1] for i, row in enumerate(data)])
    else:
        initial = len(first["initial_indices"])
        latent, _ = model.rollout({key: value if key.startswith("ctx_") else value[:, :initial]
                                   for key, value in observation.items()}, actions)
        chunks = [model.encode_obs({key: value[:, start:start + 8] for key, value in observation.items()})
                  for start in range(0, observation["visual"].shape[1], 8)]
        target_latent = {key: torch.cat([chunk[key] for chunk in chunks], 1)[:, indices] for key in latent}
        latent = {key: value[:, indices] for key, value in latent.items()}
        predicted = torch.cat([model.decode_obs({key: value[:, start:start + 8]
                                                 for key, value in latent.items()})[0]["visual"]
                               for start in range(0, len(indices), 8)], 1)
    return dict(observation=observation, target=target, predicted=predicted, reconstructed=reconstructed,
                losses=losses, latent=latent, target_latent=target_latent)


def iou_values(counts: Mapping[str, Mapping[str, int]], classes: Mapping[str, int]) -> dict[str, float]:
    """IoU of every class and of the foreground (``overall``), and the class mean ``segm_miou``."""
    scores = iou_from_counts(counts)
    return {**{f"segm_iou_{name}": value for name, value in scores.items()},
            "segm_miou": sum(scores[name] for name in classes) / len(classes)}


@torch.no_grad()
def score_batch(model: torch.nn.Module, task: NonplanningTask, data: Sequence[Mapping[str, Any]],
                lpips: torch.nn.Module, segmentation: torch.nn.Module,
                ) -> tuple[dict[str, float] | list[dict[str, float]], Any, dict[str, torch.Tensor]]:
    """Score one batch of windows.

    Args:
        model: World model in eval mode.
        task: The environment's evaluation task.
        data: Windows read by ``task.read``, all of one protocol.
        lpips: LPIPS network in eval mode.
        segmentation: Segmentation network in eval mode.

    Returns:
        The metric values (one row per step for fixed-horizon windows), the
        segmentation pixel counts in the same layout, and the images for the
        sample grid.
    """
    prediction = predict_batch(model, data)
    predicted, target = prediction["predicted"], prediction["target"]
    masks = torch.stack([row["masks"] for row in data]).to(predicted.device)
    predicted_masks = torch.cat([segment_images(segmentation, predicted[:, start:start + 8])
                                 for start in range(0, predicted.shape[1], 8)], 1)
    classes = tuple((label, name) for name, label in task.classes.items())
    protocol = data[0]["protocol"]
    if protocol == "teacher_forced":
        values = {key: float(value) for key, value in prediction["losses"].items()}
        for name, images, truth in (("pred", predicted, target),
                                    ("reconstructed", prediction["reconstructed"], prediction["observation"]["visual"])):
            values.update({f"img_{key}_{name}": value for key, value in image_metrics(images, truth, lpips).items()})
        counts = iou_counts(predicted_masks, masks, classes)
        values.update(iou_values(counts, task.classes))
    elif protocol == "fixed_horizon":
        latent, truth = prediction["latent"], prediction["target_latent"]
        values, counts = [], []
        for step in range(predicted.shape[1]):
            row = {f"z_{key}_err": float((latent[key][:, step] - truth[key][:, step]).square().mean()) for key in latent}
            row.update({f"img_{key}": value
                        for key, value in image_metrics(predicted[:, step], target[:, step], lpips).items()})
            counts.append(iou_counts(predicted_masks[:, step], masks[:, step], classes))
            row.update(iou_values(counts[-1], task.classes))
            values.append(row)
    else:
        latent, truth = prediction["latent"], prediction["target_latent"]
        if task.pooled:
            values = {f"img_{key}_pred": value for key, value in image_metrics(predicted, target, lpips).items()}
        else:
            steps = [image_metrics(predicted[:, step], target[:, step], lpips) for step in range(predicted.shape[1])]
            values = {f"img_{key}_pred": mean(row[key] for row in steps) for key in steps[0]}
        for key in latent:
            error = (latent[key] - truth[key]).square()
            values[f"z_{key}_err_pred"] = float(error.mean())
            values[f"z_{key}_err_last"] = float(error[:, -1].mean())
        counts = iou_counts(predicted_masks, masks, classes)
        values.update({f"{key}_pred": value for key, value in iou_values(counts, task.classes).items()})
    recorded = prediction["observation"]["visual"]
    if protocol == "teacher_forced":
        initial = torch.stack([recorded[i, row["target_indices"][:1] - 1] for i, row in enumerate(data)])
    else:
        initial = recorded[:, :len(data[0]["initial_indices"])]
    images = dict(predicted=predicted.cpu(), target=target.cpu(), initial=initial.cpu(), masks=masks.cpu())
    return values, counts, images


def pool_counts(counts: Sequence[Mapping[str, Mapping[str, int]]]) -> dict[str, dict[str, int]]:
    """Sum segmentation pixel counts over batches."""
    return {label: {key: sum(row[label][key] for row in counts) for key in counts[0][label]} for label in counts[0]}


def reduce(task: NonplanningTask, rows: Sequence[Mapping[str, Any]], counts: Sequence[Any],
           weights: Sequence[int] | None = None, suffix: str = "") -> dict[str, float]:
    """Reduce per-batch metric rows to one value per metric.

    A pooled task weights every row by ``weights`` (equally when ``None``) and
    computes IoU from the summed pixel counts, naming the IoU keys with
    ``suffix``. Otherwise every metric, IoU included, is the equal-weight mean
    of the rows.
    """
    keys = [key for key in rows[0] if key not in WINDOW_KEYS]
    if not task.pooled:
        return {key: mean(row[key] for row in rows) for key in keys}
    plain = [key for key in keys if not key.startswith("segm_")]
    if weights is None:
        result = {key: mean(row[key] for row in rows) for key in plain}
    else:
        result = {key: sum(row[key] * weight for row, weight in zip(rows, weights)) / sum(weights) for key in plain}
    result.update({f"{key}{suffix}": value for key, value in iou_values(pool_counts(counts), task.classes).items()})
    return result


def summarize(task: NonplanningTask, protocol: str, records: Sequence[Mapping[str, Any]],
              counts: Sequence[Any], provenance: Mapping[str, Any], num_hist: int) -> dict[str, Any]:
    """Reduce the records of one protocol to its result.

    Args:
        task: The environment's evaluation task.
        protocol: One of :data:`physicalworld.evaluation.task.PROTOCOLS`.
        records: One record per batch, as built by :func:`export_nonplanning`.
        counts: Segmentation pixel counts of each record.
        provenance: Run description copied into the result.
        num_hist: History length of the model.

    Returns:
        ``provenance``, the protocol's layout, the reduced metrics and the
        records.
    """
    summary = dict(provenance)
    if protocol == "teacher_forced":
        summary.update(n_batches=len(records), n_windows=sum(row["windows"] for row in records),
                       n_episodes=len({row["source_episode"] for row in records}),
                       n_variable_prefix_windows=sum(row["windows"] for row in records if row["variable_prefix"]))
        summary.update(reduce(task, records, counts, [row["windows"] for row in records]))
        summary["per_batch"] = list(records)
    elif protocol == "fixed_horizon":
        horizon, windows = len(records[0]["per_step"]), task.config.windows_per_episode
        summary.update(horizon_wm_tokens=horizon, raw_action_horizon=horizon * records[0]["stride"],
                       initial_observation_frames=records[0]["initial_frames"], windows_per_episode=windows or 1,
                       window_sampling_seed=provenance["seed"] if windows else None, n_windows=len(records))
        steps = [reduce(task, [row["per_step"][step] for row in records], [row[step] for row in counts])
                 for step in range(horizon)]
        for key in steps[0]:
            values = [row[key] for row in steps]
            prefix = f"fixed_h{horizon}_{key}"
            summary.update({f"{prefix}_step{step}": value for step, value in enumerate(values, 1)})
            summary.update({f"{prefix}_mean": mean(values), f"{prefix}_terminal": values[-1]})
        summary["per_window"] = [{key: value for key, value in row.items() if key not in ("stride", "initial_frames")}
                                 for row in records]
    else:
        context = task.config.rollout_initial_frames.open_loop
        summary.update(rollout_init_ctx=context, training_num_hist=num_hist, n_episodes=len(records))
        summary.update({f"rollout_ic{context}_{key}": value for key, value in reduce(task, records, counts, suffix="_pred").items()})
        summary["per_episode"] = list(records)
    return summary


def write_results(output: Path, protocol: str, summary: Mapping[str, Any]) -> None:
    """Write one protocol's result as JSON and its scalar fields as CSV; never overwrite."""
    stem = Path(output) / RESULT_NAMES[protocol]
    with stem.with_suffix(".json").open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    with stem.with_suffix(".csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["field", "value"])
        writer.writerows((key, value) for key, value in summary.items() if isinstance(value, (int, float)))


@torch.no_grad()
def export_nonplanning(model: torch.nn.Module, task: NonplanningTask, targets: Mapping[str, Any],
                       output: Path, metadata: Mapping[str, Any],
                       lpips: torch.nn.Module, segmentation: torch.nn.Module, *,
                       batch_size: int, max_batches: int | None, num_visualizations: Mapping[str, int],
                       window_frames: int | None, seed: int,
                       physics: Mapping[str, Mapping[int, torch.Tensor]] | None,
                       contexts: Mapping[str, Mapping[int, Mapping[str, torch.Tensor]]] | None,
                       ) -> dict[str, dict[str, Any]]:
    """Evaluate the three protocols and write the results into a new directory.

    For each protocol in :data:`physicalworld.evaluation.task.PROTOCOLS` this
    writes the result JSON and CSV, ``<protocol>_reductions.json`` with the
    records and segmentation counts, and the first ``num_visualizations``
    sample grids. Teacher forcing batches up to ``batch_size`` windows of one
    episode; rollouts are scored one window at a time.

    Args:
        model: World model in eval mode on its device.
        task: The environment's evaluation task.
        targets: Target manifest.
        output: Directory to create. It must not exist and must be below
            ``logs/``.
        metadata: Run description copied into each result.
        lpips: LPIPS network in eval mode.
        segmentation: Segmentation network in eval mode.
        batch_size: Teacher-forcing windows per batch.
        max_batches: Batches per protocol in a reduced run, or ``None``.
        num_visualizations: Sample grids saved per protocol.
        window_frames: Frames of the windows whose histories a Long History
            model extends, or ``None`` for other models.
        seed: Seed of the random fixed-horizon windows.
        physics: Physics condition per protocol and episode, or ``None``.
        contexts: Context clip per protocol and episode, or ``None``.

    Returns:
        The result of each protocol.
    """
    output = Path(output).resolve()
    output.relative_to((ROOT / "logs").resolve())
    output.mkdir(parents=True, exist_ok=False)
    provenance = dict(metadata, inspection=metadata.get("inspection", False) or max_batches is not None,
                      max_batches=max_batches, batch_size=batch_size, seed=seed)
    summaries = {}
    for protocol in PROTOCOLS:
        records, counts = [], []
        samples = iter(task.samples(targets, protocol, model.num_hist, window_frames, seed))
        pending = next(samples, None)
        while pending is not None and (max_batches is None or len(records) < max_batches):
            batch = [pending]
            pending = next(samples, None)
            if protocol == "teacher_forced":
                while pending is not None and pending["episode_id"] == batch[0]["episode_id"] and len(batch) < batch_size:
                    batch.append(pending)
                    pending = next(samples, None)
            data = [task.read(sample) for sample in batch]
            if physics is not None:
                data = [{**row, "observation": physics_observation(row["observation"], physics[protocol][row["episode_id"]])}
                        for row in data]
            if contexts is not None:
                data = [{**row, "observation": {**row["observation"], **contexts[protocol][row["episode_id"]]}}
                        for row in data]
            values, count, images = score_batch(model, task, data, lpips, segmentation)
            first = batch[0]
            frames = first["observation_frames"]
            if protocol == "teacher_forced":
                record = dict(source_episode=first["episode_id"], windows=len(batch),
                              variable_prefix=first["variable_prefix"], **values)
            elif protocol == "fixed_horizon":
                record = dict(source_episode=first["episode_id"], start=int(frames[0]), per_step=values,
                              stride=int(frames[1] - frames[0]), initial_frames=len(first["initial_indices"]))
            else:
                record = dict(source_episode=first["episode_id"], horizon=len(frames) - 1,
                              sampled_rows=frames.tolist(), **values)
            records.append(record)
            counts.append(count)
            if len(records) <= num_visualizations[protocol]:
                save_sample_grid(output / f"{protocol}_{len(records) - 1}.png", **images)
        summary = summarize(task, protocol, records, counts, provenance, model.num_hist)
        write_results(output, protocol, summary)
        with (output / f"{protocol}_reductions.json").open("x") as stream:
            json.dump(dict(records=records, counts=counts), stream, indent=2)
        summaries[protocol] = summary
    return summaries
