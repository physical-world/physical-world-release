"""Train a segmentation UNet for next-frame and rollout scoring.

Reacher, with the released recipe (2 epochs, OneCycle max_lr 1e-4, batch size 32, weight decay 1e-4,
checkpoint selection on meta/split == 1)::

    pixi run python -m tools.train_segmentation --env reacher \\
        --image-zarr data/reacher/reacher_d_random_3k_v4.zarr \\
        --mask-zarr data/reacher/reacher_d_random_3k_v4_mask.zarr \\
        --output-dir logs/segmentation/reacher

``--env beerpong`` and ``--env fetch_slide`` take the collected RGB Zarr and its ``_mask.zarr`` sidecar the same
way. Evaluate with the result by passing ``nonplanning.segmentation_checkpoint=<output>/checkpoints/model_best.pth``.

The trained network is the :class:`physicalworld.evaluation.segmentation.UNet`
that :func:`physicalworld.evaluation.segmentation.load_segmentation_model`
loads (``strict=True``), and its input is built by the exact operations of the
evaluation path: :func:`physicalworld.datasets.common.preprocess_rgb` (uint8 to
``[0, 1]``, then mean/std 0.5) followed by
:func:`physicalworld.evaluation.segmentation.segmentation_input` (back to
``[0, 1]``, then ImageNet mean/std), so a frame is normalized bit for bit as it
is when a prediction is scored.

Each environment pairs an RGB Zarr (``data/img``, ``meta/episode_ends``,
``meta/split``) with the mask sidecar its collector writes next to it
(``data/img_mask``), whose attributes name its ``format_version`` and
``labels`` (plus optional ``complete`` flags on either group, checked when
present).

Episode splits:

* ``val_holdout_episodes == 0`` (default): train on ``meta/split == 0``
  episodes and select checkpoints on ``meta/split == 1``, the protocol of the
  released segmentation checkpoints.
* ``val_holdout_episodes > 0``: ``meta/split == 1`` episodes are never read
  for training or checkpoint selection. ``val_holdout_episodes`` of the
  ``meta/split == 0`` episodes, drawn deterministically from ``split_seed``,
  become ``dev_val`` and the rest ``train``; ``model_best.pth`` is selected on
  ``dev_val``. The optional audit (``audit_test_split``) scores
  ``model_best.pth`` and ``model_last.pth`` on the ``meta/split == 1``
  episodes after training, as logged diagnostics only.

Command line: ``python -m tools.train_segmentation --help``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import zarr
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from physicalworld.evaluation.segmentation import UNet, iou_counts, iou_from_counts, segmentation_input  # noqa: E402

RESULT_NAME = "0_result_segmentation.json"
RESULT_FORMAT = "physicalworld.segmentation_training.v1"
PREPROCESSING = "uint8_to_unit_then_imagenet_normalize"
DICE_EPS = 1.0


@dataclass(frozen=True)
class EnvSpec:
    """What differs between environments.

    Attributes:
        labels: Class name of each mask label, as the sidecar's ``labels`` attribute spells them.
        metric_names: IoU name of each mask label.
        mask_formats: Accepted ``format_version`` values of the mask sidecar.
        selection_metric: IoU (or ``miou``) that selects ``model_best.pth``.
        miou_names: IoUs averaged into ``miou``.
    """

    labels: tuple[str, ...]
    metric_names: tuple[str, ...]
    mask_formats: tuple[str, ...]
    selection_metric: str
    miou_names: tuple[str, ...]

    @property
    def classes(self) -> list[tuple[int, str]]:
        return list(enumerate(self.metric_names))


# mask_formats are the format_version values that tools/collect/<env>.py writes on the mask sidecar.
ENVS: dict[str, EnvSpec] = {
    "beerpong": EnvSpec(
        labels=("background", "ball"), metric_names=("background", "ball"),
        mask_formats=("beerpong_wthe.segmentation.v2",),
        selection_metric="ball", miou_names=("background", "ball"),
    ),
    "fetch_slide": EnvSpec(
        labels=("background", "puck"), metric_names=("background", "puck"),
        mask_formats=("fetch_slide_wthe.segmentation_friction_density_mass_xy.v2",),
        selection_metric="puck", miou_names=("background", "puck"),
    ),
    "reacher": EnvSpec(
        labels=("background", "root+arm", "hand+finger"), metric_names=("background", "link1", "link2"),
        mask_formats=("reacher_wthe.segmentation.v1",), selection_metric="miou",
        miou_names=("background", "link1", "link2"),
    ),
}


def best_score_key(selection_metric: str) -> str:
    return "best_val_miou" if selection_metric == "miou" else f"best_val_{selection_metric}_iou"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- input


def unet_input(rgb_u8: torch.Tensor) -> torch.Tensor:
    """UNet input of uint8 RGB ``(B, 3, H, W)``: the evaluation path's operations, in its order."""
    visual = rgb_u8.float() / 255.0
    visual = TF.normalize(visual, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    return segmentation_input(visual)


# ----------------------------------------------------------------------------- data


def _episode_split(root) -> np.ndarray:
    meta = root["meta"]
    key = "split" if "split" in meta else "split_id"
    return np.asarray(meta[key][:])


def _image_identity(image_path: Path, root) -> str | None:
    identity = root.attrs.get("episode_identity_sha256")
    manifest = image_path.with_suffix(".manifest.json")
    if identity is None and manifest.is_file():
        identity = json.loads(manifest.read_text()).get("episode_identity_sha256")
    return identity


def validate_pair(spec: EnvSpec, image_path, mask_path) -> tuple[Any, Any]:
    """Open an RGB Zarr and its mask sidecar and check that they describe the same frames.

    Only metadata is read; no frame is loaded.

    Raises:
        ValueError: The sidecar's format or labels are wrong, either group's
            ``complete`` attribute (when present) is not ``True``, or the two
            disagree on frames, episode boundaries, splits or episode identity.
    """
    images = zarr.open_group(str(image_path), mode="r")
    masks = zarr.open_group(str(mask_path), mode="r")
    attrs = dict(masks.attrs)
    if attrs.get("format_version") not in spec.mask_formats:
        raise ValueError(f"{mask_path}: format_version {attrs.get('format_version')!r} is not one of {spec.mask_formats}")
    expected = {str(label): name for label, name in enumerate(spec.labels)}
    if attrs.get("labels") != expected:
        raise ValueError(f"{mask_path}: labels {attrs.get('labels')!r} != {expected!r}")
    if "complete" in images.attrs and images.attrs["complete"] is not True:
        raise ValueError(f"{image_path}: RGB Zarr is not complete")
    if "complete" in attrs and attrs["complete"] is not True:
        raise ValueError(f"{mask_path}: mask sidecar is not complete")
    rgb, label = images["data/img"], masks["data/img_mask"]
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or tuple(rgb.shape[:3]) != tuple(label.shape):
        raise ValueError(f"RGB {rgb.shape} and mask {label.shape} frames do not align")
    if not np.array_equal(images["meta/episode_ends"][:], masks["meta/episode_ends"][:]):
        raise ValueError("RGB and mask meta/episode_ends differ")
    if "meta/split" in masks and not np.array_equal(_episode_split(images), masks["meta/split"][:]):
        raise ValueError("RGB and mask meta/split differ")
    image_identity = _image_identity(Path(image_path), images)
    mask_identity = attrs.get("episode_identity_sha256")
    if image_identity is not None and mask_identity is not None and image_identity != mask_identity:
        raise ValueError(f"episode_identity_sha256 differs: RGB {image_identity} != mask {mask_identity}")
    return images, masks


def holdout_split(episode_split: np.ndarray, holdout: int, seed: int) -> dict[str, np.ndarray]:
    """Partition episodes into ``train``, ``dev_val`` and ``test`` (``meta/split == 1``).

    ``holdout == 0``: ``train`` is ``meta/split == 0`` and ``dev_val`` is
    ``meta/split == 1``, so ``test`` is ``dev_val``. ``holdout > 0``:
    ``holdout`` of the ``meta/split == 0`` episodes become ``dev_val``, drawn
    from a generator seeded with ``seed``, and ``test`` is never trained on or
    used for selection.
    """
    episode_split = np.asarray(episode_split)
    train = np.flatnonzero(episode_split == 0)
    test = np.flatnonzero(episode_split == 1)
    if holdout < 0:
        raise ValueError("val_holdout_episodes must be >= 0")
    if holdout == 0:
        if not len(train) or not len(test):
            raise ValueError("meta/split needs train (0) and validation (1) episodes")
        return {"train": train, "dev_val": test, "test": test}
    if holdout >= len(train):
        raise ValueError(f"val_holdout_episodes {holdout} leaves no training episode of {len(train)}")
    dev = np.sort(np.random.default_rng(seed).permutation(train)[:holdout].astype(np.int64))
    return {"train": np.setdiff1d(train, dev), "dev_val": dev, "test": test}


class SegmentationFrames(Dataset):
    """Every frame of the chosen episodes: ``(uint8 RGB (3, H, W), int64 mask (H, W), episode)``.

    Args:
        images, masks: Opened RGB and mask Zarr groups.
        episodes: Episode indices to read.
        num_classes: Number of mask labels; a frame with any other label is an error.
        in_memory: Read the episodes once, contiguously, into memory (only for
            datasets that fit in RAM); otherwise frames are read from the Zarr on access.
    """

    def __init__(self, images, masks, episodes: Sequence[int], num_classes: int, in_memory: bool = False):
        ends = np.asarray(images["meta/episode_ends"][:], dtype=np.int64)
        starts = np.r_[0, ends[:-1]]
        episodes = np.asarray(episodes, dtype=np.int64)
        if not len(episodes):
            raise ValueError("no episodes to read")
        self.num_classes = num_classes
        self.frames = np.concatenate([np.arange(starts[e], ends[e]) for e in episodes])
        self.episodes = np.concatenate([np.full(ends[e] - starts[e], e) for e in episodes])
        self.rgb, self.mask = images["data/img"], masks["data/img_mask"]
        self.in_memory = in_memory
        if in_memory:
            self.rgb = np.concatenate([self.rgb[starts[e]:ends[e]] for e in episodes])
            self.mask = np.concatenate([self.mask[starts[e]:ends[e]] for e in episodes])

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        row = index if self.in_memory else int(self.frames[index])
        rgb = torch.from_numpy(np.ascontiguousarray(self.rgb[row])).permute(2, 0, 1)
        mask = torch.from_numpy(np.asarray(self.mask[row]).astype(np.int64))
        if mask.numel() and (int(mask.min()) < 0 or int(mask.max()) >= self.num_classes):
            raise ValueError(f"mask frame {self.frames[index]} has a label outside 0..{self.num_classes - 1}")
        return rgb, mask, int(self.episodes[index])


# ----------------------------------------------------------------------------- loss


def batch_pooled_soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = DICE_EPS) -> torch.Tensor:
    """``1 - (2 sum(p1 y1) + eps) / (sum(p1) + sum(y1) + eps)`` over the whole batch.

    ``p1`` is the softmax foreground probability (``1 - p(background)``) and
    ``y1`` the foreground indicator, both summed over every pixel of the
    batch, so all-background frames neither divide by zero nor get their own
    term: the score pools pixels like the evaluation's IoU.
    """
    foreground = 1.0 - logits.float().softmax(1)[:, 0]
    truth = (target > 0).float()
    dice = (2.0 * (foreground * truth).sum() + eps) / (foreground.sum() + truth.sum() + eps)
    return 1.0 - dice


def build_loss(name: str) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, dict[str, float]]]:
    """``ce``: unweighted cross entropy; ``ce_dice``: cross entropy + batch-pooled soft Dice loss, 1:1."""
    if name not in ("ce", "ce_dice"):
        raise ValueError(f"loss must be ce or ce_dice, not {name!r}")
    cross_entropy = nn.CrossEntropyLoss()

    def loss(logits, target):
        ce = cross_entropy(logits.float(), target)
        if name == "ce":
            return ce, {"ce": float(ce.detach())}
        dice = batch_pooled_soft_dice_loss(logits, target)
        return ce + dice, {"ce": float(ce.detach()), "dice": float(dice.detach())}

    return loss


# ----------------------------------------------------------------------------- schedule


def constant_cosine_factor(step: int, *, warmup_steps: int, constant_steps: int, decay_steps: int,
                           min_ratio: float) -> float:
    """Learning-rate factor at optimizer ``step``: linear warmup from 0 over ``warmup_steps``, 1 until
    ``constant_steps``, then a half cosine to ``min_ratio`` over ``decay_steps`` (held after)."""
    if step < warmup_steps:
        return step / warmup_steps
    if step < constant_steps or decay_steps == 0:
        return 1.0
    progress = min(step - constant_steps, decay_steps) / decay_steps
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def validate_scheduler_options(args) -> None:
    """Validate data-independent scheduler options."""
    if args.epochs < 1:
        raise ValueError("epochs must be >= 1")
    if not (args.lr > 0) or not math.isfinite(args.lr):
        raise ValueError(f"lr must be positive and finite, not {args.lr!r}")
    if args.scheduler == "onecycle":
        return
    if args.scheduler != "constant_cosine":
        raise ValueError(f"scheduler must be onecycle or constant_cosine, not {args.scheduler!r}")
    if args.constant_epochs < 0 or args.cosine_decay_epochs < 0:
        raise ValueError("constant_epochs and cosine_decay_epochs must be >= 0")
    if args.constant_epochs + args.cosine_decay_epochs != args.epochs:
        raise ValueError(f"constant_epochs {args.constant_epochs} + cosine_decay_epochs {args.cosine_decay_epochs} "
                         f"!= epochs {args.epochs}")
    if args.warmup_steps < 0:
        raise ValueError(f"warmup_steps {args.warmup_steps} must be >= 0")
    if not 0 <= args.min_lr <= args.lr:
        raise ValueError(f"min_lr {args.min_lr} must be in [0, lr {args.lr}]")


def validate_scheduler_steps(args, steps_per_epoch: int) -> None:
    """Validate scheduler bounds that depend on ``steps_per_epoch``."""
    validate_scheduler_options(args)
    if steps_per_epoch < 1:
        raise ValueError("steps_per_epoch must be positive")
    if args.scheduler == "onecycle":
        total_steps = args.epochs * steps_per_epoch
        if total_steps <= 20:  # OneCycleLR's 5% warmup phase would end at step 0
            raise ValueError(f"onecycle needs more than 20 optimizer steps, not {total_steps}")
        return
    constant_steps = args.constant_epochs * steps_per_epoch
    if not 0 <= args.warmup_steps <= constant_steps:
        raise ValueError(f"warmup_steps {args.warmup_steps} must be in [0, constant steps {constant_steps}]")


def build_scheduler(optimizer, args, steps_per_epoch: int):
    """``onecycle``: OneCycleLR over every step, 5% warmup. ``constant_cosine``: :func:`constant_cosine_factor`."""
    validate_scheduler_steps(args, steps_per_epoch)
    if args.scheduler == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.05)
    options = dict(warmup_steps=args.warmup_steps, constant_steps=args.constant_epochs * steps_per_epoch,
                   decay_steps=args.cosine_decay_epochs * steps_per_epoch, min_ratio=args.min_lr / args.lr)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: constant_cosine_factor(step, **options))


# ----------------------------------------------------------------------------- metrics


class SegmentationScores:
    """Pooled class IoUs and foreground diagnostics of a set of frames."""

    FIELDS = ("tp", "fp", "fn", "pred_area", "gt_area", "frames", "empty_frames", "empty_fp_frames",
              "centroid_error_sum", "centroid_frames")

    def __init__(self, spec: EnvSpec):
        self.spec = spec
        self.counts = {name: dict(intersection=0, union=0) for _, name in spec.classes}
        self.counts["overall"] = dict(intersection=0, union=0)
        self.totals = dict.fromkeys(self.FIELDS, 0.0)

    def add(self, predicted: torch.Tensor, target: torch.Tensor):
        for name, row in iou_counts(predicted, target, self.spec.classes).items():
            self.counts[name]["intersection"] += row["intersection"]
            self.counts[name]["union"] += row["union"]
        pred, truth = predicted > 0, target > 0
        frame = dict(
            tp=(pred & truth).flatten(1).sum(1), fp=(pred & ~truth).flatten(1).sum(1),
            fn=(~pred & truth).flatten(1).sum(1), pred_area=pred.flatten(1).sum(1),
            gt_area=truth.flatten(1).sum(1),
        )
        empty = frame["gt_area"] == 0
        frame.update(frames=torch.ones_like(empty, dtype=torch.long), empty_frames=empty.long(),
                     empty_fp_frames=(empty & (frame["pred_area"] > 0)).long())
        rows = torch.arange(pred.shape[-2], device=pred.device, dtype=torch.float64)[:, None]
        cols = torch.arange(pred.shape[-1], device=pred.device, dtype=torch.float64)[None, :]

        def centroid(mask):
            area = mask.flatten(1).sum(1).double().clamp_min(1)
            return torch.stack(((mask * rows).flatten(1).sum(1) / area, (mask * cols).flatten(1).sum(1) / area), 1)

        both = (frame["pred_area"] > 0) & (frame["gt_area"] > 0)
        error = (centroid(pred) - centroid(truth)).norm(dim=1)
        frame.update(centroid_error_sum=torch.where(both, error, torch.zeros_like(error)),
                     centroid_frames=both.long())
        for key in self.FIELDS:
            self.totals[key] += float(frame[key].double().sum())

    @staticmethod
    def foreground(totals: Mapping[str, float]) -> dict[str, float | None]:
        tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]

        def ratio(a, b):
            return a / b if b else None

        return dict(
            foreground_iou=ratio(tp, tp + fp + fn) if tp + fp + fn else 1.0,
            precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
            area_ratio=ratio(totals["pred_area"], totals["gt_area"]),
            centroid_error_px=ratio(totals["centroid_error_sum"], totals["centroid_frames"]),
            centroid_frames=int(totals["centroid_frames"]),
            empty_frame_fp_rate=ratio(totals["empty_fp_frames"], totals["empty_frames"]),
            empty_frames=int(totals["empty_frames"]), frames=int(totals["frames"]),
        )

    def summary(self) -> dict[str, Any]:
        iou = iou_from_counts(self.counts)
        iou["miou"] = float(np.mean([iou[name] for name in self.spec.miou_names]))
        return dict(iou=iou, counts=self.counts, **self.foreground(self.totals))


@torch.no_grad()
def evaluate(model, loader, spec: EnvSpec, device, *, loss_fn=None, bf16: bool = False,
             visualization: Path | None = None) -> dict[str, Any]:
    """Score ``model`` on ``loader``."""
    model.eval()
    scores = SegmentationScores(spec)
    total_loss, total = 0.0, 0
    for rgb, mask, _ in loader:
        rgb, mask = rgb.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            logits = model(unet_input(rgb))
        logits = logits.float()
        if loss_fn is not None:
            total_loss += float(loss_fn(logits, mask)[0]) * len(rgb)
            total += len(rgb)
        predicted = logits.argmax(1)
        scores.add(predicted, mask)
        if visualization is not None:
            save_visualization(rgb.cpu(), mask.cpu(), predicted.cpu(), visualization)
            visualization = None
    result = scores.summary()
    if loss_fn is not None:
        result["loss"] = total_loss / max(total, 1)
    return result


def save_visualization(rgb, target, predicted, path, max_samples=8):
    from torchvision.utils import save_image

    from physicalworld.evaluation.segmentation import overlay_masks

    count = min(max_samples, len(rgb))
    images = rgb[:count].float() / 127.5 - 1
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rows = [((images + 1) / 2).clamp(0, 1), overlay_masks(images, target[:count].clamp(max=2)),
            overlay_masks(images, predicted[:count].clamp(max=2))]
    save_image(torch.cat(rows), path, nrow=count)


# ----------------------------------------------------------------------------- training


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def checkpoint_payload(model, spec: EnvSpec, args, *, epoch: int, global_step: int, best: float,
                       best_epoch: int, splits: Mapping[str, np.ndarray], identity: str | None) -> dict[str, Any]:
    return {
        "format_version": f"physicalworld.{args.env}_segmentation.v1",
        "model": model.state_dict(),
        "architecture": {"class": "physicalworld.evaluation.segmentation.UNet", "num_classes": len(spec.labels)},
        "epoch": epoch,
        "global_step": global_step,
        "selection_metric": spec.selection_metric,
        best_score_key(spec.selection_metric): best,
        "best_epoch": best_epoch,
        "labels": list(spec.labels),
        "preprocessing": PREPROCESSING,
        "image_zarr": str(args.image_zarr),
        "mask_zarr": str(args.mask_zarr),
        "episode_identity_sha256": identity,
        "split": {name: [int(e) for e in episodes] for name, episodes in splits.items() if name != "test"},
        "args": {key: _plain(value) for key, value in vars(args).items()},
    }


def check_run_options(args) -> None:
    """Reject invalid or conflicting run options before anything is read or written.

    Raises:
        ValueError: Invalid training/scheduler options or ``audit_test_split``
            without a ``val_holdout_episodes > 0`` holdout.
        FileExistsError: ``output_dir`` already holds files and ``overwrite`` is not set.
    """
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    if args.max_steps_per_epoch is not None and args.max_steps_per_epoch < 1:
        raise ValueError(f"max_steps_per_epoch must be >= 1 or None, not {args.max_steps_per_epoch!r}")
    validate_scheduler_options(args)
    if args.audit_test_split and args.val_holdout_episodes <= 0:
        raise ValueError("--audit-test-split requires --val-holdout-episodes > 0: with no holdout, the "
                         "meta/split == 1 episodes are the dev_val split that selects model_best.pth, so they "
                         "are not held out from checkpoint selection")
    output = Path(args.output_dir)
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"--output-dir {output} exists and is not a directory")
    if output.is_dir() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"--output-dir {output} already exists and is not empty; choose a new directory "
                              "or pass --overwrite to write into it")


def train(args) -> dict[str, Any]:
    """Train, select on ``dev_val``, save ``model_best.pth``/``model_last.pth`` and :data:`RESULT_NAME`.

    The acceptance threshold is checked only after everything is written.
    """
    spec = ENVS[args.env]
    check_run_options(args)
    images, masks = validate_pair(spec, args.image_zarr, args.mask_zarr)
    splits = holdout_split(_episode_split(images), args.val_holdout_episodes, args.split_seed)
    if args.audit_test_split and not len(splits["test"]):
        raise ValueError("--audit-test-split requires at least one meta/split == 1 episode")
    if args.val_holdout_episodes > 0:
        leaked = set(splits["test"]) & (set(splits["train"]) | set(splits["dev_val"]))
        if leaked:
            raise AssertionError(f"meta/split == 1 episodes {sorted(leaked)} leaked into training or selection")
    identity = images.attrs.get("episode_identity_sha256") or masks.attrs.get("episode_identity_sha256")

    ends = np.asarray(images["meta/episode_ends"][:], dtype=np.int64)
    starts = np.r_[0, ends[:-1]]
    train_frames = int(np.sum(ends[splits["train"]] - starts[splits["train"]]))
    num_batches = math.ceil(train_frames / args.batch_size)
    steps_per_epoch = num_batches if args.max_steps_per_epoch is None else min(
        num_batches, args.max_steps_per_epoch)
    validate_scheduler_steps(args, steps_per_epoch)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output = Path(args.output_dir)
    checkpoints = output / "checkpoints"

    def frames(name):
        return SegmentationFrames(images, masks, splits[name], len(spec.labels), args.in_memory)

    loader_options = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_set, dev_set = frames("train"), frames("dev_val")
    train_loader = DataLoader(train_set, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                              **loader_options)
    dev_loader = DataLoader(dev_set, shuffle=False, **loader_options)

    model = UNet(num_classes=len(spec.labels)).to(device)
    loss_fn = build_loss(args.loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args, steps_per_epoch)
    bf16 = args.bf16 and device.type == "cuda"

    checkpoints.mkdir(parents=True, exist_ok=True)

    config = {key: _plain(value) for key, value in vars(args).items()}
    config.update(device=str(device), steps_per_epoch=steps_per_epoch, train_frames=len(train_set),
                  dev_val_frames=len(dev_set), labels=list(spec.labels),
                  split={name: [int(e) for e in eps] for name, eps in splits.items()})
    run = None
    if args.wandb_mode != "disabled":
        import wandb

        run = wandb.init(project=args.wandb_project, job_type=f"{args.env}_segmentation", config=config,
                         mode=args.wandb_mode)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    best, best_epoch, best_metrics, history, global_step = -1.0, 0, None, [], 0
    metric = spec.selection_metric
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        seen, running = 0, {}
        for step, (rgb, mask, _) in enumerate(train_loader):
            if step >= steps_per_epoch:
                break
            rgb, mask = rgb.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model(unet_input(rgb))
            loss, parts = loss_fn(logits, mask)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            seen += len(rgb)
            for key, value in {"loss": float(loss.detach()), **parts}.items():
                running[key] = running.get(key, 0.0) + value * len(rgb)
        dev = evaluate(model, dev_loader, spec, device, loss_fn=loss_fn, bf16=bf16,
                       visualization=output / "visualizations" / f"dev_val_epoch{epoch:04d}.png"
                       if args.save_visualizations else None)
        score = dev["iou"][metric]
        row = dict(epoch=epoch, global_step=global_step, lr=optimizer.param_groups[0]["lr"],
                   train={key: value / max(seen, 1) for key, value in running.items()}, dev_val=dev,
                   elapsed_seconds=time.time() - started)
        if score > best:
            best, best_epoch, best_metrics = score, epoch, dev
            torch.save(checkpoint_payload(model, spec, args, epoch=epoch, global_step=global_step, best=best,
                                          best_epoch=best_epoch, splits=splits, identity=identity),
                       checkpoints / "model_best.pth")
        history.append(row)
        if run is not None:
            run.log({"epoch": epoch, "train/lr": row["lr"], **{f"train/{k}": v for k, v in row["train"].items()},
                     **{f"dev_val/iou/{k}": v for k, v in dev["iou"].items()}}, step=global_step)
        print(json.dumps({key: row[key] for key in ("epoch", "global_step", "lr", "train")}
                         | {"dev_val_iou": dev["iou"]}), flush=True)
    torch.save(checkpoint_payload(model, spec, args, epoch=args.epochs, global_step=global_step, best=best,
                                  best_epoch=best_epoch, splits=splits, identity=identity),
               checkpoints / "model_last.pth")

    result = {
        "format_version": RESULT_FORMAT,
        "env": args.env,
        "selection_metric": metric,
        "selection_split": "dev_val" if args.val_holdout_episodes > 0 else "meta/split == 1",
        best_score_key(metric): best,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "last_metrics": history[-1]["dev_val"],
        "history": history,
        "acceptance_threshold": args.acceptance_threshold,
        "accepted": best >= args.acceptance_threshold,
        "split": dict(mode="holdout" if args.val_holdout_episodes > 0 else "meta_split", seed=args.split_seed,
                      **{f"{name}_episodes": [int(e) for e in eps] for name, eps in splits.items()}),
        "checkpoints": {name: dict(path=str((checkpoints / f"model_{name}.pth").resolve()),
                                   sha256=sha256_file(checkpoints / f"model_{name}.pth"))
                        for name in ("best", "last")},
        "image_zarr": str(args.image_zarr),
        "mask_zarr": str(args.mask_zarr),
        "episode_identity_sha256": identity,
        "wandb_run_id": None if run is None else run.id,
    }
    if args.audit_test_split:
        result["audit_test_split"] = audit(args, spec, images, masks, splits["test"], device, checkpoints, bf16)
    (output / RESULT_NAME).write_text(json.dumps(result, indent=2) + "\n")
    if run is not None:
        run.finish(exit_code=0 if result["accepted"] else 1)
    if not result["accepted"]:
        raise SystemExit(f"best {metric} IoU {best:.6f} is below the acceptance threshold "
                         f"{args.acceptance_threshold:.6f}")
    return result


def audit(args, spec, images, masks, test_episodes, device, checkpoints, bf16):
    """Read-only scores of ``model_best.pth`` and ``model_last.pth`` on ``meta/split == 1``: diagnostics only."""
    from physicalworld.evaluation.segmentation import load_segmentation_model

    loader = DataLoader(SegmentationFrames(images, masks, test_episodes, len(spec.labels), args.in_memory),
                        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    report = {"note": "meta/split == 1 episodes; never used for training or checkpoint selection",
              "episodes": [int(e) for e in test_episodes]}
    for name in ("best", "last"):
        model, _ = load_segmentation_model(checkpoints / f"model_{name}.pth", device)
        report[f"model_{name}"] = evaluate(model, loader, spec, device, bf16=bf16)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--env", required=True, choices=sorted(ENVS))
    parser.add_argument("--image-zarr", required=True, type=Path)
    parser.add_argument("--mask-zarr", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true",
                        help="write into an --output-dir that already holds files (replacing those of the same name)")
    parser.add_argument("--val-holdout-episodes", type=int, default=0,
                        help="dev_val episodes drawn from meta/split == 0 (0: select on meta/split == 1)")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--audit-test-split", action="store_true",
                        help="after training, score both checkpoints on meta/split == 1 (diagnostics only); "
                             "requires --val-holdout-episodes > 0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=1e-4,
                        help="peak (onecycle max_lr) or constant learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--scheduler", choices=("onecycle", "constant_cosine"), default="onecycle")
    parser.add_argument("--warmup-steps", type=int, default=500, help="constant_cosine only")
    parser.add_argument("--constant-epochs", type=int, default=1, help="constant_cosine only")
    parser.add_argument("--cosine-decay-epochs", type=int, default=1, help="constant_cosine only")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="constant_cosine only")
    parser.add_argument("--loss", choices=("ce", "ce_dice"), default="ce")
    parser.add_argument("--bf16", action="store_true", help="CUDA bf16 autocast")
    parser.add_argument("--acceptance-threshold", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--in-memory", action=argparse.BooleanOptionalAction, default=False,
                        help="read the chosen episodes into memory once (only for datasets that fit in RAM)")
    parser.add_argument("--max-steps-per-epoch", type=int, default=None, help="cap optimizer steps per epoch (smoke runs)")
    parser.add_argument("--save-visualizations", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--wandb-project", default="physicalworld")
    args = parser.parse_args(argv)
    for key in ("image_zarr", "mask_zarr", "output_dir"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    return args


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
