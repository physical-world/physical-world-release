"""Run directories, provenance and world-model checkpoints."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import subprocess

from omegaconf import OmegaConf
import torch

from physicalworld.models.dino import DINOV2_REPO, WEIGHTS_URL, DinoV2Encoder, dino_weights_path
from physicalworld.runtime.paths import ROOT, repo_path


def source_revision():
    """Git commit of this checkout, or None for a source download without git metadata."""
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, capture_output=True)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def file_record(path):
    """Resolved path, size and modification time of an input file, for a run's bindings."""
    path = repo_path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


EPOCH_FILE = re.compile(r"(?:model_|state_epoch_)(\d+)(?:\.pth)?")


def saved_epoch(name):
    """The epoch of a run's ``model_<N>.pth`` or ``state_epoch_<N>`` entry, or ``None`` for other names."""
    match = EPOCH_FILE.fullmatch(name)
    return None if match is None else int(match.group(1))


def open_run(config, name, bound, accelerator, inputs, resumed):
    """Create the directory of a training run.

    A run is ``logs/train/<name>/<timestamp>/``: the main process creates it
    and writes ``resolved.yaml`` (the composed configuration), ``model_config.yaml``
    (``bound``) and ``bindings.json`` (the input files, the software versions,
    the source revision and, for a resumed run, ``resumed_from``). A resumed
    run (``training.resume_from``) is a new directory as well; the run it
    continues is never modified, so one state may be resumed several times.
    Its ``history.json`` holds every epoch, while ``model_<k>.pth`` and
    ``state_epoch_<k>/`` exist only for the epochs it trains; the earlier ones
    stay in the run of ``resumed_from``. Every process receives the directory.

    Args:
        config: Composed training configuration.
        name: Experiment configuration name, ``<environment>/<experiment>``.
        bound: Model configuration of the run.
        accelerator: The run's Accelerator.
        inputs: Input files to record, by role: a path, a record (a dict) for
            a file that does not exist yet, or ``None`` for an absent input.
        resumed: The record of
            :func:`physicalworld.training.training_state.check_resume`, or
            ``None`` for a run from scratch or ``training.init_from``.

    Returns:
        The run directory.
    """
    from accelerate.utils import broadcast_object_list

    directory = [None]
    if accelerator.is_main_process:
        run = ROOT / "logs" / "train" / name / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(config, run / "resolved.yaml", resolve=True)
        OmegaConf.save(bound, run / "model_config.yaml", resolve=True)
        assets = {role: path if isinstance(path, dict) else file_record(path)
                  for role, path in inputs.items() if path is not None}
        record = {"assets": assets, "job_id": os.environ.get("SLURM_JOB_ID"), "host": platform.node(),
                  "python": platform.python_version(), "torch": str(torch.__version__),
                  "source_revision": source_revision(), "dino_revision": DINOV2_REPO}
        if resumed is not None:
            source = resumed["run"]
            record["resumed_from"] = {"run": str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source),
                                      "epoch": resumed["epoch"]}
        (run / "bindings.json").write_text(json.dumps(record, indent=2) + "\n")
        directory = [str(run)]
    broadcast_object_list(directory)
    return Path(directory[0])


def save_normalization(run, normalization, accelerator):
    """Write a run's training statistics to ``normalization.pt``."""
    path = Path(run) / "normalization.pt"
    if accelerator.is_main_process:
        with path.open("xb") as stream:
            torch.save(normalization, stream)


def dino_inputs(config):
    """Input files of a DINO-WM-based run: the collection and the DINOv2 weights.

    The Torch Hub weights (``dino_weights: null``) are recorded by their cache
    path, repository and URL; the download may happen after the run is created.
    """
    weights = config.dino_weights
    if weights is None:
        record = {"path": str(dino_weights_path(None).resolve()), "repository": DINOV2_REPO, "url": WEIGHTS_URL}
    else:
        record = repo_path(weights)
    return {"manifest": config.collection.manifest, "dino_weights": record}


# Trained components of a DINO-WM world model, saved as state_dicts. The frozen DINOv2
# backbone is loaded separately from its official weights; TSWM saves the rest of its encoder.
COMPONENTS = ("action_encoder", "proprio_encoder", "predictor", "decoder", "ctx_encoder")
FROZEN_BACKBONE = "base_model."


def write_checkpoint(path, payload):
    """Write ``payload`` to a new file below ``logs/``, never replacing an existing file.

    Args:
        path: Destination file.
        payload: Object for ``torch.save``.

    Raises:
        ValueError: ``path`` is not below ``logs/``.
    """
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT / "logs").resolve()):
        raise ValueError("New checkpoints must be written under logs/")
    with path.open("xb") as stream:
        torch.save(payload, stream)


def encoder_state(encoder):
    """The trained part of a TSWM encoder's state_dict: everything except the frozen DINOv2 backbone."""
    return {key: value for key, value in encoder.state_dict().items() if not key.startswith(FROZEN_BACKBONE)}


def save_checkpoint(path, model, optimizers, *, epoch, global_step):
    """Save a world model and its optimizers.

    The checkpoint holds ``epoch`` (completed epochs), ``global_cur_train_steps``
    (optimizer updates), the model's input ``dimensions``, the ``state_dict`` of
    every trained component (``None`` for an absent proprio encoder) and the
    ``state_dict`` of every optimizer as ``<group>_optimizer``. TSWM also saves
    its encoder without the frozen backbone and its ``data_provenance``.

    Args:
        path: Checkpoint file below ``logs/``; it must not exist.
        model: Unwrapped world model.
        optimizers: Optimizer of each parameter group, by group name.
        epoch: Completed epochs.
        global_step: Optimizer updates.
    """
    path = Path(path).resolve()
    payload = {"epoch": epoch, "global_cur_train_steps": global_step, "dimensions": model.dimensions}
    for name in COMPONENTS:
        if hasattr(model, name):
            module = getattr(model, name)
            payload[name] = None if module is None else module.state_dict()
    if isinstance(model.encoder, DinoV2Encoder):
        payload.update(encoder=encoder_state(model.encoder), data_provenance=model.data_provenance)
    payload.update({f"{name}_optimizer": optimizer.state_dict() for name, optimizer in optimizers.items()})
    write_checkpoint(path, payload)


def load_components(model, payload):
    """Load the saved component ``state_dict`` entries of ``payload`` into ``model``.

    Args:
        model: World model built with the checkpoint's dimensions.
        payload: Checkpoint contents.

    Raises:
        ValueError: A component is present in the model but not in the
            checkpoint, or the other way round.
    """
    for name in COMPONENTS:
        target, source = getattr(model, name, None), payload.get(name)
        if (target is None) != (source is None):
            raise ValueError(f"Checkpoint and model disagree on component {name}")
        if target is not None:
            target.load_state_dict(source, strict=True)
    if isinstance(model.encoder, DinoV2Encoder):
        missing, unexpected = model.encoder.load_state_dict(payload["encoder"], strict=False)
        if unexpected or any(not key.startswith(FROZEN_BACKBONE) for key in missing):
            raise ValueError("Checkpoint encoder does not match the TSWM encoder")


def load_world_model(checkpoint, model_config, dino_weights, *, device, load_decoder):
    """Load a DINO-WM-based world model.

    Args:
        checkpoint: Checkpoint file written by :func:`save_checkpoint`, or a
            released ``model.pth``.
        model_config: The model's ``model_config.yaml``, or the loaded model
            configuration.
        dino_weights: Local DINOv2 weights file, or ``None`` for Torch Hub.
        device: Device of the returned model.
        load_decoder: Whether to keep the image decoder.

    Returns:
        The model, the checkpoint contents and the model configuration.
    """
    from physicalworld.models.construction import build_world_model
    bound = model_config if OmegaConf.is_config(model_config) else OmegaConf.load(repo_path(model_config))
    payload = torch.load(repo_path(checkpoint), map_location="cpu", weights_only=True)
    model = build_world_model(bound, dino_weights, payload["dimensions"])
    load_components(model, payload)
    if "data_provenance" in payload:
        model.data_provenance = payload["data_provenance"]
    if not load_decoder:
        model.decoder = None
    return model.to(device), payload, bound
