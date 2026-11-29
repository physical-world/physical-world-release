"""Batch and epoch loops for the bound Vanilla and TSWM objectives."""

from itertools import chain
import json
import sys

from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf
import torch

from physicalworld.datasets.build import build_datasets, context_settings, first_groups
from physicalworld.datasets.common import window_dataloader
from physicalworld.datasets.physics import privileged_physics
from physicalworld.env.registry import get_env, load_collection
from physicalworld.models.construction import build_world_model, sample_dimensions
from physicalworld.runtime.checkpoints import (dino_inputs, load_components, open_run, save_checkpoint,
                                               save_normalization)
from physicalworld.runtime.paths import repo_path
from physicalworld.runtime.run_logging import RunLogger
from physicalworld.training.training_state import check_resume, model_config, restore_training, save_training


# Parameter groups of a DINO-WM model, in the order their optimizers are created.
GROUPS = ("predictor", "embeddings", "context_encoder", "decoder", "encoder")


def required_groups(bound, train_decoder):
    """Return the parameter groups a model trains.

    PhysiCalWorld adds its Context encoder, a trained decoder its decoder and TSWM its
    projector and aggregator.
    """
    needed = {"predictor", "embeddings"}
    if bound.method == "physical_world":
        needed.add("context_encoder")
    if train_decoder:
        needed.add("decoder")
    if bound.method == "tswm":
        needed.add("encoder")
    return needed


def build_optimizers(model, bound, settings):
    """Create one optimizer per parameter group of ``settings.optimizers``.

    The DINOv2 backbone stays frozen; TSWM trains the rest of its encoder.
    The decoder is trained unless ``settings.decoder_checkpoint`` gives a
    decoder to copy, in which case its optimizer settings are not used.

    Args:
        model: World model.
        bound: Its model configuration.
        settings: The ``training`` section.

    Returns:
        The optimizers by group name, in :data:`GROUPS` order.

    Raises:
        ValueError: The configured groups differ from those the model trains.
    """
    train_decoder = settings.decoder_checkpoint is None
    configured = {name for name, group in settings.optimizers.items() if group is not None}
    if not train_decoder:
        configured.discard("decoder")
    needed = required_groups(bound, train_decoder)
    if configured != needed:
        raise ValueError(f"training.optimizers must set exactly {sorted(needed)} for {bound.method}; "
                         f"got {sorted(configured)}")
    model.encoder.requires_grad_(False)
    if model.decoder is not None:
        model.decoder.requires_grad_(train_decoder)
    if bound.method == "tswm":
        model.encoder.requires_grad_(True)
        model.encoder.base_model.requires_grad_(False)
    parameters = {
        "predictor": lambda: model.predictor.parameters(),
        "embeddings": lambda: chain(model.action_encoder.parameters(),
                                    () if model.proprio_encoder is None else model.proprio_encoder.parameters()),
        "context_encoder": lambda: model.ctx_encoder.parameters(),
        "decoder": lambda: model.decoder.parameters(),
        "encoder": lambda: model.encoder.parameters(),
    }
    optimizers = {}
    for name in GROUPS:
        if name in needed:
            group = settings.optimizers[name]
            optimizers[name] = getattr(torch.optim, group.type)(parameters[name](), lr=group.lr,
                                                                weight_decay=group.weight_decay)
    return optimizers


def optimization_step(model, optimizers, obs, action, gradient_clip, accelerator):
    """Take one update inside ``accelerator.accumulate``.

    The prepared optimizers clear their gradients after each synchronized
    update; the gradient norm is reported only at an update boundary.
    """
    model.train()
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.encoder.train("encoder" in optimizers)
    train_decoder = "decoder" in optimizers
    if unwrapped.decoder is not None:
        unwrapped.decoder.train(train_decoder)
    _, _, _, loss, losses = model(obs, action, decode_images=train_decoder)
    accelerator.backward(loss)
    metrics = {key: value.detach() for key, value in losses.items()}
    if accelerator.sync_gradients:
        accelerator.unscale_gradients()
        metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip, error_if_nonfinite=True).detach()
    for optimizer in optimizers.values():
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return metrics


def batch_to_device(batch, device):
    """Move model inputs, including any valid-frame mask; raw state stays on CPU."""
    obs, action, _ = batch
    return {key: value.to(device) for key, value in obs.items()}, action.to(device)


def run_epoch(model, loader, device, *, accelerator, optimizers, gradient_clip, global_step, logger):
    """Train when optimizers are supplied, otherwise validate without gradients.

    Match the reference log's equal weighting of batch means, including the
    partial last batch. Accelerate reduces rank means; its prepared loaders
    repeat tail samples to keep ranks even. Keep scalar records for inspection.
    """
    training = optimizers is not None
    if not training:
        model.eval()
    if training:
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
    batches = []
    totals, counts = {}, {}
    for batch in loader:
        obs, action = batch_to_device(batch, device)
        with torch.set_grad_enabled(training):
            if training:
                with accelerator.accumulate(model):
                    metrics = optimization_step(model, optimizers, obs, action, gradient_clip, accelerator)
                if accelerator.sync_gradients:
                    global_step += 1
            else:
                _, prediction, _, _, metrics = model(obs, action, decode_images=True)
        metrics = {key: accelerator.reduce(value.detach(), reduction="mean") for key, value in metrics.items()}
        values = {key: value.item() for key, value in metrics.items()}
        if logger is not None:
            if training and accelerator.sync_gradients:
                logger.log({f"train/batch/{key}": value for key, value in values.items()}, global_step)
            elif not training and not batches and prediction is not None:
                image = torch.cat((obs["visual"][0, -1], prediction[0, -1]), dim=-1)
                logger.log({}, global_step, {"validation/GT_prediction": image})
        batches.append({"global_step": global_step, "batch_size": len(action), **values})
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + 1
    return {"metrics": {key: value / counts[key] for key, value in totals.items()},
            "batches": batches, "global_step": global_step}


def train_dinowm(config, name):
    """Train a DINO-WM-based visual world model.

    Covers the Vanilla, TSWM, Privileged Physics, PhysiCalWorld, Prefix Context and
    Long History methods. Checkpoints, histories and run metadata are written
    to the run directory of :func:`physicalworld.runtime.checkpoints.open_run`.

    Args:
        config: Composed training configuration, for example
            ``configs/entry/train/reacher/physical_world.yaml``.
        name: The configuration's name, ``<environment>/<experiment>``.

    Raises:
        ValueError: The optimizers do not match the trained parameter groups,
            the global batch does not divide among the processes, or the
            resume is rejected (:func:`check_resume`).
    """
    bound = model_config(config)
    settings = config.training
    accumulation = settings.gradient_accumulation_steps
    accelerator = Accelerator(
        cpu=settings.cpu,
        mixed_precision=settings.mixed_precision,
        split_batches=True,
        gradient_accumulation_steps=accumulation,
    )
    if settings.batch_size % accelerator.num_processes:
        raise ValueError("Global batch size must be divisible by the number of ranks")
    resumed = check_resume(config, accelerator.num_processes)
    set_seed(settings.seed)
    run = open_run(config, name, bound, accelerator,
                   dict(dino_inputs(config), init_from=settings.init_from, decoder_checkpoint=settings.decoder_checkpoint),
                   resumed)
    runtime = {
        "rank": accelerator.process_index,
        "local_rank": accelerator.local_process_index,
        "world_size": accelerator.num_processes,
        "device": str(accelerator.device),
        "global_batch_size": settings.batch_size,
        "per_rank_batch_size": settings.batch_size // accelerator.num_processes,
        "effective_batch_size": settings.batch_size * accumulation,
        "mixed_precision": accelerator.mixed_precision,
        "gradient_accumulation_steps": accumulation,
        "split_batches": True,
        "even_batches": True,
        "torch": str(torch.__version__),
    }
    (run / f"rank-{accelerator.process_index}.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(f"Run directory: {run}", file=sys.stderr, flush=True)
    print(json.dumps(runtime), flush=True)
    spec = get_env(bound.environment)
    manifest = load_collection(bound.environment, config.collection)
    normalization = spec.normalization(manifest)
    splits = spec.split(manifest)
    groups = settings.train_groups
    if groups is not None:
        # Data-size ablation: train on the first N dynamics groups; validation and normalization stay unchanged.
        splits["train"] = first_groups(manifest, splits["train"], groups)
        print(
            f"train_groups={groups}: {len(splits['train'])} training episodes",
            file=sys.stderr,
            flush=True,
        )
    physics = None
    if bound.method == "privileged_physics":
        physics, physical_normalization, _ = privileged_physics(manifest, spec.name)
        normalization.update(physical_normalization)
    save_normalization(run, normalization, accelerator)
    datasets = build_datasets(
        spec, manifest, splits, normalization, num_frames=bound.num_hist + bound.num_pred,
        frameskip=bound.frameskip, image_size=bound.img_size,
        window_frames=bound.window_frames if bound.method == "long_history" else None,
        physics=physics, context=context_settings(config, bound),
        inspection_batch_size=settings.batch_size if config.inspection else None,
    )
    loaders = [window_dataloader(datasets[phase], settings.batch_size, phase == "train", settings.seed,
                                 settings.num_workers, drop_last=settings.drop_last and phase == "train")
               for phase in ("train", "validation")]
    model = build_world_model(bound, config.dino_weights, sample_dimensions(loaders[0].dataset[0]))
    if settings.init_from:
        load_components(model, torch.load(repo_path(settings.init_from), map_location="cpu", weights_only=True))
    elif settings.decoder_checkpoint is not None:
        # The decoder is not trained; it renders images for evaluation only, so take a trained one.
        payload = torch.load(repo_path(settings.decoder_checkpoint), map_location="cpu", weights_only=True)
        model.decoder.load_state_dict(payload["decoder"], strict=True)
    optimizers = build_optimizers(model, bound, settings)
    model, train_loader, validation_loader, *prepared = accelerator.prepare(
        model, *loaders, *optimizers.values()
    )
    optimizers = dict(zip(optimizers, prepared))
    logger = None
    try:
        if accelerator.is_main_process:
            logger = RunLogger(run, project=settings.logging.project, config=OmegaConf.to_container(config, resolve=True),
                               mode=settings.logging.mode, resumed=None if resumed is None else (resumed['run'], resumed['step']))
        history, step = restore_training(config, accelerator, [train_loader, validation_loader], resumed)

        start = history[-1]["epoch"] if history else 0
        # A reduced run trains one epoch beyond the restored history.
        epochs = start + 1 if config.inspection else settings.epochs
        for epoch in range(start + 1, epochs + 1):
            training = run_epoch(model, train_loader, accelerator.device, accelerator=accelerator, optimizers=optimizers,
                                 gradient_clip=settings.gradient_clip, global_step=step, logger=logger)
            step = training["global_step"]
            validation = run_epoch(model, validation_loader, accelerator.device, accelerator=accelerator,
                                   optimizers=None, gradient_clip=None, global_step=step, logger=logger)
            if logger is not None:
                metrics = {f"{phase}/epoch/{key}": value for phase, result in
                           (("train", training), ("validation", validation)) for key, value in result["metrics"].items()}
                logger.log({"epoch": epoch, **metrics}, step)
                logger.flush()
            history.append({"epoch": epoch, "train": training, "validation": validation})
            if accelerator.is_main_process:
                (run / "history.json").write_text(json.dumps(history, indent=2) + "\n")
                save_checkpoint(run / f"model_{epoch}.pth", accelerator.unwrap_model(model), optimizers,
                                epoch=epoch, global_step=step)
            save_training(run, config, bound, accelerator, [train_loader, validation_loader], history, step)
        accelerator.wait_for_everyone()
    finally:
        if logger is not None:
            logger.close()
    accelerator.wait_for_everyone()
