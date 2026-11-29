"""A posteriori RGB decoder updates with the complete JEPA frozen."""
import json

from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf
import torch

from physicalworld.datasets.build import build_datasets
from physicalworld.datasets.common import window_dataloader
from physicalworld.env.registry import get_env, load_collection
from physicalworld.models.lewm.checkpoint import load_jepa
from physicalworld.models.lewm.decoder import CLSImageDecoder, load_decoder
from physicalworld.models.lewm.preprocessing import prepare_info
from physicalworld.runtime.checkpoints import open_run, save_normalization, write_checkpoint
from physicalworld.runtime.run_logging import RunLogger, epoch_metrics
from physicalworld.training.training_state import check_resume, model_config, restore_training, save_training


def decoder_epoch(jepa, decoder, loader, device, *, optimizer, gradient_clip, logger, global_step):
    """Run one epoch of decoder updates (``optimizer`` given) or of validation (``optimizer=None``).

    The gradient norm is clipped to ``gradient_clip``; with ``inf`` the
    gradients are unchanged, also when they are not finite.

    Returns:
        The mean ``mse``, the per-batch records and the optimizer step reached.
    """
    jepa.eval().requires_grad_(False)
    decoder.train(optimizer is not None)
    records = []
    for observation, action, _ in loader:
        observation = {key:value.to(device) for key,value in observation.items()}
        with torch.no_grad():
            visual = jepa.encode(prepare_info(observation))['visual_emb']
        with torch.set_grad_enabled(optimizer is not None):
            reconstruction = decoder(visual)
            loss = (reconstruction - observation['visual']).square().mean()
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), gradient_clip, error_if_nonfinite=False)
                optimizer.step()
                global_step += 1
                if logger is not None:
                    logger.log({'train/batch/mse':float(loss.detach())}, global_step)
        records.append(dict(batch_size=len(visual), mse=float(loss.detach())))
    count = sum(row['batch_size'] for row in records)
    return dict(mse=sum(row['mse']*row['batch_size'] for row in records)/count,
                batches=records, global_step=global_step)


def train_lewm_decoder(config, name):
    """Train a CLS image decoder on top of a frozen LeWM JEPA.

    The decoder's input width and image size are those of the frozen model,
    which must belong to the configuration's environment and frameskip.
    Decoder weights and optimizer state are saved after every epoch to the
    run directory of :func:`physicalworld.runtime.checkpoints.open_run`,
    with the :func:`physicalworld.models.lewm.checkpoint.weights_digest` of
    the frozen model.

    Args:
        config: Composed training configuration, for example
            ``configs/entry/train/pusht/lewm_decoder.yaml``.
        name: The configuration's name, ``<environment>/<experiment>``.

    Raises:
        ValueError: The frozen model belongs to another environment or
            frameskip, the run has more than one process or accumulates
            gradients, or the resume is rejected
            (:func:`physicalworld.training.training_state.check_resume`).
    """
    settings = config.training
    accelerator = Accelerator(cpu=settings.cpu, mixed_precision=settings.mixed_precision, split_batches=True)
    if accelerator.num_processes != 1:
        raise ValueError("Decoder training currently supports one process")
    if settings.gradient_accumulation_steps != 1:
        raise ValueError("Decoder training does not accumulate gradients; set training.gradient_accumulation_steps=1")
    resumed = check_resume(config, accelerator.num_processes)
    set_seed(settings.seed)
    model, frozen, digest = load_jepa(settings.frozen_model.model, settings.frozen_model.config, accelerator.device)
    if (frozen.environment, frozen.frameskip) != (config.environment, config.frameskip):
        raise ValueError(f"The frozen model is a {frozen.environment} model with frameskip {frozen.frameskip}, "
                         f"not a {config.environment} one with frameskip {config.frameskip}")
    bound = model_config(config)
    decoder_config = dict(input_dim=frozen.embed_dim, hidden_dim=bound.hidden_dim, depth=bound.depth,
                          heads=bound.heads, mlp_ratio=bound.mlp_ratio, image_size=frozen.img_size,
                          patch_size=bound.patch_size)
    decoder = CLSImageDecoder(**decoder_config).to(accelerator.device)
    payload = {'decoder_config': decoder_config, 'frozen_model_digest': digest}
    if settings.init_from:
        loaded, _ = load_decoder(settings.init_from, 'cpu')
        decoder.load_state_dict(loaded.state_dict(), strict=True)
    spec = get_env(config.environment)
    collection = load_collection(config.environment, config.collection)
    normalization = spec.normalization(collection)
    datasets = build_datasets(spec, collection, spec.split(collection), normalization,
                              num_frames=frozen.num_hist + frozen.num_pred, frameskip=frozen.frameskip,
                              image_size=frozen.img_size, window_frames=None, physics=None, context=None,
                              inspection_batch_size=settings.batch_size if config.inspection else None)
    loaders = [window_dataloader(datasets[phase], settings.batch_size, phase == 'train', settings.seed,
                                 settings.num_workers, drop_last=settings.drop_last and phase == 'train')
               for phase in ('train', 'validation')]
    run = open_run(config, name, bound, accelerator,
                   dict(manifest=config.collection.manifest, frozen_model=settings.frozen_model.model,
                        frozen_model_config=settings.frozen_model.config, init_from=settings.init_from), resumed)
    save_normalization(run, normalization, accelerator)
    group = settings.optimizers.decoder
    optimizer = getattr(torch.optim, group.type)(decoder.parameters(), lr=group.lr, weight_decay=group.weight_decay)
    logger = RunLogger(run, project=settings.logging.project, config=OmegaConf.to_container(config, resolve=True),
                       mode=settings.logging.mode, resumed=None if resumed is None else (resumed['run'], resumed['step']))
    try:
        decoder, optimizer, *loaders = accelerator.prepare(decoder, optimizer, *loaders)
        history, step = restore_training(config, accelerator, loaders, resumed)
        start = history[-1]["epoch"] if history else 0
        epochs = start + 1 if config.inspection else settings.epochs
        for epoch in range(start + 1, epochs + 1):
            training = decoder_epoch(model, decoder, loaders[0], accelerator.device, optimizer=optimizer,
                                     gradient_clip=settings.gradient_clip, logger=logger, global_step=step)
            step = training['global_step']
            validation = decoder_epoch(model, decoder, loaders[1], accelerator.device, optimizer=None,
                                       gradient_clip=None, logger=None, global_step=step)
            logger.log(epoch_metrics(epoch, train={'mse': training['mse']}, validation={'mse': validation['mse']}), step)
            logger.flush()
            history.append(dict(epoch=epoch, train=training, validation=validation))
            write_checkpoint(run/f'model_{epoch}.pth', dict(
                payload, epoch=epoch, train_mse=training['mse'], val_mse=validation['mse'],
                lr=group.lr, batch_size=settings.batch_size, decoder_state=decoder.state_dict(),
                decoder_optimizer=optimizer.state_dict(), global_cur_train_steps=step))
            (run/'history.json').write_text(json.dumps(history, indent=2))
            save_training(run, config, bound, accelerator, loaders, history, step)
    finally:
        logger.close()
    print(run, flush=True)
