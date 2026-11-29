"""LeWM objectives and bounded or full training with differentiable rank statistics."""
import json

from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.distributed.nn.functional import all_gather

from physicalworld.datasets.build import build_datasets, context_settings
from physicalworld.datasets.common import window_dataloader
from physicalworld.env.registry import get_env, load_collection
from physicalworld.models.construction import input_dimensions
from physicalworld.models.lewm.construction import build_model
from physicalworld.models.lewm.preprocessing import prepare_info
from physicalworld.models.lewm.schedule import warmup_cosine, warmup_updates
from physicalworld.models.lewm.sigreg import SIGReg
from physicalworld.runtime.checkpoints import open_run, save_normalization, write_checkpoint
from physicalworld.runtime.paths import repo_path
from physicalworld.runtime.run_logging import RunLogger, epoch_metrics
from physicalworld.training.training_state import check_resume, model_config, restore_training, save_training


class LeWMObjective(nn.Module):
    """LeWM prediction loss plus SIGReg on the visual embeddings, gathered over all processes.

    Args:
        model: LeWM JEPA.
        num_hist: History frames of a window.
        num_pred: Predicted frames of a window.
        sigreg_weight: Weight of the SIGReg term.
        knots: SIGReg integration knots.
        num_proj: SIGReg random projections.
        t_max: Upper limit of the SIGReg integration.
        temporally_centered: Whether SIGReg applies to the temporal residuals of the embeddings (TC-LeWM).
    """

    def __init__(self, model, *, num_hist, num_pred, sigreg_weight, knots, num_proj, t_max, temporally_centered):
        super().__init__()
        self.model = model
        self.sigreg = SIGReg(knots, num_proj, t_max)
        self.history_size = num_hist
        self.num_preds = num_pred
        self.sigreg_weight = sigreg_weight
        self.temporally_centered = temporally_centered

    def forward(self, observation, action):
        info = self.model.encode(prepare_info(observation, action))
        predicted = self.model.predict(info['emb'][:, :self.history_size],
                                       info['act_emb'][:, :self.history_size], info.get('ctx_emb'))
        losses = self.model.prediction_losses(predicted, info['emb'][:, self.num_preds:])
        visual = info['visual_emb']
        if self.temporally_centered:
            from physicalworld.models.lewm.temporal import temporal_residual, temporal_statistics
            losses.update(temporal_statistics(visual))
            visual = temporal_residual(visual)
        if torch.distributed.is_initialized():
            visual = torch.cat(all_gather(visual), dim=0)
        losses['sigreg_loss'] = self.sigreg(visual.transpose(0, 1))
        losses['loss'] = losses['pred_loss'] + self.sigreg_weight * losses['sigreg_loss']
        return losses


def run_epoch(objective, loader, device, *, accelerator, optimizer, gradient_clip, logger, global_step, scheduler,
              accumulation_steps):
    """Log one W&B row per optimizer update.

    Validation and accumulation micro-batches do not advance the step, so
    they are not logged per batch; the caller logs the epoch means.
    """
    training = optimizer is not None
    objective.train(training)
    records = []
    if training:
        optimizer.zero_grad(set_to_none=True)
    for batch_index, (observation, action, _) in enumerate(loader):
        observation = {key:value.to(device) for key,value in observation.items()}
        action = action.to(device)
        updated = False
        with torch.set_grad_enabled(training):
            losses = objective(observation, action)
            if training:
                accelerator.backward(losses['loss'])
                used_lr = optimizer.param_groups[0]['lr']
                if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(loader):
                    if accumulation_steps > 1:
                        for parameter in objective.parameters():
                            if parameter.grad is not None:
                                group_size = min(accumulation_steps, len(loader) - (batch_index // accumulation_steps) * accumulation_steps)
                                parameter.grad.div_(group_size)
                    norm = torch.nn.utils.clip_grad_norm_(objective.parameters(), gradient_clip,
                                                          error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
                    global_step += 1
                    updated = True
                    losses['grad_norm'] = norm
                losses['learning_rate'] = losses['loss'].new_tensor(used_lr)
                losses['next_learning_rate'] = losses['loss'].new_tensor(optimizer.param_groups[0]['lr'])
        losses = {key:accelerator.reduce(value.detach(), reduction='mean') for key,value in losses.items()}
        metrics = {key:float(value.detach()) for key,value in losses.items()}
        if logger is not None and updated:
            logger.log({f'train/batch/{key}':value for key,value in metrics.items()}, global_step)
        records.append(dict(batch_size=len(action), global_step=global_step, **metrics))
    summary = {key:sum(record[key] * record['batch_size'] for record in records if key in record)
               /sum(record['batch_size'] for record in records if key in record)
               for key in metrics}
    return dict(metrics=summary, batches=records, global_step=global_step)


def train_lewm(config, name):
    """Train a LeWM world model.

    Weights, optimizer and scheduler states are saved after every epoch to the
    run directory of :func:`physicalworld.runtime.checkpoints.open_run`.

    Args:
        config: Composed training configuration, for example
            ``configs/entry/train/pusht/lewm.yaml``.
        name: The configuration's name, ``<environment>/<experiment>``.

    Raises:
        ValueError: The resume is rejected
            (:func:`physicalworld.training.training_state.check_resume`).
    """
    bound = model_config(config)
    settings = config.training
    accelerator = Accelerator(cpu=settings.cpu, mixed_precision=settings.mixed_precision, split_batches=True)
    resumed = check_resume(config, accelerator.num_processes, fixed_epochs=True)
    set_seed(settings.seed)
    spec = get_env(bound.environment)
    collection = load_collection(bound.environment, config.collection)
    normalization = spec.normalization(collection)
    context = context_settings(config, bound)
    # The model is built before any window is read: reading samples first has been seen to change the last bit
    # of the ViT position-embedding initialization in some processes.
    model = build_model(bound, input_dimensions(spec, normalization, bound.frameskip, context is not None))
    if settings.init_from:
        payload = torch.load(repo_path(settings.init_from), map_location="cpu", weights_only=True)
        model.load_state_dict(payload['model'], strict=True)
    if accelerator.num_processes > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    datasets = build_datasets(spec, collection, spec.split(collection), normalization,
                              num_frames=bound.num_hist + bound.num_pred, frameskip=bound.frameskip,
                              image_size=bound.img_size, window_frames=None, physics=None, context=context,
                              inspection_batch_size=settings.batch_size if config.inspection else None)
    objective = LeWMObjective(model, num_hist=bound.num_hist, num_pred=bound.num_pred,
                              sigreg_weight=settings.sigreg.weight, knots=settings.sigreg.knots,
                              num_proj=settings.sigreg.num_proj, t_max=settings.sigreg.t_max,
                              temporally_centered=settings.sigreg.temporally_centered)
    group = settings.optimizers.model
    optimizer = getattr(torch.optim, group.type)(model.parameters(), lr=group.lr, weight_decay=group.weight_decay)
    accumulation_steps = settings.gradient_accumulation_steps
    batch_size = settings.batch_size
    loaders = [window_dataloader(datasets[phase], batch_size, phase == 'train', settings.seed,
                                settings.num_workers, drop_last=settings.drop_last and phase == 'train')
               for phase in ('train', 'validation')]
    objective, optimizer, train, validation = accelerator.prepare(objective, optimizer, *loaders)
    total_updates = ((len(train) + accumulation_steps - 1) // accumulation_steps) * settings.epochs
    scheduler = warmup_cosine(optimizer.optimizer, total_updates, settings.lr_warmup_fraction)
    accelerator.register_for_checkpointing(scheduler)
    run = open_run(config, name, bound, accelerator, dict(manifest=config.collection.manifest,
                                                          init_from=settings.init_from), resumed)
    save_normalization(run, normalization, accelerator)
    if accelerator.is_main_process:
        runtime = dict(world_size=accelerator.num_processes, global_batch_size=batch_size,
                       per_rank_batch_size=batch_size // accelerator.num_processes,
                       gradient_accumulation_steps=accumulation_steps,
                       effective_batch_size=batch_size * accumulation_steps,
                       scheduler_total_updates=total_updates,
                       scheduler_warmup_updates=warmup_updates(total_updates, settings.lr_warmup_fraction),
                       mixed_precision=accelerator.mixed_precision, torch=str(torch.__version__))
        (run/f'rank-{accelerator.process_index}.json').write_text(json.dumps(runtime, indent=2) + '\n')
    accelerator.wait_for_everyone()
    logger = RunLogger(run, project=settings.logging.project, config=OmegaConf.to_container(config, resolve=True),
                       mode=settings.logging.mode, resumed=None if resumed is None else (resumed['run'], resumed['step'])
                       ) if accelerator.is_main_process else None
    try:
        history, step = restore_training(config, accelerator, [train, validation], resumed)
        start = history[-1]["epoch"] if history else 0
        epochs = start + 1 if config.inspection else settings.epochs
        for epoch in range(start + 1, epochs + 1):
            training = run_epoch(objective, train, accelerator.device, optimizer=optimizer, accelerator=accelerator,
                                  gradient_clip=settings.gradient_clip, logger=logger, global_step=step,
                                  scheduler=scheduler, accumulation_steps=accumulation_steps)
            step = training['global_step']
            evaluation = run_epoch(objective, validation, accelerator.device, accelerator=accelerator, optimizer=None,
                                   gradient_clip=None, logger=None, global_step=step, scheduler=None,
                                   accumulation_steps=accumulation_steps)
            if logger is not None:
                logger.log(epoch_metrics(epoch, train=training['metrics'], validation=evaluation['metrics']), step)
                logger.flush()
            history.append(dict(epoch=epoch, train=training, validation=evaluation))
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(objective).model
                write_checkpoint(run/f'model_{epoch}.pth', dict(
                    epoch=epoch, global_cur_train_steps=step, dimensions=unwrapped.dimensions,
                    model=unwrapped.state_dict(), model_optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict()))
                (run/'history.json').write_text(json.dumps(history, indent=2))
            save_training(run, config, bound, accelerator, [train, validation], history, step, fixed_epochs=True)
    finally:
        if logger is not None:
            logger.close()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print(run, flush=True)
