"""Window-weighted Context supervision with deterministic validation sampling."""
from itertools import islice
import json

from accelerate import Accelerator
from accelerate.utils import set_seed
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset,Subset

from physicalworld.datasets.build import build_context_sampler, context_settings
from physicalworld.datasets.common import window_dataloader
from physicalworld.env.registry import get_env, load_collection
from physicalworld.models.construction import input_dimensions
from physicalworld.models.estimator.estimator import build_estimator
from physicalworld.runtime.checkpoints import open_run, save_normalization, write_checkpoint
from physicalworld.runtime.paths import ROOT, repo_path
from physicalworld.runtime.run_logging import RunLogger
from physicalworld.training.training_state import check_resume, model_config, restore_training, save_training


class PhysicsContextDataset(Dataset):
    """One Context clip from another episode and the target episode's physics label per window.

    Args:
        windows: Windows of the split's episodes.
        contexts: Context clip sampler of the split.
        targets: Physics label of each episode of ``windows``.
        reader: The environment's clip reader.
        validation_seed: Seed of fixed per-window clips, or ``None`` to draw clips from the global state.
    """

    def __init__(self,windows,contexts,targets,reader,validation_seed):
        self.windows = windows
        self.contexts = contexts
        self.targets = targets
        self.reader = reader
        self.validation_seed = validation_seed

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,index):
        position,start = self.windows.locate(index)
        target = self.windows.episode_ids[position]
        rng = None if self.validation_seed is None else np.random.RandomState((self.validation_seed+index)%(2**32))
        # The window lets same-episode samplers keep the prompt disjoint from it; other samplers ignore it.
        record = self.contexts.sample(target,rng,window=(start,self.windows.num_frames*self.windows.frameskip))
        context = self.reader(self.windows.manifest,record,self.contexts.length,
                              self.contexts.frameskip,self.windows.image_size,self.windows.normalization)
        return context,self.targets[position]


def estimator_epoch(model,loader,device,optimizer,gradient_clip,*,accelerator,max_batches,global_step,logger):
    """Run one epoch of estimator updates (``optimizer`` given) or of validation (``optimizer=None``).

    Returns:
        The ``mse`` and ``mean_l2`` of the epoch and the optimizer step reached.
    """
    model.train(optimizer is not None)
    squared = l2 = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for context,target in islice(loader,max_batches):
            context = {k:v.to(device) for k,v in context.items()}
            target = target.to(device)
            prediction = model(context)
            loss = torch.nn.functional.mse_loss(prediction,target)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                accelerator.backward(loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(),gradient_clip,error_if_nonfinite=True)
                optimizer.step()
                global_step += 1
                if logger is not None:
                    logger.log({'train/mse':loss.detach()},global_step)
            prediction,target = accelerator.gather_for_metrics((prediction.detach(),target.detach()))
            delta = prediction-target
            squared += float(delta.square().sum())
            l2 += float(delta.norm(dim=1).sum())
            count += len(target)
    return {'mse':squared/(count*target.shape[-1]),'mean_l2':l2/count},global_step


def estimator_datasets(spec, collection, labels, bound, context, seed, num_frames, inspection_batch_size):
    """Build the training and validation datasets of the physics estimator.

    Every window of a split yields a Context clip from another episode of the
    split and the target episode's normalized physics label. Validation clips
    are drawn from a generator seeded by ``seed`` and the window index, so
    every epoch sees the same clips. A reduced run keeps windows as
    :func:`physicalworld.datasets.build.build_datasets` does.

    Args:
        spec: Environment specification.
        collection: Episode collection.
        labels: Normalized physics label of every episode.
        bound: Estimator model configuration; reads ``frameskip`` and ``img_size``.
        context: Settings of :func:`physicalworld.datasets.build.build_context_sampler`.
        seed: Seed of the validation clips.
        num_frames: Frames per window of the world model the estimator serves.
        inspection_batch_size: A reduced run keeps the first window of each of
            the first ``inspection_batch_size`` episodes of every split
            (Context donors still come from the whole split); ``None`` for a
            full run.

    Returns:
        The training and the validation dataset.
    """
    normalization = spec.normalization(collection)
    datasets = []
    for split, ids in spec.split(collection).items():
        selected = ids if inspection_batch_size is None else ids[:inspection_batch_size]
        windows = spec.dataset(collection, selected, num_frames, bound.frameskip, bound.img_size, normalization,
                               window_frames=None)
        dataset = PhysicsContextDataset(windows, build_context_sampler(collection, ids, context), labels[selected],
                                        spec.read_context, validation_seed=seed if split == 'validation' else None)
        if inspection_batch_size is not None:
            dataset = Subset(dataset, [0, *windows.window_stops[:-1]])
        datasets.append(dataset)
    return datasets


def train_estimator(config, name):
    """Train the standalone physics estimator on Context clips.

    Checkpoints, histories and run metadata are written to the run directory
    of :func:`physicalworld.runtime.checkpoints.open_run`. Every checkpoint
    holds the estimator's ``config`` (its model configuration), the
    ``dimensions`` of its Context inputs, the ``physics`` labels it predicts
    (``names``, ``mean``, ``std``) and the ``input_normalization`` of its
    clips.

    Args:
        config: Composed training configuration, for example
            ``configs/entry/train/reacher/estimator.yaml``.
        name: The configuration's name, ``<environment>/<experiment>``.

    Raises:
        ValueError: The run accumulates gradients, its global batch does not
            divide among the processes, an initialization belongs to another
            environment, or the resume is rejected
            (:func:`physicalworld.training.training_state.check_resume`).
    """
    from physicalworld.datasets.physics import privileged_physics
    bound = model_config(config)
    settings = config.training
    if settings.gradient_accumulation_steps != 1:
        raise ValueError('The estimator does not accumulate gradients; set training.gradient_accumulation_steps=1')
    accelerator = Accelerator(cpu=settings.cpu,mixed_precision=settings.mixed_precision,split_batches=True)
    if settings.batch_size % accelerator.num_processes:
        raise ValueError('Global batch size must be divisible by the number of ranks')
    resumed = check_resume(config, accelerator.num_processes)
    set_seed(settings.seed)
    spec = get_env(bound.environment)
    collection = load_collection(bound.environment, config.collection)
    normalization = spec.normalization(collection)
    labels, physics, names = privileged_physics(collection, bound.environment)
    datasets = estimator_datasets(spec, collection, labels, bound, context_settings(config, bound), settings.seed,
                                  settings.window_frames, settings.batch_size if config.inspection else None)
    loaders = [window_dataloader(d,settings.batch_size,i==0,settings.seed,settings.num_workers,
                                 drop_last=settings.drop_last and i==0)
               for i,d in enumerate(datasets)]
    widths = input_dimensions(spec, normalization, bound.frameskip, context=True)
    dimensions = {key: widths[key] for key in ('context_action_dim', 'context_proprio_dim')}
    estimator = dict(config=OmegaConf.to_container(bound, resolve=True), dimensions=dimensions,
                     physics=dict(names=list(names), mean=physics['physics_mean'].tolist(),
                                  std=physics['physics_std'].tolist()),
                     input_normalization={k:v.tolist() for k,v in normalization.items() if k.endswith(('_mean','_std'))})
    model = build_estimator(bound, dimensions, len(names))
    group = settings.optimizers.model
    optimizer = getattr(torch.optim, group.type)(model.parameters(),lr=group.lr,weight_decay=group.weight_decay)
    epoch = step = 0
    history = []
    best_mse = float('inf')
    best_checkpoint = None
    if settings.init_from:
        payload = torch.load(repo_path(settings.init_from), map_location='cpu', weights_only=True)
        if payload['config']['environment'] != bound.environment:
            raise ValueError('Estimator initialization requires the same physical targets/environment')
        model.ctx_encoder.load_state_dict(payload['ctx_encoder'], strict=True)
        model.regressor.load_state_dict(payload['regressor'], strict=True)
    run = open_run(config, name, bound, accelerator, dict(manifest=config.collection.manifest,
                                                          init_from=settings.init_from), resumed)
    save_normalization(run, normalization, accelerator)
    logger = None
    if accelerator.is_main_process:
        logger = RunLogger(run,project=settings.logging.project,config=OmegaConf.to_container(config,resolve=True),
                           mode=settings.logging.mode,resumed=None if resumed is None else (resumed['run'], resumed['step']))
    try:
        model,optimizer,train_loader,valid_loader = accelerator.prepare(model,optimizer,*loaders)
        history, step = restore_training(config, accelerator, [train_loader, valid_loader], resumed)
        epoch = history[-1]['epoch'] if history else 0
        best_mse = min((row['val_mse'] for row in history), default=float('inf'))
        if resumed is not None:
            best_checkpoint = history[-1]['best_checkpoint']
        for epoch in range(epoch+1,epoch+2 if config.inspection else settings.epochs+1):
            training,step = estimator_epoch(model,train_loader,accelerator.device,optimizer,settings.gradient_clip,
                                             accelerator=accelerator,max_batches=1 if config.inspection else None,
                                             global_step=step,logger=logger)
            validation,_ = estimator_epoch(model,valid_loader,accelerator.device,None,None,accelerator=accelerator,
                                            max_batches=1 if config.inspection else None,global_step=step,logger=None)
            metrics = {'epoch':epoch,**{f'train_{k}':v for k,v in training.items()},**{f'val_{k}':v for k,v in validation.items()}}
            history.append(metrics)
            improved = validation['mse'] < best_mse
            best_mse = min(best_mse,validation['mse'])
            path = run/f'model_{epoch}.pth'
            if improved:
                # Relative to the repository root: after a resume, the best checkpoint may be in the resumed run.
                best_checkpoint = str(path.relative_to(ROOT))
            metrics['best_checkpoint'] = best_checkpoint
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                saved = dict(estimator,epoch=epoch,global_cur_train_steps=step,ctx_encoder=unwrapped.ctx_encoder.state_dict(),
                             regressor=unwrapped.regressor.state_dict(),model_optimizer=optimizer.state_dict(),
                             wandb_run_id=logger.run.id,best_val_mse=best_mse,
                             history=history,best_checkpoint=best_checkpoint)
                write_checkpoint(path,saved)
                logger.log({f'validation/{k}':v for k,v in validation.items()},step)
                logger.flush()
                (run/'result.json').write_text(json.dumps({'history':history,'best_checkpoint':best_checkpoint},indent=2))
                print(run,metrics,flush=True)
            save_training(run, config, bound, accelerator, [train_loader, valid_loader], history, step)
    finally:
        if logger is not None:
            logger.close()
        accelerator.end_training()
