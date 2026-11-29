"""Epoch-boundary recovery shared by the training entry points.

A run saves ``state_epoch_<N>/`` after every epoch: the Accelerate state
(models, optimizers, schedulers, gradient scaler and accumulation step), every
process's Python, NumPy, Torch and CUDA random states, each DataLoader's
generator state and iteration count, the model configuration and
``training.json`` (history, optimizer step, world size and the settings that
must not change). Resuming restores all of it, so the following epochs equal
those of an uninterrupted run.

A resumed run is a new run directory that continues the state of another
run, which stays untouched (see
:func:`physicalworld.runtime.checkpoints.open_run`). A trainer checks a resume
with :func:`check_resume` before it creates a run directory or a logger, and
restores the state with :func:`restore_training` once its model, optimizers
and DataLoaders are prepared.
"""
import json
import random
from pathlib import Path

import numpy as np

from omegaconf import OmegaConf
import torch

from physicalworld.runtime.checkpoints import saved_epoch
from physicalworld.runtime.paths import repo_path


# Settings that may change on resume: the DINOv2 weights file (the encoder weights are part of the saved state),
# the logging, the starting point and, unless the trainer's schedule spans the run, the epoch limit.
FREE = ('dino_weights',)
FREE_TRAINING = ('logging', 'init_from', 'resume_from', 'epochs')


def validate_mode(config):
    """Check the starting point of a run.

    Raises:
        ValueError: Both ``training.init_from`` and ``training.resume_from``
            are given, or ``resume_from`` is not a complete ``state_epoch_<N>``
            directory.
    """
    settings = config.training
    if settings.init_from and settings.resume_from:
        raise ValueError('init_from and resume_from are mutually exclusive')
    if settings.resume_from and not (repo_path(settings.resume_from) / 'training.json').is_file():
        raise ValueError('resume_from requires a complete state_epoch_N directory; use init_from for weight-only checkpoints')


def model_config(config):
    """Return the model configuration of a run: the composed one, or that of the state being resumed."""
    validate_mode(config)
    if config.training.resume_from:
        return OmegaConf.load(repo_path(config.training.resume_from) / 'model_config.yaml')
    return OmegaConf.create(OmegaConf.to_container(config.model_cfg, resolve=True))


def _signature(config, fixed_epochs):
    """The composed configuration without the settings that may change on resume."""
    values = OmegaConf.to_container(config, resolve=True)
    for key in FREE:
        values.pop(key, None)
    for key in FREE_TRAINING:
        if key != 'epochs' or not fixed_epochs:
            del values['training'][key]
    return values


def _differences(saved, current, prefix=''):
    """Dotted keys whose values differ between two nested dictionaries."""
    if not (isinstance(saved, dict) and isinstance(current, dict)):
        return [] if saved == current else [prefix]
    keys = sorted(set(saved) | set(current))
    return [key for name in keys for key in _differences(saved.get(name), current.get(name),
                                                          f'{prefix}.{name}' if prefix else name)]


def check_resume(config, num_processes, *, fixed_epochs=False):
    """Check that ``training.resume_from`` can be continued with this configuration.

    Call it before anything is written, so that a rejected resume leaves the
    run directory and its W&B run untouched. A new run is checked for its
    epoch limit only.

    Args:
        config: Composed training configuration.
        num_processes: Processes of this run.
        fixed_epochs: Whether the trainer's learning-rate schedule spans
            ``training.epochs``, so that the epoch limit must not change.

    Returns:
        ``None`` for a new run; otherwise the ``training.json`` record of the
        resumed state (``history``, ``step``, ``world_size`` and
        ``settings``) with the resumed ``run`` directory and ``epoch``.

    Raises:
        ValueError: ``resume_from`` is not a ``state_epoch_<N>`` directory of a
            run, the settings or the number of processes differ from those of
            the resumed run, or the epoch limit does not exceed the completed
            epochs.
    """
    validate_mode(config)
    if not config.training.resume_from:
        _check_epoch_limit(config, 0)
        return None
    state = repo_path(config.training.resume_from).resolve()
    epoch = saved_epoch(state.name)
    if epoch is None or not state.name.startswith('state_epoch_') or not (state.parent / 'resolved.yaml').is_file():
        raise ValueError(f'{config.training.resume_from} is not a state_epoch_<N> directory of a run directory')
    record = json.loads((state / 'training.json').read_text())
    if record['world_size'] != num_processes:
        raise ValueError(f'Resuming requires the same number of processes ({record["world_size"]}), '
                         f'not {num_processes}')
    changed = _differences(record['settings'], _signature(config, fixed_epochs))
    if changed == ['training.epochs']:
        raise ValueError('The learning-rate schedule spans training.epochs, so the epoch limit cannot change '
                         'on resume: the earlier epochs would have used a different schedule')
    if changed:
        free = 'the logging' if fixed_epochs else 'the epoch limit and the logging'
        raise ValueError(f'Resuming requires the same settings; these differ: {", ".join(changed)} '
                         f'(only {free} may change)')
    _check_epoch_limit(config, record['history'][-1]['epoch'])
    return dict(record, run=state.parent, epoch=epoch)


def _check_epoch_limit(config, completed):
    """Require an epoch limit above the completed epochs; a reduced run always trains one more epoch."""
    if not config.inspection and config.training.epochs <= completed:
        raise ValueError(f'The epoch limit ({config.training.epochs}) must exceed the completed epochs ({completed})')


def restore_training(config, accelerator, loaders, record):
    """Restore the state of ``training.resume_from`` checked by :func:`check_resume`.

    The random states come from this module's ``loaders_<process>.pt``, not
    from Accelerate: Accelerate 0.26 cannot read its own
    ``random_states_<process>.pkl`` under torch 2.8 (``weights_only`` loading)
    and silently skips them.

    Args:
        config: Composed training configuration.
        accelerator: The run's Accelerator, after ``prepare``.
        loaders: The prepared training and validation DataLoaders.
        record: The record returned by :func:`check_resume`; ``None`` starts
            a new run.

    Returns:
        The history of the completed epochs and the optimizer step reached.
    """
    if record is None:
        return [], 0
    path = repo_path(config.training.resume_from)
    accelerator.load_state(str(path))
    state = torch.load(path/f'loaders_{accelerator.process_index}.pt', map_location='cpu', weights_only=False)
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])
    accelerator.step = state['accelerator_step']
    for loader, saved in zip(loaders, state['loaders']):
        if saved['generator'] is not None:
            loader.generator.set_state(saved['generator'])
        if hasattr(loader, 'iteration'):
            loader.iteration = saved['iteration']
    return record['history'], record['step']


def save_training(run, config, bound, accelerator, loaders, history, step, *, fixed_epochs=False):
    """Save the state after the last epoch of ``history`` to ``run/state_epoch_<N>/``.

    Every process takes part; ``training.json``, which marks the state as
    complete, is written last.

    Args:
        run: Run directory.
        config: Composed training configuration.
        bound: Model configuration of the run.
        accelerator: The run's Accelerator.
        loaders: The prepared training and validation DataLoaders.
        history: Records of the completed epochs.
        step: Optimizer step reached.
        fixed_epochs: As in :func:`check_resume`.
    """
    path = Path(run)/f"state_epoch_{history[-1]['epoch']}"
    accelerator.save_state(str(path), safe_serialization=False)
    states = [dict(generator=loader.generator.get_state() if loader.generator is not None else None,
                   iteration=getattr(loader, 'iteration', 0)) for loader in loaders]
    state = dict(loaders=states, python=random.getstate(), numpy=np.random.get_state(),
                 torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 accelerator_step=accelerator.step)
    torch.save(state, path/f'loaders_{accelerator.process_index}.pt')
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        OmegaConf.save(bound, path/'model_config.yaml', resolve=True)
        record = dict(history=history, step=step, world_size=accelerator.num_processes,
                      settings=_signature(config, fixed_epochs))
        (path/'training.json').write_text(json.dumps(record, indent=2)+'\n')
    accelerator.wait_for_everyone()
