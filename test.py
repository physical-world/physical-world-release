"""Evaluate a trained model from a Hydra configuration.

Usage::

    python test.py <config name> workflow=<nonplanning|planning> [overrides ...]

``<config name>`` is an evaluation configuration ``configs/entry/test/<config
name>.yaml``, one per released model and named like its training
configuration, for example ``reacher/physical_world`` or ``pusht/lewm``;
``<environment>/estimated_physics`` evaluates the Privileged Physics model with
physics estimated from Context clips. The configuration's ``checkpoint``
section names the model, and its model configuration decides how it is loaded
and conditioned. The composed ``sampling``, ``nonplanning`` and ``planning``
sections (``configs/evaluation/common.yaml`` and ``configs/evaluation/<environment>.yaml``)
define the targets, the next-frame and rollout protocols and the search; the
evaluation options and their defaults are in ``configs/test.yaml``.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from physicalworld.evaluation.contexts import prepare_contexts
from physicalworld.evaluation.targets import check_target_geometry, prepare_targets
from physicalworld.datasets.physics import privileged_physics
from physicalworld.env.registry import get_env, load_collection
from physicalworld.evaluation.conditions import estimated_physics, fixed_contexts, save_conditions
from physicalworld.evaluation.task import PROTOCOLS
from physicalworld.models.construction import CONTEXT_METHODS
from physicalworld.models.lewm.construction import LEWM_METHODS
from physicalworld.runtime.checkpoints import load_world_model
from physicalworld.runtime.paths import ROOT, repo_path

WORKFLOWS = ('nonplanning', 'planning')


def load_model(config, bound, workflow, device):
    """Load the model of a configuration in eval mode.

    Args:
        config: Composed configuration; reads the ``checkpoint`` section and,
            for DINO-WM models, ``dino_weights``.
        bound: The model configuration (``checkpoint.config``).
        workflow: ``nonplanning`` loads the decoder of DINO-WM models; LeWM
            models always load theirs.
        device: Device of the model.

    Returns:
        The model.

    Raises:
        ValueError: A LeWM decoder was trained on another LeWM.
    """
    checkpoint = config.checkpoint
    if bound.method in LEWM_METHODS:
        from physicalworld.models.lewm.checkpoint import load_jepa
        from physicalworld.models.lewm.decoder import load_decoder
        from physicalworld.models.lewm.world_model import LeWorldModel
        jepa, _, digest = load_jepa(checkpoint.model, bound, device)
        decoder, payload = load_decoder(checkpoint.decoder, device)
        if payload['frozen_model_digest'] != digest:
            raise ValueError(f'{checkpoint.decoder} decodes another LeWM than {checkpoint.model}; give the decoder '
                             'trained on this model (checkpoint.decoder=<decoder run>/model_<epoch>.pth)')
        return LeWorldModel(jepa, decoder, bound.num_hist, bound.num_pred).eval().requires_grad_(False)
    model, _, _ = load_world_model(checkpoint.model, bound, config.dino_weights,
                                   device=device, load_decoder=workflow == 'nonplanning')
    return model.eval().requires_grad_(False)


def target_shard(text):
    """Parse ``i/n`` into ``(i, n)``; ``None`` plans every target."""
    if text is None:
        return None
    index, count = (int(value) for value in str(text).split('/'))
    if not 0 <= index < count:
        raise ValueError('target_shard must be i/n with 0 <= i < n')
    return index, count


@hydra.main(version_base='1.3', config_path='configs', config_name=None)
def main(config):
    """Run one evaluation workflow and write its results below ``logs/test/``.

    Args:
        config: Composed configuration of the model and the evaluation options.

    Raises:
        ValueError: The workflow is unknown, the model belongs to another
            environment, ``context_frames`` is given for a model that takes
            only fixed-length clips, or a LeWM decoder or a physics estimator
            does not belong to the model.
    """
    if config.workflow not in WORKFLOWS:
        raise ValueError(f'Give workflow={" or workflow=".join(WORKFLOWS)}, not {config.workflow!r}')
    name = HydraConfig.get().job.config_name.removeprefix('entry/test/')
    environment, method = name.split('/')
    estimated = config.checkpoint.estimator is not None
    bound = OmegaConf.load(repo_path(config.checkpoint.config))
    if bound.environment != environment:
        raise ValueError(f'{config.checkpoint.config} is a {bound.environment} model, not a {environment} one')
    if estimated and bound.method != 'privileged_physics':
        raise ValueError(f'checkpoint.estimator conditions a Privileged Physics model, not a {bound.method} one')
    context = bound.context if bound.method in CONTEXT_METHODS else None
    if config.context_frames is not None and (context is None or context.min_frames is None):
        raise ValueError('context_frames applies only to variable-length Context models')
    spec = get_env(environment)
    run = ROOT / 'logs' / 'test' / environment / method / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(config, run / 'config.yaml', resolve=True)

    # Targets and, for Context and estimated physics, the clip assigned to each target.
    collection = load_collection(environment, config.collection)
    target_path, targets, _ = prepare_targets(config, collection, environment, config.workflow, run)
    model = load_model(config, bound, config.workflow, config.device)
    frameskip = bound.frameskip
    # Building the model draws random initial weights, so the evaluation is seeded after it.
    torch.manual_seed(config.eval_seed)
    np.random.seed(config.eval_seed)
    check_target_geometry(targets, frameskip)
    assignments = None
    if context is not None or estimated:
        _, assignments = prepare_contexts(config, collection, targets, config.workflow, run)

    # Normalization and the physics the model is conditioned on.
    normalization = (torch.load(repo_path(config.normalization_path), map_location='cpu', weights_only=False)
                     if config.normalization_path else spec.normalization(collection))
    physics = names = None
    if bound.method == 'privileged_physics':
        physics, statistics, names = privileged_physics(collection, environment)
        if config.normalization_path and 'physics_mean' in normalization:
            # A model trained on another collection: express the physics in its own training coordinates.
            physics = (physics * statistics['physics_std'] + statistics['physics_mean']
                       - normalization['physics_mean']) / normalization['physics_std']
        else:
            normalization.update(statistics)
    estimates = (estimated_physics(config.checkpoint.estimator, collection, config.collection, normalization,
                                   assignments, config.device, names) if estimated else None)
    contexts = (fixed_contexts(model, bound.img_size, context, frameskip, collection, config.collection,
                               normalization, assignments) if context is not None else None)

    metadata = dict(config=name, environment=environment, method=method,
                    workflow=config.workflow, checkpoint=str(repo_path(config.checkpoint.model).resolve()),
                    manifest=str(repo_path(config.collection.manifest).resolve()), targets=str(target_path.resolve()),
                    inspection=config.inspection, eval_seed=config.eval_seed, plan_seed=config.planning.seed,
                    selected_target_count=len(targets['targets']), job_id=os.environ.get('SLURM_JOB_ID'),
                    array_job_id=os.environ.get('SLURM_ARRAY_JOB_ID'),
                    array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'), torch=str(torch.__version__),
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    device=torch.cuda.get_device_name() if str(config.device).startswith('cuda') else str(config.device),
                    matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    (run / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    OmegaConf.save(bound, run / 'model_config.yaml')
    torch.save(normalization, run / 'normalization.pt')
    print(f'Run directory: {run}', flush=True)

    budget = config.inspection_budget
    if config.workflow == 'nonplanning':
        from physicalworld.evaluation.image_metrics import LPIPS
        from physicalworld.evaluation.nonplanning import export_nonplanning
        from physicalworld.evaluation.segmentation import load_segmentation_model
        settings = config.nonplanning
        task = spec.nonplanning_task(collection, normalization, bound.img_size, frameskip, settings)
        segmentation, _ = load_segmentation_model(repo_path(settings.segmentation_checkpoint), config.device)
        lpips = LPIPS(net_type=settings.lpips.net_type, version=settings.lpips.version)
        lpips = lpips.to(config.device).eval().requires_grad_(False)
        conditions = estimates if estimated else None if physics is None else dict.fromkeys(PROTOCOLS, physics)
        export_nonplanning(model, task, targets, run / 'nonplanning', metadata, lpips, segmentation,
                           batch_size=budget.batch_size if config.inspection else settings.batch_size,
                           max_batches=budget.max_batches if config.inspection else None,
                           num_visualizations=dict.fromkeys(PROTOCOLS, config.num_visualizations),
                           window_frames=bound.window_frames if bound.method == 'long_history' else None,
                           seed=config.eval_seed, physics=conditions, contexts=contexts)
    else:
        from physicalworld.planning.export import export_planning
        task = spec.planning_task(collection, normalization, bound.img_size, frameskip, config.planning.task)
        settings = config.planning.search
        search = dict(rounds=settings.rounds, horizon_tokens=settings.horizon_tokens, action_dim=task.proposal_dim,
                      num_samples=settings.num_samples, topk=settings.topk, opt_steps=settings.opt_steps,
                      var_scale=settings.var_scale, alpha=settings.alpha, chunk_size=settings.chunk_size,
                      check_before_first_round=settings.check_before_first_round, group_by=settings.group_by)
        if config.inspection:
            search.update(OmegaConf.to_container(budget.search))
        export_planning(model, task, targets, run / 'planning', metadata, search, seed=config.planning.seed,
                        num_visualizations=config.num_visualizations, shard=target_shard(config.target_shard),
                        physics=estimates['planning'] if estimated else physics,
                        contexts=None if contexts is None else contexts['planning'], inspection=config.inspection)
    save_conditions(run, contexts, estimates)


if __name__ == '__main__':
    # Hydra expects --config-name; also accept the name as the first positional argument.
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-') and '=' not in sys.argv[1]:
        name = sys.argv[1]
        configs = Path(__file__).resolve().parent / 'configs'
        entry = configs / 'entry'
        if not (entry / 'test' / f'{name}.yaml').is_file() and (entry / 'train' / f'{name}.yaml').is_file():
            raise SystemExit(f'{name} is a training-only configuration; evaluate its runs with the evaluation '
                             'configuration of a model of the same kind and checkpoint.model=, checkpoint.config=')
        sys.argv[1:2] = ['--config-name', f'entry/test/{name}']
    main()
