"""Latency of PushT inference and planning with fixed conditions, for the released models.

The models, the collection, its normalization, the frameskip, the Context clip
length, the plan seed and the CEM settings and cost weights come from each
method's evaluation configuration (``configs/entry/test/pusht/<method>.yaml``); the JSON
configuration holds only the timing settings and the timed inputs.
"""
import functools
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from physicalworld.runtime.checkpoints import load_world_model
from physicalworld.runtime.configuration import compose
from physicalworld.runtime.paths import repo_path
from physicalworld.datasets.common import _read_window, normalize
from physicalworld.datasets.context import clip_steps
from physicalworld.datasets.pusht import pusht_physics_targets, read_pusht_context
from physicalworld.datasets.physics import physics_observation
from physicalworld.datasets.pusht import pusht_normalization, pusht_observation
from physicalworld.env.registry import load_collection
from physicalworld.models.visual_world_model import VWorldModel


@functools.cache
def experiment(method):
    """The composed evaluation configuration of a PushT method."""
    return compose(f'entry/test/pusht/{method}')


def load_method(method, device='cuda', *, load_decoder=False):
    config = experiment(method)
    checkpoint = config.checkpoint
    model, _, _ = load_world_model(checkpoint.model, checkpoint.config, config.dino_weights, device=device,
                                   load_decoder=load_decoder)
    return model.float().eval().requires_grad_(False)


def load_method_estimator(method, device='cuda'):
    """Frozen Estimated Physics regressor; PushT outputs are already Privileged Physics inputs."""
    path = experiment(method).checkpoint.estimator
    if path is None:
        return None
    from physicalworld.models.estimator.estimator import load_physics_estimator
    estimator, payload = load_physics_estimator(path, device)
    if payload['physics']['mean'] != [0., 0.] or payload['physics']['std'] != [1., 1.]:
        raise ValueError(f"{path}: expected unscaled PushT physics outputs")
    return estimator.float()


def inputs_of(method):
    """The collection, normalization, model configuration and Context clip steps of a method's configuration."""
    config = experiment(method)
    collection = load_collection('pusht', config.collection)
    bound = OmegaConf.load(repo_path(config.checkpoint.config))
    clip = clip_steps(config.context.frames, config.frameskip)
    return collection, pusht_normalization(collection), bound, clip


def attach_estimate(estimator, obs, *observations):
    """Estimate physics once from the context clip and append it to every observation."""
    physics = estimator({k:v for k,v in obs.items() if k.startswith('ctx_')})[:, None]
    return [physics_observation({k:v for k,v in o.items() if not k.startswith('ctx_')}, physics)
            for o in (obs, *observations)]


def input_samples(config, method, *, teacher=False, device='cuda', limit=None):
    """Timed inputs: the model's history (teacher forcing) or a rollout's observed frames, and the actions after them."""
    collection, stats, bound, clip = inputs_of(method)
    frameskip, image_size = bound.frameskip, bound.img_size
    history = bound.num_hist if teacher else experiment(method).nonplanning.rollout_initial_frames.open_loop
    horizon = max(config['horizons'])
    samples = []
    for row in config['samples'][:limit]:
        episode = row['source_episode']
        path, _, begin, end = collection.episode_info(episode)
        start = begin + row['current_row'] - (history-1)*frameskip
        data = collection.group(path)['data']
        window = _read_window(data, start, history, frameskip, stats['action_mean'], stats['action_std'], episode_stop=end)
        obs, _ = pusht_observation(window['rgb'], window['state'], image_size, stats)
        actions = torch.from_numpy(data['action'][start:start+(history-1+horizon)*frameskip]).float()
        actions = normalize(actions, stats['action_mean'], stats['action_std']).reshape(history-1+horizon, -1)
        if method == 'privileged_physics':
            obs = physics_observation(obs, pusht_physics_targets(collection, [episode])[0])
        if method in ('physical_world', 'prefix_context', 'estimated_physics'):
            obs.update(read_pusht_context(collection, {'donor':row['context_source_episode'], 'start':row['context_start']},
                                          clip, frameskip, image_size, stats))
        samples.append(({k:v[None].to(device) for k,v in obs.items()}, actions[None].to(device)))
    return samples


@torch.inference_mode()
def prepare_condition(model, obs, *, joint_prefix=False, estimator=None):
    if estimator is not None:
        obs, = attach_estimate(estimator, obs)
    if joint_prefix:
        keys = ['visual'] + (['proprio'] if model.proprio_encoder is not None else [])
        frames = obs['ctx_visual'].shape[1]
        encoded = model.encode_obs({k:torch.cat((obs['ctx_'+k], obs[k]), dim=1) for k in keys})
        main = {k:v[:, frames:] for k,v in encoded.items()}
        donor = {k:v[:, :frames] for k,v in encoded.items()}
        condition = VWorldModel.encode_precomputed_obs(model, donor, obs['ctx_act'])
    else:
        condition = model._rollout_condition(obs)
        main = model.encode_obs(obs)
    return {'z_obs':main, 'ctx_emb':condition}


@torch.inference_mode()
def rollout_final(model, prepared, actions):
    observation, condition = prepared['z_obs'], prepared['ctx_emb']
    initial = observation['visual'].shape[1]
    if model.condition_dim:
        z = model.encode_precomputed_obs(observation, actions[:, :initial], condition)
    else:
        z = model.encode_precomputed_obs(observation, actions[:, :initial])
    for step in range(initial, actions.shape[1]):
        predicted = model._rollout_prediction(z[:, -model.num_hist:], condition).clone()
        model.replace_actions_from_z(predicted, actions[:, step:step+1])
        keep = model.num_hist - 1
        z = torch.cat((z[:, -keep:] if keep else z[:, :0], predicted), dim=1)
    final = model._rollout_prediction(z[:, -model.num_hist:], condition)
    return model.separate_emb(final)[0]


def total_rollout(model, sample, horizon, *, joint_prefix=False, estimator=None):
    obs, actions = sample
    count = obs['visual'].shape[1] - 1 + horizon
    prepared = prepare_condition(model, obs, joint_prefix=joint_prefix, estimator=estimator)
    return rollout_final(model, prepared, actions[:, :count])


def cached_step(model, prepared, actions):
    count = prepared['z_obs']['visual'].shape[1]
    final = rollout_final(model, prepared, actions[:, :count])
    updated = {k:torch.cat((v[:, 1:], final[k]), dim=1) for k,v in prepared['z_obs'].items()}
    return {'z_obs':updated, 'ctx_emb':prepared['ctx_emb']}


def measure(operation, samples, warmup=20, repeats=100):
    import time
    import numpy as np
    for index in range(warmup):
        operation(samples[index % len(samples)])
    raw = []
    for index in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        operation(samples[index % len(samples)])
        torch.cuda.synchronize()
        raw.append((time.perf_counter()-start)*1000)
    return {'raw_ms':raw, 'mean_ms':float(np.mean(raw)), 'median_ms':float(np.median(raw)),
            'p90_ms':float(np.percentile(raw, 90)), 'warmup':warmup, 'repeats':repeats}


def benchmark_inference(model, samples, teacher, config, method, *, warmup=None, repeats=None, estimator=None):
    settings = {'warmup':config['warmup'] if warmup is None else warmup,
                'repeats':config['repeats'] if repeats is None else repeats}
    options = {'joint_prefix':method == 'prefix_context', 'estimator':estimator}
    # Estimated Physics observations need the estimate, so their encoding is timed within initialization.
    operations = {} if estimator is not None else {'initial_observation':lambda s:model.encode_obs(s[0])}
    operations['initialization'] = lambda s:prepare_condition(model, s[0], **options)
    if hasattr(model, 'encode_context'):
        operations['condition'] = lambda s:model.encode_context(s[0])
    if estimator is not None:
        operations['condition'] = lambda s:estimator({k:v for k,v in s[0].items() if k.startswith('ctx_')})
    result = {name:measure(operation, samples, **settings) for name,operation in operations.items()}
    prepared = [(prepare_condition(model, obs, **options), actions) for obs,actions in samples]
    result['cached_step'] = measure(lambda s:cached_step(model, *s), prepared, **settings)
    result['teacher_fresh'] = measure(lambda s:total_rollout(model, s, 1, **options), teacher, **settings)
    for horizon in config['horizons']:
        result[f'total_h{horizon}'] = measure(lambda s:total_rollout(model, s, horizon, **options), samples, **settings)
    return result


def runtime_metadata():
    return {'gpu':torch.cuda.get_device_name(), 'torch':str(torch.__version__), 'cuda':torch.version.cuda,
            'dtype':'float32', 'batch_size':1, 'threads':torch.get_num_threads(),
            'matmul_tf32':torch.backends.cuda.matmul.allow_tf32, 'cudnn_tf32':torch.backends.cudnn.allow_tf32,
            'timing':'synchronized wall clock; GPU-resident inputs; decoder excluded',
            'paper_table_statistic':'mean', 'paper_figure_statistic':'median'}



def planning_inputs(config, method, target_manifest, context_manifest, device='cuda'):
    from physicalworld.planning.tasks.pusht import PushTPlanningTask
    collection, stats, bound, _ = inputs_of(method)
    frameskip, image_size = bound.frameskip, bound.img_size
    target = json.loads(Path(target_manifest).read_text())['targets'][0]
    task = PushTPlanningTask(collection, stats, image_size, frameskip, experiment(method).planning.task)
    episode = task.start(target)
    current, goal = episode.initial, episode.goal
    if method == 'privileged_physics':
        physics = pusht_physics_targets(collection, [target['source_episode']])[0]
        current, goal = physics_observation(current, physics), physics_observation(goal, physics)
    if method in ('physical_world', 'prefix_context', 'estimated_physics'):
        record = context_manifest['protocols']['planning'][0]
        geometry = context_manifest['geometry']
        current.update(read_pusht_context(collection, record, clip_steps(geometry['frames'], geometry['frameskip']),
                                         geometry['frameskip'], image_size, stats))
    return {'current':{k:v[None].to(device) for k,v in current.items()},
            'goal':{k:v[None].to(device) for k,v in goal.items()}, 'converter':task.converter,
            'anchor':torch.as_tensor(episode.state[None, :2], device=device), 'identity':target,
            'proposal_dim':task.proposal_dim}


def search_settings(method, inputs):
    """The planning seed, the CEM settings and the cost weight of a method's evaluation configuration."""
    planning = experiment(method).planning
    search = planning.search
    cem = dict(horizon=search.horizon_tokens, action_dim=inputs['proposal_dim'], num_samples=search.num_samples,
               topk=search.topk, opt_steps=search.opt_steps, var_scale=search.var_scale)
    return dict(seed=planning.seed, cem=cem, alpha=search.alpha)


@torch.inference_mode()
def planning_solve(model, inputs, config, method, *, cem=None, estimator=None):
    from physicalworld.planning.cem import cem_plan
    from physicalworld.planning.candidates import latent_goal_cost
    settings = config['planning']
    search = search_settings(method, inputs)
    current, goal = inputs['current'], inputs['goal']
    if estimator is not None:
        current, goal = attach_estimate(estimator, current, goal)
    prepared = prepare_condition(model, current, joint_prefix=method == 'prefix_context')
    goal = model.encode_obs(goal)
    def score(proposals):
        execution = inputs['converter'].proposal_to_execution(proposals, inputs['anchor'])
        costs = []
        for actions in execution.split(settings['chunk_size']):
            count = actions.shape[0]
            expanded = {'z_obs':{k:v.expand(count, *v.shape[1:]) for k,v in prepared['z_obs'].items()},
                        'ctx_emb':None if prepared['ctx_emb'] is None else prepared['ctx_emb'].expand(count, *prepared['ctx_emb'].shape[1:])}
            final = rollout_final(model, expanded, actions)
            costs.append(latent_goal_cost(final, goal, search['alpha'])['total'])
        return torch.cat(costs)
    return cem_plan(score, **(search['cem'] if cem is None else cem),
                    device=inputs['anchor'].device, generator=torch.Generator().manual_seed(search['seed']))


def benchmark_planning(model, inputs, config, method, *, warmup=None, repeats=None, cem=None, estimator=None):
    setting = config['planning']
    search = search_settings(method, inputs)
    result = measure(lambda _:planning_solve(model, inputs, config, method, cem=cem, estimator=estimator), [inputs],
                     setting['warmup'] if warmup is None else warmup,
                     setting['repeats'] if repeats is None else repeats)
    return {'solve':result, 'selection':'mean', 'target':inputs['identity'],
            'included':['fresh condition/current/goal encoding', 'CEM candidate scoring'],
            'excluded':['model/data loading', 'replay and target preparation', 'planner construction',
                        'simulator execution', 'decoder', 'file writes'],
            'alpha':search['alpha'], 'seed':search['seed'],
            'cem':search['cem'] if cem is None else cem}

def main():
    import argparse
    from tools.analysis.artifacts import create_output
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analysis/inference_efficiency.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--planning', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU benchmark requires a CUDA GPU')
    config = json.loads(args.config.read_text())
    output = create_output(args.output, config)
    torch.set_num_threads(config['threads'])
    torch.backends.cuda.matmul.allow_tf32 = config['tf32']
    torch.backends.cudnn.allow_tf32 = config['tf32']
    torch.backends.cudnn.benchmark = False
    if args.planning:
        from physicalworld.evaluation.targets import generate_targets, manifest_text
        from physicalworld.evaluation.contexts import evaluation_geometry, resolve_contexts
        protocol = experiment('vanilla')
        collection = load_collection('pusht', protocol.collection)
        sampling = OmegaConf.to_container(protocol.sampling, resolve=True)
        targets = generate_targets(collection, 'pusht', 'planning', sampling['target']['planning'],
                                   num_targets=1, seed=protocol.target_seed)
        contexts = resolve_contexts(collection, targets, evaluation_geometry(protocol), 'planning', None,
                                    protocol.context_seed, protocol.collection, None)
        target_path = output/'target_manifest.json'
        target_path.write_text(manifest_text(targets))
        (output/'context_manifest.json').write_text(manifest_text(contexts))
    for method in args.methods or config['methods']:
        model = load_method(method)
        estimator = load_method_estimator(method)
        if args.planning:
            inputs = planning_inputs(config, method, target_path, contexts)
            result = benchmark_planning(model, inputs, config, method, estimator=estimator)
        else:
            samples = input_samples(config, method)
            teacher = input_samples(config, method, teacher=True)
            result = benchmark_inference(model, samples, teacher, config, method, estimator=estimator)
        (output/f'{method}.json').write_text(json.dumps({'method':method, 'latency':result,
            'environment':runtime_metadata(),
            'asset_binding':OmegaConf.to_container(experiment(method).checkpoint)}, indent=2)+'\n')
        del model, estimator


if __name__ == '__main__':
    main()
