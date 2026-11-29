"""Reacher IC3 extrapolation with bound targets and training-owned statistics.

The models, their segmentation network, the training collection, the frameskip,
the image size, the Context clip length, the observed frames before a rollout
and the seed come from each method's evaluation configuration
(``configs/entry/test/reacher/<method>.yaml``).
"""
import functools
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from physicalworld.datasets.context import clip_steps
from physicalworld.datasets.reacher import ReacherEpisodes, read_reacher_context, reacher_normalization, reacher_physics_labels
from physicalworld.datasets.physics import physics_observation
from physicalworld.env.registry import load_collection
from physicalworld.evaluation.tasks.reacher import ReacherNonplanningTask
from physicalworld.runtime.checkpoints import load_world_model
from physicalworld.runtime.configuration import compose
from physicalworld.runtime.paths import repo_path


@functools.cache
def experiment(method='vanilla'):
    """The composed evaluation configuration of a Reacher method."""
    return compose(f'entry/test/reacher/{method}')


@functools.cache
def geometry():
    """Frameskip, image size and Context clip steps of the released Reacher models."""
    config = experiment()
    bound = OmegaConf.load(config.checkpoint.config)
    return bound.frameskip, bound.img_size, clip_steps(config.context.frames, config.frameskip)


def load_method(method, device='cuda'):
    config = experiment(method)
    checkpoint = config.checkpoint
    model, _, _ = load_world_model(checkpoint.model, checkpoint.config, config.dino_weights, device=device,
                                   load_decoder=True)
    return model.float().eval().requires_grad_(False)


def training_normalization(config):
    training = load_collection('reacher', experiment().collection)
    stats = reacher_normalization(training)
    _, mean, std, _ = reacher_physics_labels(training)
    return {**stats, 'physics_mean':mean, 'physics_std':std}


def bound_sample(target, init_context):
    frames = torch.tensor(target['sampled_rows'], dtype=torch.long)
    stride = int(frames[1]-frames[0])
    actions = torch.arange((len(frames)-1)*stride).reshape(-1, stride)+int(frames[0])
    indices = torch.arange(init_context, len(frames))
    return {'protocol':'open_loop', 'episode_id':target['source_episode'],
            'observation_frames':frames, 'action_frames':actions, 'action_valid':torch.ones_like(actions,dtype=torch.bool),
            'initial_indices':torch.arange(init_context), 'target_indices':indices, 'target_frames':frames[indices],
            'adaptive_history':False, 'target':target}


def evaluation_task(collection, normalization):
    """The Reacher next-frame and rollout evaluation task of the released models."""
    frameskip, image_size, _ = geometry()
    return ReacherNonplanningTask(collection, normalization, image_size, frameskip, experiment().nonplanning)


def read_input(config, target, normalization, method, *, task=None):
    collection = ReacherEpisodes(config['collection']) if task is None else task.collection
    task = evaluation_task(collection, normalization) if task is None else task
    data = task.read(bound_sample(target, experiment().nonplanning.rollout_initial_frames.open_loop))
    episode = target['source_episode']
    if method == 'privileged_physics':
        physical = collection.episode_physics(episode)
        raw = torch.tensor([physical[k] for k in ('joint1_damping','joint2_damping')])
        physics = (raw-normalization['physics_mean'])/normalization['physics_std']
        data['observation'] = physics_observation(data['observation'], physics)
    elif method == 'physical_world':
        assignments = json.loads(Path(config['context_reference']).read_text())['assignments']
        row = assignments[str(episode)]
        donor = {'donor':row['source_episode'], 'start':row['start']}
        frameskip, image_size, clip = geometry()
        context = read_reacher_context(collection, donor, clip, frameskip, image_size, normalization)
        data['observation'].update(context)
        data['condition'] = donor
    return data


@torch.inference_mode()
def evaluate_bin(config, method, bin_id, output, *, limit=None, normalization=None, target_indices=None):
    from tools.analysis.artifacts import create_output
    from physicalworld.evaluation.image_metrics import LPIPS
    from physicalworld.evaluation.segmentation import load_segmentation_model
    from physicalworld.evaluation.nonplanning import score_batch, summarize
    from physicalworld.evaluation.evaluation_viz import save_sample_grid
    output = create_output(output, config)
    collection = ReacherEpisodes(config['collection'])
    stats = training_normalization(config) if normalization is None else normalization
    task = evaluation_task(collection, stats)
    model = load_method(method)
    settings = experiment(method).nonplanning
    segmenter, _ = load_segmentation_model(repo_path(settings.segmentation_checkpoint), 'cuda')
    lpips = LPIPS(net_type=settings.lpips.net_type, version=settings.lpips.version).cuda().eval().requires_grad_(False)
    targets = config['targets'][str(bin_id)]
    indices = list(range(len(targets))) if target_indices is None else target_indices
    records, counts = [], []
    for index in indices[:limit]:
        target = targets[index]
        data = read_input(config, target, stats, method, task=task)
        values, count, images = score_batch(model, task, [data], lpips, segmenter)
        records.append(dict(source_episode=target['source_episode'], horizon=len(target['sampled_rows']) - 1,
                            sampled_rows=target['sampled_rows'], **values))
        counts.append(count)
        if len(records) <= 4:
            save_sample_grid(output/f'target_{index:03d}.png', **images)
            torch.save(images, output/f'target_{index:03d}_images.pt')
        print(method, 'bin', bin_id, 'target', index, 'PSNR', values['img_psnr_pred'], 'IoU', values['segm_iou_overall_pred'], flush=True)
    metadata = {'method':method, 'bin':bin_id, 'epoch':config['methods'][method]['epoch'], 'inspection':limit is not None or target_indices is not None,
                'asset_binding':dict(OmegaConf.to_container(experiment(method).checkpoint),
                                     segmentation=settings.segmentation_checkpoint), 'seed':experiment().eval_seed,
                'normalization':{k:v.tolist() if isinstance(v,torch.Tensor) else v for k,v in stats.items()}}
    summary = summarize(task, 'open_loop', records, counts, metadata, model.num_hist)
    (output/'0_result_rollout.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary



def summarize_bins(config, results):
    import numpy as np
    rows = []
    for method, asset in config['methods'].items():
        for bin_id, bounds in enumerate(config['bins']):
            path = Path(results)/method/f'bin_{bin_id:02d}'/'0_result_rollout.json'
            result = json.loads(path.read_text())
            records = result['per_episode']
            row = {'method':method, 'bin':bin_id, 'lower':bounds[0], 'upper':bounds[1],
                   'center':sum(bounds)/2, 'count':len(records), 'in_domain':bin_id in config['id_bins'],
                   'source':str(path), 'inspection':result.get('inspection', False)}
            # IoU is the arm foreground IoU, matching the paper's Reacher tables.
            for name,key,scale in [('psnr','img_psnr_pred',1), ('iou_percent','segm_iou_overall_pred',100)]:
                values = np.asarray([r[key] for r in records])*scale
                row[name] = float(values.mean())
                row[name+'_sem'] = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
            rows.append(row)
    return rows


def plot_qualitative(privileged_physics, context):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    sequences = [('DINO-WM + Privileged Physics', torch.cat((privileged_physics['initial'],privileged_physics['predicted']),1)[0]),
                 ('DINO-WM + PhysiCal (Ours)', torch.cat((context['initial'],context['predicted']),1)[0]),
                 ('GT', torch.cat((context['initial'],context['target']),1)[0])]
    fig, axes = plt.subplots(9, 7, figsize=(12, 16), gridspec_kw={'wspace':.02,'hspace':.22})
    for method,(label,images) in enumerate(sequences):
        for time in range(21):
            ax = axes[method*3+time//7,time%7]
            ax.axis('off')
            if time < len(images):
                artist = ax.imshow(((images[time]+1)/2).clamp(0,1).permute(1,2,0), interpolation='none')
                border = FancyBboxPatch((-.5,-.5),224,224,boxstyle='round,pad=0,rounding_size=4',
                                        facecolor='none',edgecolor='#D2D2D2',linewidth=.8,clip_on=False)
                ax.add_patch(border)
                artist.set_clip_path(border)
                ax.set_title(f't = {time}', fontsize=10, fontfamily='serif')
        axes[method*3+1,0].text(-.15,.5,label.replace(' +','\n+'),rotation=90,ha='right',va='center',
                                    transform=axes[method*3+1,0].transAxes,fontsize=13,fontfamily='serif')
    fig.subplots_adjust(left=.12,right=.99,top=.98,bottom=.02)
    return fig

def main():
    import argparse
    from tools.analysis.artifacts import create_output
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/analysis/reacher_extrapolation.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', choices=['vanilla','privileged_physics','physical_world'])
    parser.add_argument('--bins', nargs='+', type=int, default=list(range(6)))
    parser.add_argument('--limit', type=int, help='Mark a bounded inspection; omit for the complete bound targets')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--results', type=Path, help='Evaluation directory to summarize (required with --summarize)')
    parser.add_argument('--qualitative', nargs=2, type=Path, metavar=('PRIVILEGED_PHYSICS_IMAGES','CONTEXT_IMAGES'))
    args = parser.parse_args()
    if args.summarize and args.results is None:
        parser.error('--summarize requires --results')
    if not args.summarize and not torch.cuda.is_available():
        raise RuntimeError('Extrapolation evaluation requires a CUDA GPU')
    config = json.loads(args.config.read_text())
    output = create_output(args.output, config)
    if args.summarize:
        rows = summarize_bins(config, args.results)
        (output/'bin_summary.json').write_text(json.dumps(rows, indent=2)+'\n')
        if args.qualitative:
            images = [torch.load(p,map_location='cpu',weights_only=True) for p in args.qualitative]
            plot_qualitative(*images).savefig(output/'qualitative.pdf')
        return
    torch.manual_seed(experiment().eval_seed)
    stats = training_normalization(config)
    for method in args.methods or config['methods']:
        for bin_id in args.bins:
            evaluate_bin(config, method, bin_id, output/method/f'bin_{bin_id:02d}', limit=args.limit, normalization=stats)


if __name__ == '__main__':
    main()
