"""Context clips shared by every environment: donor samplers, the clip dataset wrapper and fixed clips."""
from collections import defaultdict

import numpy as np
import torch


def clip_steps(frames, frameskip):
    """Return the simulator steps spanned by a Context clip of ``frames`` frames, ``frameskip`` steps apart."""
    return frames * frameskip


class ContextSampler:
    """Select another split-local episode with the same physical condition."""

    def __init__(self,manifest,episode_ids,conditions,length,frameskip,fixed_start,min_episode_length,min_frames):
        self.manifest = manifest
        self.episode_ids = list(episode_ids)
        self.length = length
        self.frameskip = frameskip
        self.fixed_start = fixed_start
        # None keeps fixed-length prompts; otherwise each sample draws min_frames..length//frameskip frames.
        self.min_frames = min_frames
        self.conditions = dict(zip(self.episode_ids,map(int,conditions)))
        self.groups = defaultdict(list)
        for episode,condition in self.conditions.items():
            _,_,begin,end = manifest.episode_info(episode)
            if end-begin >= min_episode_length:
                self.groups[condition].append(episode)

    def sample(self,target,rng=None,window=None):
        rng = np.random if rng is None else rng
        candidates = [ep for ep in self.groups[self.conditions[target]] if ep != target]
        if not candidates:
            raise ValueError(f'Episode {target} has no other episode with its physical condition to take a Context clip from')
        donor = candidates[int(rng.randint(len(candidates)))]
        _,_,begin,end = self.manifest.episode_info(donor)
        length = self.length
        if self.min_frames is not None:
            length = self.frameskip*int(rng.randint(self.min_frames,self.length//self.frameskip+1))
        start = self.fixed_start if self.fixed_start is not None else int(rng.randint(max(0,end-begin-length)+1))
        frames = np.minimum(start+np.arange(0,length,self.frameskip),end-begin-1)
        actions = np.minimum(start+np.arange(length),end-begin-1)
        return {'target':target,'donor':donor,'condition':self.conditions[target],
                'start':start,'length':length,'frames':frames,'actions':actions}


class SameEpisodeContexts(ContextSampler):
    """Prompt from a span of the target episode itself that does not overlap the main window.

    Each episode is its own condition, so training never uses physics-group labels.
    """
    def __init__(self,manifest,episode_ids,length,frameskip):
        ids = list(episode_ids)
        super().__init__(manifest,ids,ids,length,frameskip,None,length,None)

    def sample(self,target,rng=None,window=None):
        rng = np.random if rng is None else rng
        if window is None:
            raise ValueError('SameEpisodeContexts needs the main window (start, span)')
        main,span = window
        _,_,begin,end = self.manifest.episode_info(target)
        last = end-begin-self.length
        # Legal context starts: [0, main-length] before the window, [main+span, last] after it.
        before = max(0,main-self.length+1)
        after = max(0,last-(main+span)+1)
        if before+after == 0:
            raise ValueError(f'episode {target} has no context span disjoint from window {window}')
        choice = int(rng.randint(before+after))
        start = choice if choice < before else main+span+choice-before
        return {'target':target,'donor':target,'condition':self.conditions[target],
                'start':start,'length':self.length,'frames':start+np.arange(0,self.length,self.frameskip),
                'actions':start+np.arange(self.length)}


def pad_context(context,frames):
    """Zero-pad every per-frame context tensor to `frames` and mark the real frames in ctx_mask."""
    length = len(context['ctx_act'])
    padded = {key:torch.cat((value,value.new_zeros(frames-length,*value.shape[1:]))) for key,value in context.items()}
    padded['ctx_mask'] = torch.arange(frames, device=context['ctx_act'].device) < length
    return padded


def read_condition_context(manifest,record,length,frameskip,image_size,normalization,raw_condition):
    from physicalworld.datasets.common import preprocess_rgb
    _,_,begin,end = manifest.episode_info(record['donor'])
    frames = np.minimum(record['start']+np.arange(0,length,frameskip),end-begin-1)+begin
    images = preprocess_rgb(manifest.frames['img'].oindex[frames],image_size)
    condition = (raw_condition-normalization['action_mean'])/normalization['action_std']
    return {'ctx_visual':images,'ctx_act':condition.expand(len(frames),-1)}


class ContextDataset(torch.utils.data.Dataset):
    """Add a separate same-physics donor to each canonical main window."""
    def __init__(self, windows, sampler, read_context, image_size, normalization):
        self.windows = windows
        self.sampler = sampler
        self.read_context = read_context
        self.image_size = image_size
        self.normalization = normalization

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        position, start = self.windows.locate(index)
        target = self.windows.episode_ids[position]
        record = self.sampler.sample(target, window=(start, self.windows.num_frames*self.windows.frameskip))
        context = self.read_context(self.windows.manifest, record, record['length'],
                                    self.sampler.frameskip, self.image_size, self.normalization)
        if getattr(self.sampler, 'min_frames', None) is not None:
            # Variable-length prompts batch at the maximum length; the encoder masks the padding.
            context = pad_context(context, self.sampler.length // self.sampler.frameskip)
        observation, action, state = self.windows[index]
        return {**observation, **context}, action, state


class FixedContexts:
    """Encode each recorded donor once, preserving protocol-specific assignments."""
    def __init__(self, model, collection, records, read_context, geometry, image_size, normalization):
        self.model = model
        self.collection = collection
        self.records = records
        self.read_context = read_context
        self.geometry = geometry
        self.image_size = image_size
        self.normalization = normalization
        self.cache = {}

    @torch.inference_mode()
    def __getitem__(self, episode):
        if episode not in self.cache:
            context = self.read_context(self.collection, self.records[episode],
                                        clip_steps(self.geometry['frames'], self.geometry['frameskip']),
                                        self.geometry['frameskip'], self.image_size, self.normalization)
            device = next(self.model.parameters()).device
            self.cache[episode] = {'ctx_emb': self.model.encode_context(
                {key:value[None].to(device) for key,value in context.items()})[0].cpu()}
        return self.cache[episode]
