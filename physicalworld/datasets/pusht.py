"""PushT data: the sharded collection and its windows, Context clips and per-episode CoG values."""

from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
import json
from pathlib import Path

import numpy as np
import zarr
import torch

from physicalworld.datasets.common import (
    _episode_bounds, _read_frames, _read_window, open_frames, preprocess_rgb, normalize,
    denormalize, window_starts, WindowDataset,
)


class PushTManifest:
    """Index all episodes in manifest order, before any train/validation split.

    Args:
        manifest: Path of the collection's ``manifest.json``.
        state_mean: Mean of the fixed 7-D state normalization.
        state_std: Standard deviation of the fixed 7-D state normalization.
    """

    def __init__(self, manifest: str | Path, state_mean: list[float], state_std: list[float]):
        self.path = Path(manifest)
        self.state_mean = [float(value) for value in state_mean]
        self.state_std = [float(value) for value in state_std]
        self.metadata = json.loads(self.path.read_text())
        self.shards = self.metadata["shards"]
        self.action_stats = self.metadata["action_stats_px"]["absolute"]
        self._groups = {}
        self._data = {}
        self._episode_ends = {}
        counts = [shard["episodes"] for shard in self.shards]
        if any(not isinstance(count, int) or count < 0 for count in counts):
            raise ValueError("Shard episode counts must be nonnegative integers")
        self.episode_stops = list(accumulate(counts))
        self.total = sum(counts)
        if self.total != self.metadata["episodes"]:
            raise ValueError("Manifest total differs from the sum of shard episode counts")

    def __len__(self):
        return self.total

    def locate(self, episode_id: int) -> tuple[Path, int]:
        """Global ID -> shard path and local ID; negative IDs are not supported."""
        if not 0 <= episode_id < self.total:
            raise IndexError(f"episode_id must be in [0, {self.total})")
        shard_id = bisect_right(self.episode_stops, episode_id)
        start = 0 if shard_id == 0 else self.episode_stops[shard_id - 1]
        return self.path.parent / self.shards[shard_id]["path"], episode_id - start

    def group(self, path: Path):
        """Lazily cache a read-only shard root; no image arrays are cached."""
        if path not in self._groups:
            self._groups[path] = zarr.open_group(str(path), mode="r")
        return self._groups[path]

    def data(self, path: Path):
        """One shard's frame arrays, opened once per process; state/action tables stay in memory."""
        if path not in self._data:
            self._data[path] = open_frames(self.group(path), ("state", "action"))
        return self._data[path]

    def episode_info(self, episode_id: int) -> tuple[Path, int, int, int]:
        """Global ID -> shard, local ID and half-open shard frame boundaries."""
        path, local_id = self.locate(episode_id)
        if path not in self._episode_ends:
            self._episode_ends[path] = self.group(path)["meta/episode_ends"][:]
        begin, end = _episode_bounds(self._episode_ends[path], local_id)
        return path, local_id, begin, end

    def shard_paths(self, split: str) -> list[Path]:
        """Resolve paths for one released split without opening any shards."""
        return [self.path.parent / shard["path"] for shard in self.shards if shard["split"] == split]

    def split_episode_ids(self) -> dict[str, list[int]]:
        """Global IDs in manifest order, using released shard split labels."""
        splits = {"train": [], "validation": []}
        start = 0
        for shard, stop in zip(self.shards, self.episode_stops):
            splits[shard["split"]].extend(range(start, stop))
            start = stop
        return splits

    def dynamics_ids(self, episode_ids):
        """CoG seed of each episode, its physical-parameter group."""
        return pusht_episode_values(self, episode_ids, 'cog_seed')

    def read_episode(self, episode_id: int) -> dict:
        """Full episode inspection using the same metadata and reader as Dataset."""
        path, local_id, begin, end = self.episode_info(episode_id)
        return {
            **_read_frames(self.group(path)["data"], begin, end),
            "episode_id": local_id, "global_episode_id": episode_id,
            "shard_path": path, "start": begin, "stop": end,
        }


def read_episode(shard_path: str | Path, episode_id: int) -> dict:
    """Inspect a known shard without a manifest, using the canonical reader.

    RGB/state precede the corresponding action; the final action's successor
    observation is not recorded. Raw state has five coordinates.
    """
    root = zarr.open_group(str(shard_path), mode="r")
    begin, end = _episode_bounds(root["meta/episode_ends"], episode_id)
    return {
        **_read_frames(root["data"], begin, end),
        "episode_id": episode_id, "start": begin, "stop": end,
    }


def pusht_normalization(manifest: PushTManifest) -> dict:
    """Absolute-action statistics and the fixed state and proprio normalization.

    Actions use the training-frame sample statistics saved in the manifest.
    The state normalization is the collection's fixed ``state_mean`` and
    ``state_std`` (agent xy, block xy, block angle, agent velocity xy); proprio
    takes its agent position and velocity entries. The recorded zero velocity
    is not normalized to zero.
    """
    action = manifest.action_stats
    state_mean, state_std = torch.tensor(manifest.state_mean), torch.tensor(manifest.state_std)
    return {
        "action_mean": torch.tensor(action["mean"], dtype=torch.float32),
        "action_std": torch.tensor(action["std"], dtype=torch.float32).clamp_min(1e-6),
        "state_mean": state_mean,
        "state_std": state_std,
        "proprio_mean": state_mean[[0, 1, 5, 6]],
        "proprio_std": state_std[[0, 1, 5, 6]],
        "action_frame_count": action["count"],
    }


def read_split_actions(manifest: PushTManifest, split: str) -> torch.Tensor:
    """Read all raw absolute actions for inspection, without decoding RGB frames.

    Materializes only two action coordinates per frame; no windows are sampled.
    The returned rows follow shard/frame order and include final recorded actions.
    """
    actions = []
    for path in manifest.shard_paths(split):
        actions.append(torch.from_numpy(manifest.group(path)["data/action"][:]))
    return torch.cat(actions).float()


def action_statistics(actions: torch.Tensor) -> dict:
    """Diagnostic frame-weighted mean and sample std, computed in float64.

    Pass training actions to reproduce manifest statistics. Validation summaries
    are descriptive only and must never replace the normalization binding.
    """
    values = actions.double()
    return {"count": len(values), "mean": values.mean(0), "std": values.std(0, correction=1)}


def episode_window(
    episode: dict,
    start: int,
    num_frames: int,
    frameskip: int,
    action_mean: torch.Tensor,
    action_std: torch.Tensor,
) -> dict:
    """Slice one raw episode and pack normalized absolute actions chronologically.

    For N observations and stride F, require N*F raw steps. Observation j is
    recorded before actions start+j*F through start+(j+1)*F-1. The last action
    group is retained even though its successor observation is outside this
    window. Packed coordinates are [x0, y0, x1, y1, ...], never averaged.
    RGB and five-dimensional state stay raw; preprocessing/proprio are separate.
    Frame indices are episode-local, and no slice crosses an episode boundary.
    """
    if start not in window_starts(len(episode["action"]), num_frames, frameskip):
        raise IndexError("Window start does not fit a complete episode window")
    data = {"img": episode["rgb"], "state": episode["state"], "action": episode["action"]}
    window = _read_window(data, start, num_frames, frameskip, action_mean, action_std)
    window["rgb"] = window["rgb"].copy()
    return window


def pusht_observation(rgb, raw_state, image_size, normalization):
    """Shared image/proprio preparation; raw state remains replay metadata."""
    velocity = torch.zeros_like(raw_state[:, :2])
    state = torch.cat((raw_state, velocity), dim=-1)
    proprio = torch.cat((raw_state[:, :2], velocity), dim=-1)
    observation = {
        "visual": preprocess_rgb(rgb, image_size),
        "proprio": normalize(proprio, normalization["proprio_mean"], normalization["proprio_std"]),
    }
    return observation, state


class PushTDataset(WindowDataset):
    """PushT windows retain normalized proprio and raw seven-coordinate states."""

    observation = staticmethod(pusht_observation)
    proprio_statistic = "proprio_mean"


def read_pusht_context(manifest, record, length, frameskip, image_size, normalization):
    """Read only donor frames; hold terminal RGB/state and absolute controls."""
    path, _, begin, end = manifest.episode_info(record['donor'])
    window = _read_window(manifest.data(path), begin + record['start'],
                          length // frameskip, frameskip,
                          normalization['action_mean'], normalization['action_std'],
                          episode_stop=end)
    observation, _ = pusht_observation(window['rgb'], window['state'], image_size, normalization)
    return {'ctx_visual': observation['visual'], 'ctx_proprio': observation['proprio'],
            'ctx_act': window['action']}


def pusht_episode_values(manifest,episode_ids,key):
    """Read one metadata row per episode, grouping selections by shard."""
    selections = defaultdict(list)
    for position,episode in enumerate(episode_ids):
        path,_,begin,_ = manifest.episode_info(episode)
        selections[path].append((position,begin))
    values = [None]*len(episode_ids)
    for path,rows in selections.items():
        selected = manifest.group(path)['data'][key].oindex[[begin for _,begin in rows]]
        for (position,_),value in zip(rows,selected):
            values[position] = value
    return np.asarray(values)


def pusht_physics_targets(manifest,episode_ids):
    return torch.from_numpy(pusht_episode_values(manifest,episode_ids,'cog_local_normed')).float()


def pusht_physics_labels(collection):
    """Return privileged physics labels and normalization statistics for PushT.

    PushT physics labels are already normalized, so the returned mean and
    standard deviation are zeros and ones respectively.

    Args:
        collection: Loaded PushT episode collection.

    Returns:
        Tuple ``(values, mean, std, names)``: the labels of every episode,
        their statistics and the name of each label.
    """
    values = pusht_physics_targets(collection, list(range(len(collection))))
    return values, torch.zeros(2), torch.ones(2), ['cog_local_normed_x', 'cog_local_normed_y']


def pusht_target(collection, workflow, protocol, episode, rng):
    """Construct a single evaluation target record for a PushT episode.

    The start offset is drawn uniformly; when ``protocol`` requests nontrivial
    targets, offsets whose goal barely moves the block are redrawn from the
    legal ones.

    Args:
        collection: Loaded PushT episode collection.
        workflow: Evaluation workflow name (unused for PushT).
        protocol: Evaluation protocol configuration.
        episode: Episode index to sample a target from.
        rng: Random number generator used for target sampling.

    Returns:
        Target record ``{source_episode, current_row, goal_row, cog_seed}``
        with episode-local rows, or ``None`` if no valid target exists.
    """
    path, _, begin, end = collection.episode_info(episode)
    data = collection.group(path)['data']
    gap = protocol['goal_horizon_tokens'] * protocol['frameskip']
    max_offset = end - begin - gap - 1
    offset = int(rng.randint(max_offset + 1))
    if protocol['filter_nontrivial_targets']:
        states = data['state'][begin:end]
        starts, goals = states[:-gap], states[gap:]
        displacement = np.linalg.norm(goals[:, 2:4] - starts[:, 2:4], axis=1)
        angle = np.abs((goals[:, 4] - starts[:, 4] + np.pi) % (2 * np.pi) - np.pi)
        legal = np.flatnonzero((displacement >= protocol['nontrivial_min_block_displacement_px']) |
                              (angle >= protocol['nontrivial_min_block_angle_rad']))
        if not len(legal):
            return None
        if offset not in legal:
            offset = int(legal[rng.randint(len(legal))])
    return dict(source_episode=episode, current_row=offset, goal_row=offset + gap,
                cog_seed=int(data['cog_seed'][begin]))
