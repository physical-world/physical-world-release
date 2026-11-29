"""Load LeWM checkpoints strictly."""
import hashlib

import torch
from omegaconf import OmegaConf

from physicalworld.models.lewm.construction import build_model
from physicalworld.runtime.paths import repo_path


def weights_digest(state_dict):
    """SHA-256 of a state_dict's names, dtypes, shapes and bytes, in name order.

    A decoder checkpoint records the digest of the frozen LeWM it was trained
    on, so an evaluation can check that the decoder belongs to the model.
    """
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name].detach().cpu().contiguous()
        digest.update(f'{name} {value.dtype} {tuple(value.shape)}\n'.encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_jepa(checkpoint, configuration, device):
    """Load a LeWM JEPA.

    Args:
        checkpoint: ``model.pth`` (or a run's ``model_<epoch>.pth``) holding the
            input ``dimensions`` and the ``model`` state_dict.
        configuration: The model's ``model_config.yaml``, or the loaded model
            configuration.
        device: Device of the returned model.

    Returns:
        The model, its configuration and the :func:`weights_digest` of its
        weights.
    """
    bound = configuration if OmegaConf.is_config(configuration) else OmegaConf.load(repo_path(configuration))
    payload = torch.load(repo_path(checkpoint), map_location='cpu', weights_only=True)
    model = build_model(bound, payload['dimensions'])
    model.load_state_dict(payload['model'], strict=True)
    return model.to(device), bound, weights_digest(payload['model'])
