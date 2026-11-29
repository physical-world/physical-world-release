"""The physics estimator: a Context encoder followed by a small regressor."""
import torch
from torch import nn


class PhysicsEstimator(nn.Module):
    """A Context encoder followed by an MLP regressor of the physical parameters.

    Args:
        ctx_encoder: Context clip encoder.
        hidden_dim: Hidden width of the regressor.
        output_dim: Number of physical parameters.
    """

    def __init__(self,ctx_encoder,hidden_dim,output_dim):
        super().__init__()
        self.ctx_encoder = ctx_encoder
        self.regressor = nn.Sequential(nn.Linear(ctx_encoder.output_dim,hidden_dim),nn.GELU(),
                                       nn.Linear(hidden_dim,output_dim))

    def forward(self,context):
        return self.regressor(self.ctx_encoder(context))


def build_context_encoder(config, dimensions):
    """Construct the Context encoder of a DINO-WM Context model or a physics estimator.

    The image encoder, the action embedding, the proprio embedding (only when
    the clips carry proprio) and the pooling Transformer are built in this
    order.

    Args:
        config: Model configuration: ``img_size``, ``context.frames`` and the
            ``context_encoder`` section.
        dimensions: Input widths; reads ``context_action_dim`` and
            ``context_proprio_dim``.

    Returns:
        The encoder.
    """
    from physicalworld.models.physical_world.dp_resnet import DiffusionPolicyResNet
    from physicalworld.models.physical_world.ctx_encoder import Ctx_Encoder
    from physicalworld.models.physical_world.vit_ctx import ViT_Ctx
    from physicalworld.models.proprio import ProprioceptiveEmbedding
    settings = config['context_encoder']
    image = DiffusionPolicyResNet(input_shape=(3,config['img_size'],config['img_size']),
                                 num_kp=settings['image']['num_kp'],gn_num_groups=settings['image']['gn_num_groups'])
    action = ProprioceptiveEmbedding(tubelet_size=1,in_chans=dimensions['context_action_dim'],
                                     emb_dim=settings['action_emb_dim'])
    proprio = None
    if dimensions['context_proprio_dim']:
        proprio = ProprioceptiveEmbedding(tubelet_size=1,in_chans=dimensions['context_proprio_dim'],
                                          emb_dim=settings['proprio_emb_dim'])
    pool = settings['pool']
    width = image.output_dim+(0 if proprio is None else proprio.emb_dim)+action.emb_dim
    pool = ViT_Ctx(in_dim=width,out_dim=settings['output_dim'],hidden_dim=pool['hidden_dim'],depth=pool['depth'],
                   n_heads=pool['heads'],mlp_hidden_dim=pool['mlp_dim'],head_dim=pool['dim_head'],
                   max_seq_len=config['context']['frames'],use_rope=pool['use_rope'],dropout=pool['dropout'],
                   emb_dropout=pool['emb_dropout'])
    return Ctx_Encoder(image,proprio,action,pool)


def build_estimator(config, dimensions, num_outputs):
    """Construct an untrained estimator.

    Args:
        config: Estimator model configuration (``model_cfg`` of an estimator experiment).
        dimensions: Context input widths, as in :func:`build_context_encoder`.
        num_outputs: Number of physical parameters.

    Returns:
        The estimator.
    """
    return PhysicsEstimator(build_context_encoder(config, dimensions), config['regressor_hidden_dim'], num_outputs)


def load_physics_estimator(path,device):
    """Load a trained estimator for frozen inference.

    Args:
        path: Checkpoint holding the estimator ``config``, its ``dimensions``,
            the ``physics`` labels it predicts (``names``, ``mean``, ``std``),
            its ``input_normalization`` and the ``ctx_encoder`` and
            ``regressor`` state_dicts.
        device: Device of the returned model.

    Returns:
        The estimator in eval mode without gradients and the checkpoint contents.
    """
    from physicalworld.runtime.paths import repo_path
    payload = torch.load(repo_path(path), map_location='cpu', weights_only=True)
    model = build_estimator(payload['config'], payload['dimensions'], len(payload['physics']['names']))
    model.ctx_encoder.load_state_dict(payload['ctx_encoder'], strict=True)
    model.regressor.load_state_dict(payload['regressor'], strict=True)
    return model.to(device).eval().requires_grad_(False),payload


def convert_physics(value,estimator_mean,estimator_std,physics_mean,physics_std):
    """Undo estimator output scaling, then apply Privileged Physics training statistics."""
    return (value*torch.as_tensor(estimator_std,device=value.device)+
            torch.as_tensor(estimator_mean,device=value.device)-
            torch.as_tensor(physics_mean,device=value.device))/torch.as_tensor(physics_std,device=value.device)
