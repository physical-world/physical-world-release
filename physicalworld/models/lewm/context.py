"""Parallel image/action Context reuse with method-specific LeWM parameters."""
import torch
from physicalworld.models.lewm.jepa import JEPA
from physicalworld.models.physical_world.dp_resnet import DiffusionPolicyResNet
from physicalworld.models.physical_world.ctx_encoder import Ctx_Encoder
from physicalworld.models.physical_world.vit_ctx import ViT_Ctx
from physicalworld.models.proprio import ProprioceptiveEmbedding


def build_context(config, dimensions):
    """Construct the Context encoder of a LeWM Context model.

    The image encoder, the proprio embedding (only when the clips carry
    proprio), the action embedding and the pooling Transformer are built in
    this order.

    Args:
        config: Model configuration: ``img_size``, ``context.frames`` and the
            ``context_encoder`` section.
        dimensions: Input widths; reads ``context_action_dim`` and
            ``context_proprio_dim``.

    Returns:
        The encoder.
    """
    settings = config.context_encoder
    image = DiffusionPolicyResNet(input_shape=(3, config.img_size, config.img_size), num_kp=settings.image.num_kp,
                                  gn_num_groups=settings.image.gn_num_groups)
    proprio = None
    if dimensions['context_proprio_dim']:
        proprio = ProprioceptiveEmbedding(tubelet_size=1, in_chans=dimensions['context_proprio_dim'],
                                          emb_dim=settings.proprio_emb_dim)
    action = ProprioceptiveEmbedding(tubelet_size=1, in_chans=dimensions['context_action_dim'],
                                     emb_dim=settings.action_emb_dim)
    width = image.output_dim + action.emb_dim + (0 if proprio is None else proprio.emb_dim)
    pool = settings.pool
    pool = ViT_Ctx(in_dim=width, out_dim=settings.output_dim, hidden_dim=pool.hidden_dim, depth=pool.depth,
                   n_heads=pool.heads, mlp_hidden_dim=pool.mlp_dim, head_dim=pool.dim_head,
                   max_seq_len=config.context.frames, use_rope=pool.use_rope, dropout=pool.dropout,
                   emb_dropout=pool.emb_dropout)
    return Ctx_Encoder(image, proprio, action, pool)


class ContextJEPA(JEPA):
    def __init__(self, *args, ctx_encoder, **kwargs):
        super().__init__(*args, **kwargs)
        self.ctx_encoder = ctx_encoder

    def encode_context(self, info):
        return self.ctx_encoder(info)

    def encode(self, info):
        output = super().encode(info)
        if 'ctx_visual' in info:
            output['ctx_emb'] = self.encode_context(info)
        elif 'ctx_emb' in info:
            output['ctx_emb'] = info['ctx_emb']
        return output

    def predict(self, embedding, action_embedding, ctx_emb=None):
        context = ctx_emb[:, None].expand(-1, embedding.shape[1], -1)
        prediction = self.predictor(torch.cat((embedding, context), dim=-1), action_embedding)
        return self.pred_proj(prediction.flatten(0, 1)).reshape(*prediction.shape[:2], -1)
