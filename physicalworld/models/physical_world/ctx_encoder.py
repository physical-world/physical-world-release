"""Image-only spatial encoding followed by separate proprio/action fusion."""
import torch
from torch import nn


class Ctx_Encoder(nn.Module):
    """Encode a Context clip: per-frame image, proprio and action tokens, pooled over time.

    Args:
        img_model: Image encoder of one frame.
        prop_model: Proprio embedding, or ``None`` for clips without proprio.
        act_model: Action embedding.
        pool_model: Pooling Transformer over the frame tokens.
    """

    def __init__(self,img_model,prop_model,act_model,pool_model):
        super().__init__()
        self.img_model = img_model
        self.prop_model = prop_model
        self.act_model = act_model
        self.pool_model = pool_model
        self.output_dim = pool_model.output_dim

    def frame_tokens(self,obs):
        images = obs['ctx_visual']
        batch,time = images.shape[:2]
        pieces = [self.img_model(images.flatten(0,1)).reshape(batch,time,-1)]
        if self.prop_model is not None:
            pieces.append(self.prop_model(obs['ctx_proprio']))
        pieces.append(self.act_model(obs['ctx_act']))
        return torch.cat(pieces,dim=-1)

    def forward(self,obs):
        tokens = self.frame_tokens(obs)
        mask = obs.get('ctx_mask')
        return self.pool_model(tokens) if mask is None else self.pool_model(tokens,mask)
