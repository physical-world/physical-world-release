"""TSWM embeddings retain their learned LayerNorm, unlike DINO-WM embeddings."""
from torch import nn
from physicalworld.models.proprio import ProprioceptiveEmbedding as FrameEmbedding


class ProprioceptiveEmbedding(FrameEmbedding):
    """The per-frame embedding with a LayerNorm on its output (``use_layernorm``)."""

    def __init__(self, tubelet_size, in_chans, emb_dim, use_layernorm):
        super().__init__(tubelet_size, in_chans, emb_dim)
        self.norm = nn.LayerNorm(emb_dim) if use_layernorm else nn.Identity()

    def forward(self, values):
        return self.norm(super().forward(values))
