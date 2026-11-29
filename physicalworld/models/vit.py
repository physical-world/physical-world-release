"""The world model's predictor: a Transformer with frame-wise causal attention."""

import torch
from torch import nn


def generate_mask_matrix(num_patches, num_frames):
    """Boolean visibility of every patch in the query frame and all preceding frames."""
    frame_ids = torch.arange(num_frames).repeat_interleave(num_patches)
    return (frame_ids[:, None] >= frame_ids[None, :])[None, None]


class Attention(nn.Module):
    """Pre-normalized multi-head attention with frame-wise causal visibility, computed with SDPA.

    A token attends to every patch of its own frame and of all earlier frames.
    """

    def __init__(self, dim, heads=8, dim_head=64, dropout=0., *, num_patches, num_frames):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, 3 * inner_dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim), nn.Dropout(dropout)
        ) if heads != 1 or dim_head != dim else nn.Identity()
        self.register_buffer("bias", generate_mask_matrix(num_patches, num_frames), persistent=False)

    def forward(self, x):
        batch, tokens, _ = x.shape
        qkv = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = [part.reshape(batch, tokens, self.heads, -1).transpose(1, 2)
                   for part in qkv]
        values = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=self.bias[:, :, :tokens, :tokens],
            dropout_p=self.dropout.p if self.training else 0.0, scale=self.scale,
        )
        values = values.transpose(1, 2).reshape(batch, tokens, -1)
        return self.to_out(values)


class FeedForward(nn.Module):
    """Pre-normalized MLP."""

    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    """Attention and MLP residual blocks followed by a final LayerNorm."""

    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., *, num_patches, num_frames):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                Attention(dim, heads, dim_head, dropout, num_patches=num_patches, num_frames=num_frames),
                FeedForward(dim, mlp_dim, dropout),
            ]) for _ in range(depth)
        ])

    def forward(self, x):
        for attention, feedforward in self.layers:
            x = attention(x) + x
            x = feedforward(x) + x
        return self.norm(x)


class ViTPredictor(nn.Module):
    """Position-conditioned Transformer returning every token, without pooling."""

    def __init__(self, *, num_patches, num_frames, dim, depth, heads, mlp_dim, dim_head, dropout, emb_dropout):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames * num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(
            dim, depth, heads, dim_head, mlp_dim, dropout,
            num_patches=num_patches, num_frames=num_frames,
        )

    def forward(self, x):
        x = x + self.pos_embedding[:, :x.shape[1]]
        x = self.dropout(x)
        return self.transformer(x)
