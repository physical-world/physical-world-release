"""Per-frame embedding of actions, proprioception and other vector inputs."""

from torch import nn


class ProprioceptiveEmbedding(nn.Module):
    """Map (batch, time, input channels) to (batch, time, embedding channels).

    A one-dimensional convolution over time with kernel and stride
    ``tubelet_size``; with 1 every frame is mapped on its own, with no
    activation or position encoding. Inputs are already normalized.

    Args:
        tubelet_size: Frames per output step.
        in_chans: Input channels per frame.
        emb_dim: Output channels.
    """

    def __init__(self, tubelet_size, in_chans, emb_dim):
        super().__init__()
        self.tubelet_size = tubelet_size
        self.in_chans = in_chans
        self.emb_dim = emb_dim
        self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=tubelet_size, stride=tubelet_size)

    def forward(self, values):
        channels_first = values.permute(0, 2, 1)
        encoded = self.patch_embed(channels_first)
        return encoded.permute(0, 2, 1)
