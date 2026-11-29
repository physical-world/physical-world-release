"""Image decoder of the world model: upsampling convolutions over the patch-token grid."""

import torch
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, in_channel, channel):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(in_channel, channel, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, in_channel, 1),
        )

    def forward(self, input):
        return self.conv(input) + input


class Decoder(nn.Module):
    def __init__(self, in_channel, out_channel, channel, n_res_block, n_res_channel, stride):
        super().__init__()
        blocks = [nn.Conv2d(in_channel, channel, 3, padding=1)]
        for _ in range(n_res_block):
            blocks.append(ResBlock(channel, n_res_channel))
        blocks.append(nn.ReLU(inplace=True))
        if stride == 4:
            blocks.extend([
                nn.ConvTranspose2d(channel, channel // 2, 4, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(channel // 2, out_channel, 4, stride=2, padding=1),
            ])
        elif stride == 2:
            blocks.append(nn.ConvTranspose2d(channel, out_channel, 4, stride=2, padding=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, input):
        return self.blocks(input)


class VQVAE(nn.Module):
    """Decode row-major patch tokens into images, upsampling the patch grid 16 times.

    The name and the attribute names follow the VQ-VAE decoder it derives
    from; tokens are decoded as they are, without vector quantization.

    Args:
        in_channel: Image channels.
        channel: Width of the convolutions.
        n_res_block: Residual blocks per stage.
        n_res_channel: Width inside a residual block.
        emb_dim: Width of a patch token.
    """

    def __init__(self, in_channel, channel, n_res_block, n_res_channel, emb_dim):
        super().__init__()
        self.upsample_b = Decoder(emb_dim, emb_dim, channel, n_res_block, n_res_channel, 4)
        self.dec = Decoder(emb_dim, in_channel, channel, n_res_block, n_res_channel, 4)

    def forward(self, input):
        """Return the images and a zero quantization loss, which the world model reports."""
        batch, time, patches, width = input.shape
        side = int(patches ** 0.5)
        spatial = input.reshape(batch * time, side, side, width)
        return self.decode(spatial.permute(0, 3, 1, 2)), torch.zeros(1, device=input.device).unsqueeze(0)

    def decode(self, quant_b):
        return self.dec(self.upsample_b(quant_b))


class ProjectorDecoder(nn.Module):
    """TSWM's learned inverse channel projection, preserving the spatial grid."""

    def __init__(self, conv_layers):
        super().__init__()
        self.deconv_layers = nn.ModuleList([
            nn.ConvTranspose2d(c.out_dim, c.in_dim, c.kernel_size, stride=c.stride, padding=c.padding)
            for c in reversed(conv_layers)
        ])
        self.activation = nn.ReLU(inplace=True)

    def forward(self, features):
        for index, conv in enumerate(self.deconv_layers):
            features = conv(features)
            if index < len(self.deconv_layers) - 1:
                features = self.activation(features)
        return features
