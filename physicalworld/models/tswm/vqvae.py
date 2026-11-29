"""TSWM decoder: invert the channel projection, then decode like DINO-WM."""
from torch import nn
from physicalworld.models.vqvae import VQVAE as PatchDecoder, Decoder, ProjectorDecoder


class VQVAE(PatchDecoder):
    """Decode projected TSWM patch tokens into images.

    Args:
        in_channel: Image channels.
        channel: Width of the convolutions.
        n_res_block: Residual blocks per stage.
        n_res_channel: Width inside a residual block.
        conv_layers: The encoder's channel-projection layers, inverted here.
    """

    def __init__(self, in_channel, channel, n_res_block, n_res_channel, *, conv_layers):
        nn.Module.__init__(self)
        self.proj_decoder = ProjectorDecoder(conv_layers)
        width = conv_layers[0].in_dim
        self.upsample_b = Decoder(width, width, channel, n_res_block, n_res_channel, 4)
        self.dec = Decoder(width, in_channel, channel, n_res_block, n_res_channel, 4)

    def decode(self, quant_b):
        return self.dec(self.upsample_b(self.proj_decoder(quant_b)))
