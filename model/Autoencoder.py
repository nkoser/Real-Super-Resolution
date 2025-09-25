from monai.networks.nets import AutoencoderKL
from torch import nn


class Autoencoder:
    def __init__(self, config):
        self.config = config

    def get_autoencoder(self) -> nn.Module:

        autoencoder = AutoencoderKL(
            spatial_dims=self.config.autoencoderkl.spatial_dims,
            in_channels=self.config.autoencoderkl.in_channels,
            out_channels=self.config.autoencoderkl.out_channels,
            channels=self.config.autoencoderkl.num_channels,
            latent_channels=self.config.autoencoderkl.latent_channels,
            num_res_blocks=self.config.autoencoderkl.num_res_blocks,
            norm_num_groups=self.config.autoencoderkl.norm_num_groups,
            attention_levels=self.config.autoencoderkl.attention_levels,
        )
        return autoencoder