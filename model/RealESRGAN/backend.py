# Copyright Lornatang. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from pathlib import Path

import torch
from torch import nn, Tensor

__all__ = [
    "SuperResolutionBackend",
]

from model.RealESRGAN.xinntao_esrgan import RRDBNet


class SuperResolutionBackend(nn.Module):
    def __init__(self, config, weights_path: str | Path, device: torch.device = None):
        super().__init__()
        gen = RRDBNet(num_in_ch=self.config.model.g.in_channels,
                              num_out_ch=self.config.model.g.out_channels,
                            scale=self.config.upscale_factor,
                                        num_feat=self.config.model.g.channels,
                                        num_block=self.config.model.g.num_rrdb,
                                        num_grow_ch=self.config.model.g.growth_channels,
                              spatial_dims=self.config.spatial_dims)

        model = gen.to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        self.__dict__.update(locals())  # assign all variables to self

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)