from torch import nn
from model.ResShift.models.unet import Downsample

class FeatureExtractor(nn.Module):

    def __init__(self, scale, base_chn, feature_chn, *args, **kwargs):
        super().__init__(*args, **kwargs)
        feature_extractor = []

        for ii in range(scale):
            feature_extractor.append(nn.Conv2d(feature_chn, base_chn, 3, 1, 1))
            feature_extractor.append(nn.SiLU())
            feature_extractor.append(Downsample(base_chn, True, out_channels=base_chn * 2))
            base_chn *= 2
            feature_chn = base_chn
        self._feature_extractor = nn.Sequential(*feature_extractor)

    def forward(self,x):
        x = self._feature_extractor(x)
        return x