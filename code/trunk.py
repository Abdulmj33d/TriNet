from collections import OrderedDict
import timm, torch
import torch.nn as nn
from torchvision.ops import FeaturePyramidNetwork


class Trunk(nn.Module):
    def __init__(self, fpn_channels= 128):
        super().__init__()
        # pretraind RegNetY-800MF
        self.backbone = timm.create_model('regnety_008', pretrained= True, features_only= True, out_indices= (1,2,3,4))

        in_channels = self.backbone.feature_info.channels()
        self.fpn = FeaturePyramidNetwork(in_channels, fpn_channels)

    # regnet eats image -> extract features -> fpn glorp all those features
    def forward(self, x):
        feats = self.backbone(x)
        feats = OrderedDict(
            (f'p{i + 2}', f) for i, f in enumerate(feats)
        )
        return self.fpn(feats)


# quick and dirty check of our wiring
if __name__ == "__main__":
    model = Trunk()
    out = model(torch.randn(2, 3, 384, 640))
    for name, f in out.items():
        print(name, tuple(f.shape))


    

        