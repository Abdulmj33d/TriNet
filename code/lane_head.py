import torch
import torch.nn as nn
import torch.nn.functional as F

class LaneHead(nn.Module):
    def __init__(self, in_channels=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size= 3, padding= 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace= True),
            nn.Conv2d(64, 1, kernel_size= 1)
        )

    def forward(self, p2):
        x = self.conv(p2)
        return F.interpolate(x, scale_factor= 4, mode= 'bilinear', align_corners= False)


if __name__ == '__main__':
    torch.seed()
    head = LaneHead()
    print(f'shape before passing through the head: {torch.randn(2, 128, 96, 160).shape}')
    print(f'shape after passing through the head:  {head(torch.randn(2, 128, 96, 160)).shape}')