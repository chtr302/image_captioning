import torch.nn as nn
from .coord_att import CoordAtt


class Encoder(nn.Module):
    """
    Custom CNN Encoder — Baseline (V3).
    
    Architecture:
        4× ConvBlock (Conv2d + BN + ReLU + MaxPool2d)
        → CoordAtt(512)
        → Conv + BN + ReLU
        → CoordAtt(512)
        → AdaptiveAvgPool2d(14×14)
    
    Input:  (B, 3, 224, 224)
    Output: (B, 14, 14, 512)  — permuted to (B, H, W, C) for decoder compatibility
    
    Note: The AdaptiveAvgPool2d is included for training; during ONNX export, the
    onnx-compatible variant skips it (images are already 14×14 at that stage).
    """
    def __init__(self, encoded_image_size: int = 14):
        super().__init__()
        self.conv1         = self._block(3,   64)
        self.conv2         = self._block(64,  128)
        self.conv3         = self._block(128, 256)
        self.conv4         = self._block(256, 512)
        self.ca1           = CoordAtt(512, 512)
        self.conv5         = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU()
        )
        self.ca2           = CoordAtt(512, 512)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))

    def _block(self, in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, images):
        x = self.conv3(self.conv2(self.conv1(images)))
        x = self.ca1(self.conv4(x))
        x = self.ca2(self.conv5(x))
        return self.adaptive_pool(x).permute(0, 2, 3, 1)  # (B, H, W, C)
