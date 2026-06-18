import torch.nn as nn


class CoordAtt(nn.Module):
    """
    Coordinate Attention module.
    Encodes channel relationships and precise positional information
    by decomposing global average pooling into two 1D operations (H and W).
    
    Input:  (B, C, H, W)
    Output: (B, C, H, W) — feature-weighted by spatial attention gates
    """
    def __init__(self, inp: int, oup: int, reduction: int = 32):
        super().__init__()
        mip = max(8, inp // reduction)
        self.conv1   = nn.Conv2d(inp, mip, kernel_size=1)
        self.bn1     = nn.BatchNorm2d(mip)
        self.act     = nn.SiLU()
        self.conv_h  = nn.Conv2d(mip, oup, kernel_size=1)
        self.conv_w  = nn.Conv2d(mip, oup, kernel_size=1)

    def forward(self, x):
        identity = x
        # Use mean instead of AdaptiveAvgPool for ONNX compatibility
        x_h = x.mean(dim=3, keepdim=True)                          # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)      # (B, C, 1, W) → (B, C, W, 1)
        y   = self.act(self.bn1(self.conv1(
            __import__('torch').cat([x_h, x_w], dim=2)
        )))                                                          # (B, mip, H+W, 1)
        x_h, x_w = __import__('torch').chunk(y, 2, dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return identity * self.conv_h(x_h).sigmoid() * self.conv_w(x_w).sigmoid()
