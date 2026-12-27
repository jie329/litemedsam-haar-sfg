"""One orthonormal Haar level and a convolutional residual for B3."""
import torch
from torch import nn
from torch.nn import functional as F


class HaarDWT2D(nn.Module):
    """BCHW -> (B, 4*C, H/2, W/2) in LL, LH, HL, HH band-major order.

    Letters refer to the height and width axes, respectively. The high-pass
    sign convention is even minus odd. Two 1/sqrt(2) factors give 1/2.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or min(x.shape[-2:]) < 2 or x.size(-2) % 2 or x.size(-1) % 2:
            raise ValueError("HaarDWT2D requires BCHW with positive even height and width")
        if not x.is_floating_point():
            raise TypeError("HaarDWT2D requires a floating-point input")
        # Compute paired sums/differences in at least FP32. The following
        # convolution runs in the caller's usual AMP context.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            if x.dtype in (torch.float16, torch.bfloat16):
                x = x.float()
            a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
            c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
            top_l, top_h = a + b, a - b
            bottom_l, bottom_h = c + d, c - d
            return torch.cat((top_l + bottom_l, top_h + bottom_h,
                              top_l - bottom_l, top_h - bottom_h), dim=1) * 0.5


class PlainDWTFusionHead(nn.Module):
    """Predict one residual logit map using only the image and encoder features."""

    def __init__(self, semantic_channels: int = 256):
        super().__init__()
        self.dwt = HaarDWT2D()
        self.frequency = nn.Sequential(
            nn.Conv2d(12, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
        )
        self.semantic = nn.Sequential(
            nn.Conv2d(semantic_channels, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, groups=64, bias=False),
            nn.Conv2d(64, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16), nn.GELU(),
        )
        self.output = nn.Conv2d(16, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, images: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        high = self.frequency(self.dwt(images))
        sem = F.interpolate(self.semantic(features), size=high.shape[-2:],
                            mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat((high, sem), dim=1))
        full = F.interpolate(fused, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.refine(full))
