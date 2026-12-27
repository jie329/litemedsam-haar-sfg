"""Feature-domain Haar fusion with independently selectable semantic gates."""
import torch
from torch import nn
from torch.nn import functional as F

from src.models.dwt import HaarDWT2D


SFG_VARIANTS = {
    "p3_sfg": dict(use_gate=True, include_ll=False),
    "p3_no_gate": dict(use_gate=False, include_ll=False),
    "p3_with_ll": dict(use_gate=True, include_ll=True),
    "p3_pu_with_ll": dict(use_gate=True, include_ll=True, pixel_unshuffle=True),
    "p3_ll_no_gate": dict(use_gate=False, include_ll=True),
    "p3_ll_spatial": dict(use_gate=True, include_ll=True, use_spatial=True, use_channel=False),
    "p3_ll_channel": dict(use_gate=True, include_ll=True, use_spatial=False, use_channel=True),
}


def shallow_grid(shallow: torch.Tensor, deep: torch.Tensor) -> torch.Tensor:
    """Recover a BCHW grid from TinyViT's row-major BLC tokens or check BCHW."""
    if deep.ndim != 4 or shallow.ndim not in (3, 4) or shallow.size(0) != deep.size(0):
        raise ValueError("Expected paired BLC/BCHW shallow and BCHW neck activations")
    height, width = (2 * n for n in deep.shape[-2:])
    if shallow.ndim == 3:
        if shallow.size(1) != height * width:
            raise ValueError("Stage 0 token count must match twice the neck grid on both axes")
        return shallow.transpose(1, 2).reshape(shallow.size(0), shallow.size(2), height, width)
    if shallow.shape[-2:] != (height, width):
        raise ValueError("Stage 0 must have twice the neck height and width")
    return shallow


class SemanticFrequencyGate(nn.Module):
    """Project Haar bands or spatial phases and apply the selected semantic gates."""

    def __init__(self, shallow_channels: int, deep_channels: int,
                 use_gate: bool = True, include_ll: bool = False,
                 use_spatial: bool | None = None, use_channel: bool | None = None,
                 pixel_unshuffle: bool = False):
        super().__init__()
        self.use_spatial = use_gate if use_spatial is None else bool(use_spatial)
        self.use_channel = use_gate if use_channel is None else bool(use_channel)
        self.use_gate = self.use_spatial or self.use_channel
        self.include_ll = include_ll
        self.pixel_unshuffle = pixel_unshuffle
        if pixel_unshuffle and not (include_ll and self.use_spatial and self.use_channel):
            raise ValueError("The spatial control requires all four phases and both gates")
        self.compress = nn.Sequential(
            nn.Conv2d(shallow_channels, 32, 1, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
        )
        self.dwt = HaarDWT2D()
        self.high = nn.Sequential(
            nn.Conv2d(3 * 32, 64, 1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
        )
        if self.use_spatial:
            self.spatial = nn.Sequential(
                nn.Conv2d(deep_channels, 32, 1, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid(),
            )
        if self.use_channel:
            self.channel = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Conv2d(deep_channels, 64, 1), nn.Sigmoid(),
            )
        self.output = nn.Conv2d(64, deep_channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        if include_ll:
            # Widen only after common layers are initialized. Otherwise the extra
            # random draws change both gate initializations at the same P3 seed.
            self.high[0] = nn.Conv2d(4 * 32, 64, 1, bias=False)

    def forward(self, shallow_feat, deep_sem, *, return_gate=False):
        # HaarDWT2D accumulates in FP32 for half inputs and uses band-major order.
        if return_gate and not self.use_spatial:
            raise ValueError("This variant has no spatial gate")
        u = self.compress(shallow_feat)
        bands = F.pixel_unshuffle(u, 2) if self.pixel_unshuffle else self.dwt(u)
        if not self.include_ll:
            _, lh, hl, hh = bands.chunk(4, dim=1)
            bands = torch.cat((lh, hl, hh), dim=1)
        hf_feat = self.high(bands)
        if hf_feat.shape[-2:] != deep_sem.shape[-2:] or hf_feat.size(0) != deep_sem.size(0):
            raise ValueError("Haar details and neck must share a batch and spatial grid")
        if self.use_spatial:
            g_s = self.spatial(deep_sem)
            hf_feat = hf_feat * g_s
        if self.use_channel:
            hf_feat = hf_feat * self.channel(deep_sem)
        delta_emb = self.output(hf_feat)
        fused = deep_sem + delta_emb
        return (fused, g_s) if return_gate else fused
