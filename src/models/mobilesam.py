"""MobileSAM patch stem and resolution adapter for the pinned upstream TinyViT."""
from math import isqrt

from torch import nn

# The shared wrapper puts the pinned upstream on sys.path and checks module provenance.
from src.models.prompt_free_litemedsam import TinyViT
from tiny_vit_sam import Conv2d_BN


class MobileTinyViT(TinyViT):
    """Retain every official weight, including the dormant ImageNet head."""

    def __init__(self, img_size, in_chans, embed_dims, **kwargs):
        # LiteMedSAM computes stage resolutions directly from its unit-stride stem.
        # Build the same stages on the actual output lattice of the mobile stem.
        if img_size % 4:
            raise ValueError("Expected a square input divisible by the MobileSAM stem stride")
        super().__init__(img_size=img_size // 4, in_chans=in_chans, embed_dims=embed_dims, **kwargs)
        self.img_size = img_size
        width = embed_dims[0]
        self.patch_embed.seq = nn.Sequential(
            Conv2d_BN(in_chans, width // 2, 3, 2, 1), nn.GELU(),
            Conv2d_BN(width // 2, width, 3, 2, 1),
        )
        self.norm_head = nn.LayerNorm(embed_dims[-1])
        self.head = nn.Linear(embed_dims[-1], 1000)

    def forward_features(self, images):
        x = self.patch_embed(images)
        for stage in self.layers:
            x = stage(x)
        # The upstream forward assumes 64x64 tokens even for smaller inputs.
        batch, length, channels = x.shape
        side = isqrt(length)
        if side * side != length or (side, side) != self.layers[-1].input_resolution:
            raise ValueError("Unexpected MobileSAM token grid")
        return self.neck(x.reshape(batch, side, side, channels).permute(0, 3, 1, 2))
