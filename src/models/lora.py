"""Low-rank residuals on TinyViT attention projections. No PEFT dependency."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        kw = {"device": base.weight.device, "dtype": base.weight.dtype, "bias": False}
        self.lora_A = nn.Linear(base.in_features, rank, **kw)
        self.lora_B = nn.Linear(rank, base.out_features, **kw)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_B(self.lora_A(x)) * self.scale


def inject_lora(image_encoder: nn.Module, rank: int = 4, alpha: float = 8.0,
                targets=("qkv", "proj")) -> list[str]:
    """Replace only direct children of attention modules, never MLP projections."""
    matches = [(name, m) for name, m in image_encoder.named_modules()
               if name.split(".")[-1] == "attn"]
    if not matches or not targets:
        raise ValueError("No TinyViT attention projections found")
    for name, attn in matches:
        for target in targets:
            if not isinstance(getattr(attn, target, None), nn.Linear):
                raise ValueError(f"Expected an unwrapped Linear at {name}.{target}")
    image_encoder.requires_grad_(False)
    paths = []
    for name, attn in matches:
        for target in targets:
            setattr(attn, target, LoRALinear(getattr(attn, target), rank, alpha))
            paths.append(f"{name}.{target}")
    return paths
