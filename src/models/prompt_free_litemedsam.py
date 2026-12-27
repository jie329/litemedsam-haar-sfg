"""Official LiteMedSAM components with B0, prompt-free baselines and SFG variants."""
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from src import IMAGE_SIZE, OFFICIAL, WEIGHTS
from src.p5 import MOBILE_MODES, check_weights
from src.models.dwt import PlainDWTFusionHead
from src.models.lora import inject_lora
from src.models.sfg import SFG_VARIANTS, SemanticFrequencyGate, shallow_grid
from src.utils.runtime import amp

if not (OFFICIAL / "tiny_vit_sam.py").is_file():
    raise ImportError(f"Clone bowang-lab/MedSAM branch LiteMedSAM into {OFFICIAL}")
sys.path.insert(0, str(OFFICIAL))
from tiny_vit_sam import TinyViT
from segment_anything.modeling import MaskDecoder, PromptEncoder, TwoWayTransformer

for package in ("tiny_vit_sam", "segment_anything"):
    if not Path(sys.modules[package].__file__).resolve().is_relative_to(OFFICIAL.resolve()):
        raise ImportError(f"Wrong {package} import. Start a fresh process with {OFFICIAL} first.")


def _encoder(encoder_type=TinyViT):
    # Architecture arguments match the LiteMedSAM checkpoint, not feature shapes.
    return encoder_type(
        img_size=IMAGE_SIZE, in_chans=3, embed_dims=[64, 128, 160, 320],
        depths=[2, 2, 6, 2], num_heads=[2, 4, 5, 10], window_sizes=[7, 7, 14, 7],
        mlp_ratio=4.0, drop_rate=0.0, drop_path_rate=0.0, use_checkpoint=False,
        mbconv_expand_ratio=4.0, local_conv_size=3, layer_lr_decay=0.8,
    )


def _encode_pair(encoder, images, shapes=None):
    """Scope the hook to a single encoder call, including error paths."""
    captured = []
    handle = encoder.layers[0].register_forward_hook(
        lambda module, args, output: captured.append(output))
    try:
        deep = encoder(images)
        if len(captured) != 1:
            raise RuntimeError("Expected a single stage-0 activation")
        shallow = shallow_grid(captured[0], deep)
        if shapes is not None:
            shapes.update(stage0=list(captured[0].shape), shallow=list(shallow.shape),
                          neck=list(deep.shape))
        return shallow, deep
    finally:
        handle.remove()
        captured.clear()


@torch.no_grad()
def _probe(encoder, device, stage_shapes=None):
    """Derive decoder interface dimensions from an actual encoder output."""
    encoder.to(device).eval()
    x = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with amp() if x.is_cuda else nullcontext():
        if stage_shapes is None:
            result = encoder(x)
        else:
            _, result = _encode_pair(encoder, x, stage_shapes)
    return result.shape[1], tuple(result.shape[-2:])


class LiteMedSAM(nn.Module):
    """B0 uses the native box prompt path, solely for structural profiling."""

    def __init__(self, checkpoint=WEIGHTS, random_init=False, device="cpu", *,
                 stage_shapes=None, mobile=False):
        super().__init__()
        if not random_init and not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Missing {checkpoint}. Use --random_init only for smoke tests.")
        if mobile:
            from src.models.mobilesam import MobileTinyViT
            if not random_init:
                check_weights("mobilesam_lora", checkpoint)
            self.image_encoder = _encoder(MobileTinyViT)
        else:
            self.image_encoder = _encoder()
        channels, grid = _probe(self.image_encoder, device, stage_shapes)
        self.prompt_encoder = PromptEncoder(
            embed_dim=channels, image_embedding_size=grid,
            input_image_size=(IMAGE_SIZE, IMAGE_SIZE), mask_in_chans=16,
        )
        self.mask_decoder = MaskDecoder(
            num_multimask_outputs=3, transformer_dim=channels,
            transformer=TwoWayTransformer(depth=2, embedding_dim=channels,
                                          mlp_dim=2048, num_heads=8),
            iou_head_depth=3, iou_head_hidden_dim=256,
        )
        if not random_init:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.load_state_dict(state, strict=True)
        self.to(device)
        # TinyViT computes a nonpersistent attention bias cache in eval().
        # Rebuild it after the initial shape probe and any checkpoint load.
        self.image_encoder.eval()

    def _decode(self, features, sparse, dense):
        logits, _ = self.mask_decoder(
            image_embeddings=features, image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        return logits

    def forward(self, images, boxes):
        features = self.image_encoder(images)
        sparse, dense = self.prompt_encoder(points=None, boxes=boxes, masks=None)
        return self._decode(features, sparse, dense)


class _Recompute(nn.Module):
    """Save activation memory for trainable attention without modifying upstream code."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        if torch.is_grad_enabled():
            # The first LoRA block receives a frozen tensor with requires_grad=False.
            return activation_checkpoint(self.block, x, use_reentrant=False)
        return self.block(x)


class PromptFreeLiteMedSAM(LiteMedSAM):
    def __init__(self, mode="baseline1", checkpoint=WEIGHTS, random_init=False,
                 rank=4, alpha=8.0, device="cpu"):
        mobile = mode in MOBILE_MODES
        if mode not in ("baseline1", "baseline2", "baseline3_dwt", *SFG_VARIANTS, *MOBILE_MODES):
            raise ValueError(f"Unknown training mode {mode}")
        shapes = {} if mode in SFG_VARIANTS or mobile else None
        super().__init__(checkpoint, random_init, device, stage_shapes=shapes, mobile=mobile)
        if shapes is not None:
            self.stage_shapes = shapes
        self.mode = mode
        self.prompt_encoder.requires_grad_(False)
        self.image_encoder.requires_grad_(False)
        self.mask_decoder.requires_grad_(True)
        self.lora_targets = []
        if mode != "baseline1":
            for stage in self.image_encoder.layers:
                for idx, block in enumerate(stage.blocks):
                    if hasattr(block, "attn"):
                        stage.blocks[idx] = _Recompute(block)
            self.lora_targets = inject_lora(self.image_encoder, rank, alpha)
            if mobile and len(self.lora_targets) != 20:
                raise RuntimeError("Expected 20 MobileSAM LoRA targets")
        # Allocate only after constructing the entire B2 path, so a fixed seed
        # produces identical shared parameters including the LoRA inputs.
        if mode == "baseline3_dwt":
            self.fusion_head = PlainDWTFusionHead(self.prompt_encoder.embed_dim).to(device)
        elif mode in SFG_VARIANTS or mode == "mobilesam_with_ll":
            variant = "p3_with_ll" if mobile else mode
            self.sfg = SemanticFrequencyGate(shapes["shallow"][1], shapes["neck"][1],
                                             **SFG_VARIANTS[variant]).to(device)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Freeze BN statistics and the attention bias cache even with LoRA.
        # Evaluation mode still permits gradients for the LoRA weights.
        self.image_encoder.eval()
        self.prompt_encoder.eval()
        return self

    def forward(self, images, *, return_gate=False):
        if tuple(images.shape[-2:]) != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"LiteMedSAM expects {IMAGE_SIZE}x{IMAGE_SIZE} inputs")
        if hasattr(self, "sfg"):
            shallow, features = _encode_pair(self.image_encoder, images)
            if return_gate:
                features, gate = self.sfg(shallow, features, return_gate=True)
            else:
                features = self.sfg(shallow, features)
            del shallow
        else:
            if return_gate:
                raise ValueError("This mode has no spatial gate")
            features = self.image_encoder(images)
        batch = images.shape[0]
        with torch.no_grad():
            sparse, dense = self.prompt_encoder(points=None, boxes=None, masks=None)
            sparse = sparse.expand(batch, -1, -1)
            dense = dense.expand(batch, -1, -1, -1)
        logits = self._decode(features, sparse, dense)
        base_logits = F.interpolate(logits.float(), size=images.shape[-2:],
                                    mode="bilinear", align_corners=False)
        if self.mode == "baseline3_dwt":
            delta_logits = self.fusion_head(images, features)
            return base_logits + delta_logits.float()
        return (base_logits, gate) if return_gate else base_logits
