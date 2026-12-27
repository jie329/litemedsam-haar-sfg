"""Shared, explicitly separated training and read-only evaluation steps."""
from time import perf_counter

import torch
from torch import nn

from src.models.prompt_free_litemedsam import PromptFreeLiteMedSAM
from src.p5 import SOTA_MODES
from src.utils.metrics import binary_metrics, mean_metrics
from src.utils.runtime import amp, peak_gib
from src import ROOT


def build_model(cfg, device, restore=False):
    """Reconstruct the exact topology, including SFG ablation switches, from mode."""
    # A full saved state contains the frozen parts too. It needs no original checkpoint.
    if cfg["mode"] in SOTA_MODES:
        from src.models.sota import AutomaticSegmenter
        checkpoint = None if restore or cfg["random_init"] else ROOT / cfg["checkpoint"]
        return AutomaticSegmenter(cfg["mode"], checkpoint).to(device)
    return PromptFreeLiteMedSAM(
        mode=cfg["mode"], checkpoint=ROOT / cfg["checkpoint"],
        random_init=restore or cfg["random_init"], rank=cfg.get("rank", 4),
        alpha=cfg.get("alpha", 8.0), device=device,
    )


def restore_model(model, path, cfg):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if cfg != saved["config"]:
        raise ValueError("Expected the unmodified config.yaml saved alongside best_model.pth")
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return saved["epoch"], saved["val_dice"]


def segmentation_loss(logits, targets):
    # Accumulate intersections in FP32. FP16 can overflow on a full foreground.
    logits, targets = logits.float(), targets.float()
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    p, y = logits.sigmoid().flatten(1), targets.flatten(1)
    dice = (2 * (p * y).sum(1) + 1e-6) / (p.sum(1) + y.sum(1) + 1e-6)
    return 0.5 * bce + 0.5 * (1 - dice.mean())


def train_epoch(model, loader, optimizer, scaler, steps, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    n = len(loader.dataset)
    seen = updates = skipped = 0
    total = 0.0
    for i, (images, targets, _) in enumerate(loader):
        if i % steps == 0:
            # Correct per-sample weighting for a partial batch or final accumulation.
            window_size = min(steps * loader.batch_size, n - seen)
        batch = images.size(0)
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with amp():
            logits = model(images)
            loss = segmentation_loss(logits, targets)
        value = loss.detach().item()
        if not (0 <= value < float("inf")):
            raise FloatingPointError("Non-finite training loss")
        total += value * batch
        seen += batch
        scaler.scale(loss * (batch / window_size)).backward()
        if (i + 1) % steps == 0 or i + 1 == len(loader):
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                skipped += 1
            else:
                updates += 1
            optimizer.zero_grad(set_to_none=True)
    if updates == 0 or seen != n:
        raise RuntimeError("No optimizer update or incomplete epoch")
    return total / seen, updates, skipped


@torch.inference_mode()
def evaluate(model, loader, device, cfg, *, worst=None, benchmark=False, per_image=None):
    """Per-image macro means. Only the independent test CLI enables timing."""
    model.eval()
    rows, elapsed = [], 0.0
    for images, targets, names in loader:
        images = images.to(device, non_blocking=True)
        if benchmark:
            if not rows:
                for _ in range(5):
                    with amp():
                        model(images)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = perf_counter()
        with amp():
            logits = model(images)
        if benchmark:
            torch.cuda.synchronize()
            elapsed += perf_counter() - start
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits")
        preds = (logits[:, 0].sigmoid() >= cfg["threshold"]).cpu().numpy()
        labels = targets[:, 0].numpy().astype(bool)
        for p, y, name in zip(preds, labels, names, strict=True):
            metrics = binary_metrics(p, y, cfg["nsd_tolerance_px"])
            rows.append(metrics)
            if per_image is not None:
                per_image.append(dict(image=name, **metrics))
            if worst is not None:
                worst.add(name, p, y, metrics)
        del logits
    result = mean_metrics(rows)
    if benchmark:
        result.update(fps=len(rows) / elapsed, peak_vram_gb=peak_gib())
    return result
