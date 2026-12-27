"""Train a baseline or SFG variant. No test data or scores enter training."""
import argparse
import json
import math
import re
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from src import IMAGE_SIZE, ROOT
from src.datasets.polyp_dataset import PolypDataset, load_holdout
from src.engine import build_model, evaluate, restore_model, train_epoch
from src.models.sfg import SFG_VARIANTS
from src.p5 import INITIAL, P5_MODES, formal_config
from src.utils.failure_cases import WorstCases
from src.utils.logger import RunLogger, load_config, sha256
from src.utils.runtime import cuda_device, peak_gib
from src.utils.seed import seed_everything, seed_worker
from src.utils.p2 import LOCKED_SPLITS


def configuration(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--epochs", type=int)
    p.add_argument("--data_root", type=Path)
    p.add_argument("--num_workers", type=int, help="Override the worker count for both loaders")
    p.add_argument("--resume_dir", type=Path, help="Opt in to per-epoch Colab recovery")
    p.add_argument("--runs_root", type=Path, help="Separate runtime output directory")
    p.add_argument("--random_init", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Only for generated synthetic fixtures")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    for key in ("seed", "split_seed"):
        value = cfg.get(key, cfg["seed"])
        if type(value) is not int or not 0 <= value < 2**32:
            p.error(f"{key} must be an unsigned 32-bit integer")
    if args.data_root is not None:
        cfg["data_root"] = str(args.data_root.resolve())
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    if type(cfg["num_workers"]) is not int or cfg["num_workers"] < 0:
        p.error("num_workers must be a nonnegative integer")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["exp_name"]):
        p.error("Invalid experiment name")
    if cfg["image_size"] != IMAGE_SIZE or cfg["threshold"] != 0.5 or cfg["nsd_tolerance_px"] != 2:
        p.error("This protocol uses 256x256, threshold 0.5 and NSD tolerance 2 px")
    if min(cfg[k] for k in ("batch_size", "grad_accum_steps", "epochs", "patience")) < 1:
        p.error("Invalid training parameters")
    cfg.update(random_init=args.random_init, smoke=args.smoke)
    if args.runs_root is not None:
        cfg["_runs_root"] = args.runs_root.resolve()
    if args.smoke:
        if not args.random_init or cfg["epochs"] != 1:
            p.error("--smoke requires --random_init --epochs 1")
        cfg["exp_name"] += "_smoke"
    elif args.random_init:
        cfg["exp_name"] += "_random"
    if args.resume_dir:
        if cfg["smoke"] or cfg["random_init"]:
            p.error("Epoch recovery requires an audited pretrained run")
        cfg["_resume_dir"] = args.resume_dir
    return cfg


def training_split(root, cfg):
    """Validate the existing holdout without consuming the training RNG or writing files."""
    split_seed = cfg.get("split_seed", cfg["seed"])
    if (root / ".synthetic").exists() != cfg["smoke"]:
        raise ValueError("Synthetic data and --smoke must be used together")
    if cfg["mode"] in P5_MODES and not cfg["smoke"]:
        from colab.run_queue_colab import SPLITS
        if cfg != formal_config(ROOT, cfg["exp_name"], cfg["num_workers"]):
            raise ValueError("P5 requires the locked configuration and pretrained initialization")
        if sha256(root / "splits/md5_report.json") != SPLITS["md5_report.json"]:
            raise ValueError("P5 requires the original P0 audit")
    report = json.loads((root / "splits" / "md5_report.json").read_text(encoding="utf-8"))
    if (report["seed"] != split_seed or report["status"] == "overlap"
            or report["synthetic"] != cfg["smoke"]):
        raise ValueError("P0 audit or seed mismatch. Inspect md5_report.json.")
    if report["status"] != "checked":
        print("WARNING: P0 test-subset inventory incomplete. Do not claim cross-set independence.")
    locked = "split_seed" in cfg or cfg["mode"] in ("baseline3_dwt", *SFG_VARIANTS)
    if locked and not cfg["smoke"]:
        if report["status"] != "checked":
            raise ValueError("A locked run requires a complete P0 audit")
        for filename, expected in LOCKED_SPLITS.items():
            if sha256(root / "splits" / filename) != expected:
                raise ValueError(f"{filename} differs from the locked B2 comparison split")
    train, val = load_holdout(root, split_seed, cfg["smoke"])
    return train, val, report


def run(cfg):
    cfg = cfg.copy()
    resume_dir = cfg.pop("_resume_dir", None)  # Runtime I/O option, never part of best_model.pth
    runs_root = cfg.pop("_runs_root", None)
    device = cuda_device()
    generator = seed_everything(cfg["seed"])
    root = (ROOT / cfg["data_root"]).resolve()
    train, val, report = training_split(root, cfg)
    kw = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
              pin_memory=True, worker_init_fn=seed_worker)
    train_loader = DataLoader(PolypDataset(root, train, augment=True),
                              shuffle=True, generator=generator, **kw)
    val_loader = DataLoader(PolypDataset(root, val, augment=False), shuffle=False, **kw)
    model = build_model(cfg, device)
    log = RunLogger(cfg, model, root, train, val, runs_root=runs_root)
    log.update(train_augment=train_loader.dataset.augment, val_augment=val_loader.dataset.augment)
    if cfg["mode"] in P5_MODES:
        log.update(initialization_url=None if cfg["random_init"] else INITIAL[cfg["mode"]][1],
                   p0_sha256=sha256(root / "splits/md5_report.json"))
        if hasattr(model, "stage_shapes"):
            log.update(stage_shapes=model.stage_shapes)
            print(f"Measured MobileSAM stage_shapes={model.stage_shapes}", flush=True)
    if cfg["mode"] == "baseline3_dwt":
        log.update(fusion_params=sum(p.numel() for p in model.fusion_head.parameters()))
    elif hasattr(model, "sfg"):
        log.update(sfg_params=sum(p.numel() for p in model.sfg.parameters() if p.requires_grad),
                   stage_shapes=model.stage_shapes, use_gate=model.sfg.use_gate,
                   use_spatial=model.sfg.use_spatial, use_channel=model.sfg.use_channel,
                   include_ll=model.sfg.include_ll)
        print(f"Measured SFG inputs: {model.stage_shapes} | SFG params={log.meta['sfg_params']:,}")
    print(f"Run: {log.path}", flush=True)
    print(f"{cfg['mode']} | train={len(train)} val={len(val)} | FP16 | "
          f"batch={cfg['batch_size']} x {cfg['grad_accum_steps']} | "
          f"params={log.meta['total_params']:,} trainable={log.meta['trainable_params']:,} "
          f"LoRA layers={len(model.lora_targets)}", flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    best_dice, stale, updates, skipped = -math.inf, 0, 0, 0
    max_reserved, elapsed = 0.0, 0.0
    recovery = None
    if resume_dir:
        from colab.recovery import EpochRecovery
        recovery = EpochRecovery(resume_dir, cfg, log, model, optimizer, scheduler, scaler, generator)
        state = recovery.restore()
        if state:
            best_dice, stale = state["best_dice"], state["stale"]
            updates, skipped = state["updates"], state["skipped"]
            max_reserved, elapsed = state["max_reserved"], state["elapsed"]
    train_start = perf_counter()
    for epoch in range(len(log.history) + 1, cfg["epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        loss, changed, overflow = train_epoch(model, train_loader, optimizer, scaler,
                                              cfg["grad_accum_steps"], device)
        updates += changed
        skipped += overflow
        stats = evaluate(model, val_loader, device, cfg)
        scheduler.step()
        torch.cuda.synchronize()
        row = dict(epoch=epoch, train_loss=loss, **{f"val_{k}": v for k, v in stats.items()},
                   peak_vram_gb=peak_gib(), epoch_sec=perf_counter() - start)
        max_reserved = max(max_reserved, torch.cuda.max_memory_reserved() / 2**30)
        log.log_epoch(row)
        if stats["dice"] > best_dice:
            best_dice = stats["dice"]
            stale = 0
            log.save_best(model, row, cfg)
        else:
            stale += 1
        if recovery:
            elapsed += perf_counter() - train_start
            recovery.save(best_dice=best_dice, stale=stale, updates=updates, skipped=skipped,
                          max_reserved=max_reserved, elapsed=elapsed)
            train_start = perf_counter()
        print(f"Epoch {epoch} | loss={loss:.5f} val_dice={stats['dice']:.5f} "
              f"val_iou={stats['iou']:.5f} peak={row['peak_vram_gb']:.4f} GiB "
              f"sec={row['epoch_sec']:.1f} steps={changed} skipped={overflow}", flush=True)
        if stale >= cfg["patience"]:
            print(f"Early stopping on val_dice after {stale} unimproved epochs")
            break

    train_seconds = elapsed + (perf_counter() - train_start)
    log.plot()
    del recovery, scheduler, optimizer
    best_epoch, saved_dice = restore_model(model, log.best, cfg)
    cases = WorstCases(k=20)
    reloaded = evaluate(model, val_loader, device, cfg, worst=cases)
    if not math.isclose(reloaded["dice"], saved_dice, abs_tol=1e-6):
        raise RuntimeError(f"Reloaded val Dice {reloaded['dice']} differs from saved {saved_dice}")
    count = cases.export(root, log.path / "failure_cases")
    peak = max(max(r["peak_vram_gb"] for r in log.history), peak_gib())
    completed = len(log.history)
    log.update(status="complete", failure_cases=count, reloaded_val_dice=reloaded["dice"],
               training_seconds=train_seconds, epochs_completed=completed,
               optimizer_updates=updates, amp_skips=skipped, peak_vram_gb=peak,
               peak_reserved_gib=max(max_reserved, torch.cuda.max_memory_reserved() / 2**30),
               p0_audit=report["status"])
    print(f"Verified best epoch {best_epoch} | val only | {count} panels | "
          f"peak={peak:.4f} GiB | reserved={log.meta['peak_reserved_gib']:.4f} GiB", flush=True)
    return log.path


if __name__ == "__main__":
    run(configuration())
