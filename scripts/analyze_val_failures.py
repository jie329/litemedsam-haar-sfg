"""Quantify B2, B3 or an SFG variant on the fingerprinted validation images only."""
import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ROOT, IMAGE_SIZE

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "mpl"))
import numpy as np
import torch
from matplotlib.colors import rgb_to_hsv
from PIL import Image
from scipy.ndimage import distance_transform_edt
from torch.utils.data import DataLoader

from src.datasets.polyp_dataset import Pair, PolypDataset, file_md5
from src.engine import build_model, restore_model
from src.models.sfg import SFG_VARIANTS
from src.utils.logger import load_config, sha256
from src.utils.metrics import binary_metrics
from src.utils.gate_vis import GATE_RANKS, gate_panel, gate_regions, gate_text
from src.utils.p2 import B2_FEATURES_SHA256, B2_RUN, LOCKED_SPLITS
from src.utils.runtime import amp, cuda_device
from src.utils.seed import seed_everything

FEATURES = (("area", "病灶面积占比", 100), ("glare", "反光占比", 100),
            ("contrast", "边界对比度", 1))


def read_val(root: Path, expected_sha: str) -> list[Pair]:
    """Allow only the original, fingerprinted val.csv and its direct training-pool paths."""
    csv_path = root / "splits" / "val.csv"
    if csv_path.resolve() != csv_path or sha256(csv_path) != expected_sha:
        raise ValueError("val.csv differs from the training run")
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = [Pair(**r) for r in csv.DictReader(f)]
    if len(rows) != 145 or len({r.image for r in rows}) != 145 or len({r.mask for r in rows}) != 145:
        raise ValueError("Expected exactly 145 unique validation pairs")
    for row in rows:
        for name, kind, digest in ((row.image, "images", row.md5), (row.mask, "masks", row.mask_md5)):
            path = root / "TrainDataset" / kind / Path(name).name
            if path.relative_to(root).as_posix() != name or path.resolve() != path:
                raise ValueError(f"Refusing non-holdout path: {name}")
            if file_md5(path) != digest:
                raise ValueError(f"Validation file changed: {name}")
        if Path(row.image).stem.casefold() != Path(row.mask).stem.casefold():
            raise ValueError("Unpaired validation item")
    return rows


def image_features(rgb, gt, gate=None):
    """RGB is the resized original uint8 image, before model min-max normalization."""
    gt = np.asarray(gt, dtype=bool)
    if rgb.shape != (*gt.shape, 3) or rgb.dtype != np.uint8 or not gt.any() or gt.all():
        raise ValueError("Expected uint8 RGB and a non-degenerate aligned binary foreground")
    hsv = rgb_to_hsv(rgb.astype(np.float64) / 255.0)
    # An 8-bit ratio of exactly 0.20 can be represented slightly below the threshold.
    bright = (hsv[..., 2] > 0.85) & (hsv[..., 1].round(12) < 0.20)
    distance_out = distance_transform_edt(~gt)
    region = distance_out <= 15
    inner = gt & (distance_transform_edt(gt) <= 5)
    outer = ~gt & (distance_out <= 5)
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    result = dict(area=float(gt.mean()), glare=float(bright[region].mean()),
                  contrast=float(abs(gray[inner].mean() - gray[outer].mean())))
    if gate is not None:
        result.update(gate_regions(gate, gt, inner | outer, distance_out > 5))
    return result


def gate_samples(pairs):
    ref = ROOT / "runs" / B2_RUN / "val_failure_features.csv"
    if ref.resolve() != ref or sha256(ref) != B2_FEATURES_SHA256:
        raise ValueError("B2 validation reference changed")
    with ref.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (float(r["dice"]), r["image"]))
    if len(rows) != 145 or {r["image"] for r in rows} != {p.image for p in pairs}:
        raise ValueError("B2 reference differs from the validation split")
    return {rows[rank-1]["image"]: rank for rank in GATE_RANKS}


@torch.inference_mode()
def predict(model, cfg, device, root, pairs, gate_dir=None):
    selected = gate_samples(pairs) if gate_dir is not None else {}
    loader = DataLoader(PolypDataset(root, pairs, augment=False), batch_size=cfg["batch_size"],
                        num_workers=0, shuffle=False, pin_memory=True)
    rows = []
    model.eval()
    for images, labels, names in loader:
        images = images.to(device, non_blocking=True)
        with amp():
            if selected:
                logits, spatial = model(images, return_gate=True)
            else:
                logits = model(images)
        if selected:
            gates = torch.nn.functional.interpolate(spatial.float(), size=labels.shape[-2:],
                                                      mode="bilinear", align_corners=False)
            gates = gates[:, 0].cpu().numpy()
        else:
            gates = [None] * len(names)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits")
        masks = (logits[:, 0].sigmoid() >= cfg["threshold"]).cpu().numpy()
        for name, pred, gt, gate in zip(names, masks, labels[:, 0].numpy().astype(bool),
                                        gates, strict=True):
            with Image.open(root / name) as im:
                rgb = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            fp, fn = int((pred & ~gt).sum()), int((~pred & gt).sum())
            dominant = "FP" if fp > fn else ("FN" if fn > fp else "FP=FN")
            row = dict(image=name, **binary_metrics(pred, gt, cfg["nsd_tolerance_px"]),
                       fp=fp, fn=fn, dominant=dominant, **image_features(np.asarray(rgb), gt, gate))
            rows.append(row)
            if name in selected:
                gate_panel(gate_dir, selected[name], np.asarray(rgb), gt, pred, gate, row)
    return sorted(rows, key=lambda r: (r["dice"], r["image"]))


def summaries(rows):
    result = {}
    for group, items in (("Worst-20", rows[:20]), ("Rest-125", rows[20:]), ("Best-20", rows[-20:])):
        result[group] = {}
        for key in ("dice", "area", "glare", "contrast"):
            values = [r[key] for r in items]
            result[group][key] = (float(np.mean(values)), float(np.median(values)))
    return result


def report_text(rows, checkpoint_sha, split_sha, epoch, baseline="Baseline 2"):
    stats = summaries(rows)
    counts = Counter(row["dominant"] for row in rows[:20])
    lines = [
        f"# {baseline} 验证集失败案例分析",
        "",
        f"按验证 Dice 选中的第 {epoch} 轮。仅使用已登记的 145 对验证样本，逐图重算 mDice 为 "
        f"{np.mean([r['dice'] for r in rows]):.6f}。预测阈值固定为 0.5，输入为 256×256。",
        "",
        "按每张图的 Dice 升序，同分按路径排序。Worst-20 为前 20 张，Rest-125 为其余图片，"
        "Best-20 为最后 20 张，包含在 Rest-125 中。组间比较为描述性统计，无法单独证明因果关系。",
        "",
        "## 组间对比",
        "",
        "每格依次为均值和中位数。面积和反光用百分比表示，差值单位为百分点。对比度用灰度级表示。"
        "最后两列分别从最差组减去其余组和最好组。",
        "",
        "| 特征 | Worst-20 | Rest-125 | Best-20 | 最差 − 其余 | 最差 − 最好 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, title, scale in FEATURES:
        groups = [np.array(group[key]) * scale for group in stats.values()]
        values = [f"{x[0]:.3f} / {x[1]:.3f}" for x in groups]
        for other in groups[1:]:
            delta = groups[0] - other
            values.append(f"{delta[0]:+.3f} / {delta[1]:+.3f}")
        unit = " (%)" if scale == 100 else " (0–255)"
        lines.append(f"| {title}{unit} | " + " | ".join(values) + " |")
    lines.extend([
        "",
        f"Worst-20 中，FP 主导 {counts['FP']} 张，FN 主导 {counts['FN']} 张，"
        f"相同 {counts['FP=FN']} 张。以两类错误像素总数中较多的一类判定主导类型。",
        "",
        "## 验证 Dice 最低的 5 张",
        "",
        "| 文件名 | Dice | 主导 | FP 像素 | FN 像素 | 病灶面积 (%) | 反光 (%) | 边界对比度 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in rows[:5]:
        lines.append(f"| {Path(row['image']).name} | {row['dice']:.6f} | {row['dominant']} | "
                     f"{row['fp']} | {row['fn']} | {100*row['area']:.3f} | "
                     f"{100*row['glare']:.3f} | {row['contrast']:.3f} |")
    lines.extend([
        "",
        "## 测量口径",
        "",
        "- RGB 原图双线性缩放，GT 最近邻缩放。成像特征使用模型归一化前的 8 位图像。",
        "- 面积为 GT 前景像素数除以 65,536。",
        "- 反光占比为 GT 与其向外 15 px 的合并区域中，HSV 满足 V > 0.85 且 S < 0.20 的像素比例。"
        "这是高亮低饱和像素的代理指标。",
        "- 边界对比度为 GT 内侧和外侧各 5 px 环带的平均灰度之差的绝对值。灰度使用 Pillow L，"
        "范围 0–255。距离为像素中心间欧氏距离，环带仅计画面内的像素。",
        "- 明细见 val_failure_features.csv。面积与反光在 CSV 中用 0–1 比例保存。",
        *(gate_text(rows) if "g_edge" in rows[0] else []),
        "",
        f"验证划分 SHA-256 为 {split_sha}。",
        "",
        f"最优权重 SHA-256 为 {checkpoint_sha}。",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    path = args.checkpoint.resolve()
    run = path.parent
    if path.name != "best_model.pth" or run.parent != (ROOT / "runs").resolve():
        parser.error("Expected runs/<formal run>/best_model.pth")
    cfg = load_config(run / "config.yaml")
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    root = (ROOT / "data").resolve()
    labels = {"baseline2": "Baseline 2", "baseline3_dwt": "Baseline 3 · Haar DWT",
              "p3_sfg": "P3 · 语义引导高频门控",
              "p3_no_gate": "P4-A · p3_no_gate（移除双门控）",
              "p3_ll_no_gate": "P4-A · p3_ll_no_gate（四频带，无门控）",
              "p3_ll_spatial": "P4-A · p3_ll_spatial（四频带，仅空间门）",
              "p3_ll_channel": "P4-A · p3_ll_channel（四频带，仅通道门）",
              "p3_with_ll": "P4-A · p3_with_ll（保留 LL）"}
    if (cfg["mode"] not in labels or cfg["smoke"] or cfg["random_init"] or
            (ROOT / cfg["data_root"]).resolve() != root or cfg["threshold"] != 0.5 or
            meta["status"] != "complete" or meta["val_count"] != 145):
        parser.error("Requires a completed pretrained run on the original validation split")
    split_sha = meta["splits_sha256"]["val.csv"]
    if cfg["mode"] in ("baseline3_dwt", *SFG_VARIANTS) and split_sha != LOCKED_SPLITS["val.csv"]:
        parser.error("B3 and SFG variants require the original B2 holdout")
    pairs = read_val(root, split_sha)
    seed_everything(cfg["seed"])
    device = cuda_device()
    checkpoint_sha = sha256(path)
    model = build_model(cfg, device, restore=True)
    epoch, expected_dice = restore_model(model, path, cfg)
    gate_dir = run / "gate_vis" if cfg["mode"] == "p3_sfg" else None
    rows = predict(model, cfg, device, root, pairs, gate_dir)
    if (epoch != meta["best_epoch"] or not math.isclose(expected_dice, meta["best_val_dice"])
            or not math.isclose(np.mean([r["dice"] for r in rows]), expected_dice, abs_tol=1e-6)):
        raise ValueError("Checkpoint or validation Dice mismatch")
    with (run / "failure_cases" / "index.csv").open(encoding="utf-8", newline="") as f:
        expected_worst = list(csv.DictReader(f))
    if ([r["image"] for r in expected_worst] != [r["image"] for r in rows[:20]]
            or sha256(path) != checkpoint_sha):
        raise ValueError("Worst-20 order or weights changed")
    with (run / "val_failure_features.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", *rows[0]])
        writer.writeheader()
        for i, row in enumerate(rows, 1):
            writer.writerow(dict(rank=i, **row))
    text = report_text(rows, checkpoint_sha, split_sha, epoch, labels[cfg["mode"]])
    (run / "val_failure_analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
