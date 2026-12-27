"""Offline P5 report from locked runs and a separate local hardware measurement.

No model inference, raw images, or choices based on test metrics.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import fmean, median, stdev
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab.pipeline import check_results, identity, validate_training, verify
from colab.run_queue_colab import UPSTREAM, WEIGHT, check_splits
from colab.storage import read, sha
from scripts.benchmark_p5 import MODES, PROTOCOL
from scripts.summarize_p4b import (METRICS, POOLS, SCOPES, aggregate, holm, read_images,
                                   signed_rank)
from src import ROOT
from src.p5 import MOBILE_MODES, PRANET_SHA256, SEEDS, SOTA_MODES, STAGES
from src.utils.logger import load_config
from src.utils.p2 import LOCKED_SPLITS

REFERENCE = "p3_with_ll_20261219_185532_470926"
# P4-A and P4-B audited seed-42 reference, no new evaluation or model selection.
REFERENCE_HASHES = {
    "best_model.pth": "876a6c2588c5c6f7b22c3b0a132e2fca7e089080baf973fc050e0d22f91d8c1a",
    "config.yaml": "176fc7969a242c119641790650239beadf0165eb96cc8c9d4b8caa04e3bd3d4e",
    "test_per_image.csv": "faa5172b20ce4bf57f5d0fc70c98ce34d0f847bad5283e27671b04e7d69171ab",
}
C, D = MOBILE_MODES
COMPARATORS = ("p3_with_ll", *SOTA_MODES)


def validate_reference(folder):
    if folder.name != REFERENCE or any(sha(folder / k) != v for k, v in REFERENCE_HASHES.items()):
        raise ValueError("Expected the audited p3_with_ll seed-42 reference")
    meta = read(folder / "meta.json")
    required = dict(seed=42, train_count=1305, val_count=145, status="complete", synthetic=False,
                    selection="max val_dice", p0_audit="checked", splits_sha256=LOCKED_SPLITS,
                    weights_sha256=WEIGHT, medsam_commit=UPSTREAM, train_augment=True, val_augment=False)
    with (folder / "metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["val_dice"]))
    if (any(meta.get(k) != v for k, v in required.items()) or len(rows) != 44
            or int(best["epoch"]) != meta["best_epoch"] or meta["best_epoch"] != 34
            or float(best["val_dice"]) != meta["best_val_dice"]):
        raise ValueError("Reference validation protocol mismatch")
    return best


def validate_benchmark(profile):
    if ("RTX 4060" not in profile["gpu"] or "4060 Ti" in profile["gpu"]
            or profile["protocol"] != PROTOCOL or set(profile["models"]) != set(MODES)):
        raise ValueError("Need the unified RTX 4060 synthetic benchmark")
    for row in profile["models"].values():
        values = [row[k] for k in ("total_params", "trainable_params", "gflops", "fps", "peak_allocated_gib")]
        if (len(row["samples"]) != PROTOCOL["repeats"] or median(row["samples"]) != row["fps"]
                or not all(math.isfinite(x) and x > 0 for x in [*values, *row["samples"]])):
            raise ValueError("Invalid benchmark record")


def load_runs(base, reference, profile):
    """Validate every training receipt before aggregating test results."""
    check_splits(ROOT)
    validate_benchmark(profile)
    package = dict(project_commit=profile["commit"], medsam_commit=UPSTREAM, data_sha256=PRANET_SHA256)
    entries = [(reference, validate_reference(reference))]
    for names in STAGES.values():
        for name in names:
            folder = base / name
            expected = identity(name, package)
            verify(folder, "DONE.json", expected)
            entries.append((folder, validate_training(ROOT, folder, expected)))

    runs = {}
    keys = None
    for folder, best in entries:
        cfg, meta = load_config(folder / "config.yaml"), read(folder / "meta.json")
        mode, seed = cfg["mode"], cfg["seed"]
        if any(meta[k] != profile["models"][mode][k] for k in ("total_params", "trainable_params")):
            raise ValueError(f"Parameter count changed for {mode}")
        check_results(folder)
        images = read_images(folder / "test_per_image.csv")
        if keys is None:
            keys = set(images)
        if images.keys() != keys or (mode, seed) in runs:
            raise ValueError("Mismatched images or duplicate experiment")
        val = {k: float(best["val_" + k]) for k in METRICS}
        if not all(math.isfinite(v) and 0 <= v <= (math.hypot(256, 256) if k == "hd95" else 1)
                   for k, v in val.items()):
            raise ValueError("Invalid validation metrics")
        runs[mode, seed] = dict(images=images, scores={"Val": val, **aggregate(images)})
    return runs


def mobile_summary(runs):
    rows = []
    for scope in SCOPES:
        for mode in MOBILE_MODES:
            for k in METRICS:
                values = [runs[mode, seed]["scores"][scope][k] for seed in SEEDS]
                rows.append(dict(scope=scope, mode=mode, metric=k, s42=values[0], s123=values[1],
                                 s2026=values[2], mean=fmean(values), std=stdev(values)))
    return rows


def paired_tests(runs):
    """Average seeds per image, then D minus C. One Holm family across 7 pools x 2 metrics."""
    keys = sorted(runs[C, 42]["images"])
    if not keys or any(runs[m, seed]["images"].keys() != set(keys) for m in MOBILE_MODES for seed in SEEDS):
        raise ValueError("Unpaired MobileSAM image keys")
    means = {m: np.mean([[runs[m, s]["images"][key] for key in keys] for s in SEEDS], axis=0)
             for m in MOBILE_MODES}
    delta = means[D] - means[C]
    rows = []
    for scope, members in POOLS.items():
        subset = np.array([s in members for s, _ in keys])
        for k in ("dice", "hd95"):
            test = signed_rank(delta[subset, METRICS.index(k)])
            rows.append(dict(scope=scope, metric=k, **test))
    for row, p in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = p
    return rows


def csv_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(out, runs, profile):
    stats, pairs = mobile_summary(runs), paired_tests(runs)
    out.mkdir(parents=True, exist_ok=True)
    csv_table(out / "mobile_seeds.csv", stats)
    csv_table(out / "mobile_paired.csv", pairs)
    lines = ["# P5 同协议对照", "", f"源版本 `{profile['commit']}`。固定划分 42，按验证 Dice 选模。",
             "子集均值等权。HD95 以像素计，NSD 容差 2 px。", "",
             "## MobileSAM 三种子均值 ± 样本标准差", "",
             "|范围|模型|mDice|mIoU|HD95|NSD|", "|---|---|---:|---:|---:|---:|"]
    for scope in SCOPES:
        for mode in MOBILE_MODES:
            values = [f"{r['mean']:.5f} ± {r['std']:.5f}" for r in stats
                      if r["scope"] == scope and r["mode"] == mode]
            lines.append("|" + "|".join([scope, mode, *values]) + "|")
    lines += ["", "## D − C 配对双侧 Wilcoxon", "",
              "每图先取三种子均值。合并范围逐图等权，14 次检验统一 Holm 校正。"
              "正 Dice 差或负 HD95 差表示 D 较优。图像配对不等同于独立患者配对。", "",
              "|范围|指标|图数|非零|中位差|W|p|Holm p|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in pairs:
        lines.append("|{scope}|{metric}|{n}|{nonzero}|{median:.6f}|{w:.4g}|{p:.6g}|{p_holm:.6g}|".format(**r))
    lines += ["", "## 同协议基线与锁定主模型，均为 seed 42", "",
              f"主模型沿用已审计的 `{REFERENCE}`，其余三组为 P5 同协议实现。", "",
              "|范围|模型|mDice|mIoU|HD95|NSD|", "|---|---|---:|---:|---:|---:|"]
    comparisons = []
    for scope in SCOPES:
        for mode in COMPARATORS:
            row = runs[mode, 42]["scores"][scope]
            lines.append(f"|{scope}|{mode}|" + "|".join(f"{row[k]:.5f}" for k in METRICS) + "|")
            speed = profile["models"][mode]
            comparisons.append(dict(scope=scope, mode=mode, seed=42, **row,
                                    **{k: v for k, v in speed.items() if k != "samples"}))
    csv_table(out / "same_protocol.csv", comparisons)
    lines += ["", "## 本地结构效率", "",
              f"{profile['gpu']}，PyTorch {profile['torch']}，CUDA {profile['cuda']}。"
              "预训练初始化，合成 256² 输入，FP16 AMP，batch 1。"
              "预热 20 次，逐图同步，取 3 轮各 50 次纯前向 FPS 中位数。"
              "FLOPs 为 PyTorch 已覆盖算子的估算值，每乘加计 2 次。", "",
              "|模型|总参数|可训练|GFLOPs|FPS|峰值分配 GiB|", "|---|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        lines.append(f"|{mode}|" + ("{total_params:,}|{trainable_params:,}|{gflops:.3f}|"
                                    "{fps:.2f}|{peak_allocated_gib:.4f}|").format(**profile["models"][mode]))
    (out / "P5_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs_colab")
    parser.add_argument("--reference", type=Path, default=ROOT / "runs" / REFERENCE)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "outputs/p5/rtx4060.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/p5")
    args = parser.parse_args()
    profile = read(args.benchmark)
    runs = load_runs(args.runs, args.reference, profile)
    report(args.out, runs, profile)
    print(args.out / "P5_RESULTS.md")


if __name__ == "__main__":
    main()
