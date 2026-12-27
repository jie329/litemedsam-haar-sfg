"""Pair B2 and B3 validation CSVs. No inference and no test-set access."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ROOT
from src.utils.logger import load_config, sha256
from src.utils.p2 import (B2_FEATURES_SHA256, B2_RUN, GROUP_LABELS, LOCKED_SPLITS,
                          paired_summary)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_run(run, mode):
    if run.parent != (ROOT / "runs").resolve():
        raise ValueError("Expected an experiment in runs/")
    cfg = load_config(run / "config.yaml")
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if (cfg["mode"] != mode or cfg["smoke"] or cfg["random_init"]
            or meta["status"] != "complete" or meta["splits_sha256"] != LOCKED_SPLITS
            or not meta["train_augment"] or meta["val_augment"]):
        raise ValueError(f"{run.name}: not a completed, locked {mode} run")
    feature_path = run / "val_failure_features.csv"
    if feature_path.resolve() != feature_path:
        raise ValueError("Unexpected redirected feature file")
    if mode == "baseline2" and sha256(feature_path) != B2_FEATURES_SHA256:
        raise ValueError("The reference B2 feature CSV changed")
    return cfg, meta, read_csv(feature_path)


def compare(run3):
    run2 = ROOT / "runs" / B2_RUN
    val = ROOT / "data" / "splits" / "val.csv"
    if val.resolve() != val or sha256(val) != LOCKED_SPLITS["val.csv"]:
        raise ValueError("Unexpected validation split")
    names = {r["image"] for r in read_csv(val)}
    if len(names) != 145 or any(not n.startswith("TrainDataset/images/") for n in names):
        raise ValueError("Expected the 145 locked validation filenames")
    cfg2, meta2, rows2 = read_run(run2, "baseline2")
    cfg3, meta3, rows3 = read_run(run3, "baseline3_dwt")
    if (cfg3 != dict(cfg2, exp_name="baseline3_dwt", mode="baseline3_dwt")
            or meta2["weights_sha256"] != meta3["weights_sha256"]):
        raise ValueError("Training configurations or initial checkpoints differ")
    stats = paired_summary(rows2, rows3, names)
    for i, (run, meta) in enumerate(((run2, meta2), (run3, meta3))):
        best = max(read_csv(run / "metrics.csv"), key=lambda row: float(row["val_dice"]))
        if int(best["epoch"]) != meta["best_epoch"]:
            raise ValueError("Best epoch is inconsistent with validation logs")
        for field in ("dice", "hd95", "nsd"):
            if not math.isclose(float(best["val_" + field]), stats["all"][field][i], abs_tol=1e-6):
                raise ValueError(f"{run.name} validation mismatch for {field}")
    return stats


def markdown(run3, stats):
    lines = [
        "# B2 与 B3 的配对验证结果",
        "",
        f"B2 运行目录为 `{B2_RUN}`，B3 为 `{run3.name}`。",
        "",
        "按 val.csv 原图路径配对。以下差值均为 B3 减 B2，基于未舍入的逐图指标计算。"
        "mDice、NSD 越高越好，HD95 越低越好，距离单位为像素，NSD 容差为 2 px。",
        "",
        "| 验证子集 | N | B2 mDice | B3 mDice | ΔmDice | B2 HD95 | B3 HD95 | ΔHD95 | B2 NSD | B3 NSD | ΔNSD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in stats.items():
        cells = [GROUP_LABELS[label], str(row["n"])]
        for metric in ("dice", "hd95", "nsd"):
            first, second, delta = row[metric]
            digits = 3 if metric == "hd95" else 5
            cells.extend([f"{first:.{digits}f}", f"{second:.{digits}f}", f"{delta:+.{digits}f}"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "| 验证子集 | Dice 提高的图数 | 逐图 ΔDice 中位数 |", "|---|---:|---:|"])
    for label, row in stats.items():
        lines.append(f"| {GROUP_LABELS[label]} | {row['improved']}/{row['n']} | "
                     f"{row['median_delta_dice']:+.5f} |")
    lines.extend([
        "",
        "小病灶按 GT 面积占比 < 0.07 选取。超低对比度按内外 5 px 环带平均灰度差的绝对值 < 5.5 "
        "选取。两组可重叠。Worst-20 固定为 B2 验证 Dice 最低的 20 张，同分按路径排序。",
        "",
        "两个模型均由这 145 张图选模。Worst-20 按 B2 的低分筛选，差值可能受回归均值影响。"
        "单次实验测得的是整套 DWT 残差头的变化，不能单独区分小波和新增卷积容量的作用。",
        "",
        f"验证集 SHA-256 为 `{LOCKED_SPLITS['val.csv']}`。",
    ])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--b3_run", type=Path, required=True)
    run3 = p.parse_args().b3_run.resolve()
    stats = compare(run3)
    report = markdown(run3, stats)
    (run3 / "b2_vs_b3_val_subgroups.md").write_text(report, encoding="utf-8")
    (run3 / "b2_vs_b3_val_subgroups.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
