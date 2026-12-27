"""Summarize P4-A ablation metrics from five completed run directories."""
import argparse
from decimal import Decimal
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_p3_val import B3_RUN
from scripts.compare_val_subgroups import read_csv, read_run
from src import ROOT
from src.utils.logger import sha256
from src.utils.p2 import B2_RUN, GROUP_LABELS, LOCKED_SPLITS, paired_summary

P3_RUN = "p3_sfg_20261219_161516_787345"
MODELS = ("B2", "B3", "p3_no_gate", "p3_with_ll", "p3_sfg")
SUBSETS = {"Kvasir": 100, "CVC-ClinicDB": 62, "CVC-300": 60,
           "CVC-ColonDB": 380, "ETIS-LaribPolypDB": 196}
AVERAGES = {"同域两集": tuple(SUBSETS)[:2], "外部三集": tuple(SUBSETS)[2:],
            "五集宏平均": tuple(SUBSETS)}
VAL_KEYS = ("dice", "hd95", "nsd")
TEST_KEYS = ("dice", "iou", "hd95", "nsd", "fps", "peak")


def read_test_summary(path):
    """Use equal subset weights and the exact decimal precision of the saved tables."""
    lines = path.read_text(encoding="utf-8-sig").strip().splitlines()
    results = {}
    for line in lines[2:]:
        name, n, *fields = [s.strip() for s in line.strip("|").split("|")]
        if name in results or SUBSETS.get(name) != int(n):
            raise ValueError(f"Unexpected subset or size in {path}")
        values = dict(zip(TEST_KEYS, map(Decimal, fields), strict=True))
        if not all(v.is_finite() and v >= 0 for v in values.values()):
            raise ValueError(f"Invalid metric in {path}")
        results[name] = values
    if results.keys() != SUBSETS.keys():
        raise ValueError(f"Incomplete independent evaluation in {path}")
    for label, names in AVERAGES.items():
        results[label] = {key: sum(results[n][key] for n in names) / len(names)
                          for key in TEST_KEYS if key != "peak"}
    return results


def collect(no_gate_run, with_ll_run):
    val = ROOT / "data/splits/val.csv"
    if val.resolve() != val or sha256(val) != LOCKED_SPLITS["val.csv"]:
        raise ValueError("Unexpected validation manifest")
    names = {r["image"] for r in read_csv(val)}
    runs = (ROOT / "runs" / B2_RUN, ROOT / "runs" / B3_RUN, no_gate_run.resolve(),
            with_ll_run.resolve(), ROOT / "runs" / P3_RUN)
    result = {}
    for label, run in zip(MODELS, runs, strict=True):
        mode = {"B2": "baseline2", "B3": "baseline3_dwt"}.get(label, label)
        cfg, meta, rows = read_run(run, mode)
        if not result:
            ref_cfg, ref_rows, init = cfg, rows, meta["weights_sha256"]
        elif cfg != dict(ref_cfg, mode=mode, exp_name=mode) or meta["weights_sha256"] != init:
            raise ValueError(f"Protocol mismatch in {run.name}")
        stats = paired_summary(ref_rows, rows, names)
        if [s["n"] for s in stats.values()] != [145, 54, 44, 20]:
            raise ValueError("Unexpected validation membership")
        best = max(read_csv(run / "metrics.csv"), key=lambda r: float(r["val_dice"]))
        if int(best["epoch"]) != meta["best_epoch"]:
            raise ValueError(f"Incorrect selected epoch in {run.name}")
        for key in VAL_KEYS:
            if not math.isclose(float(best["val_" + key]), stats["all"][key][1], abs_tol=1e-6):
                raise ValueError(f"Validation {key} does not match {run.name}")
        validation = {k: {metric: s[metric][1] for metric in VAL_KEYS} for k, s in stats.items()}
        result[label] = dict(run=run.name, meta=meta, val=validation, best=best)
    # Only read already published subset means after all five selections are checked.
    for entry in result.values():
        entry["test"] = read_test_summary(ROOT / "runs" / entry["run"] / "test_metrics.md")
    return result


def duration(seconds):
    h, rest = divmod(round(seconds * 10), 36000)
    m, rest = divmod(rest, 600)
    return f"{h}:{m:02}:{rest/10:04.1f}"


def metric_cells(values, keys, signed=False):
    return " | ".join(format(values[k], ("+" if signed else "") + (".3f" if k == "hd95" else ".5f"))
                      for k in keys)


def tables(data):
    base = data["B2"]["meta"]["total_params"]
    lines = ["## 表 1　结构与效率", "",
             "新增参数相对 B2。训练耗时含逐轮验证和保存最优权重，按时、分、秒列出。"
             "显存单位为 GiB。平均 FPS 为五个子集单图同步前向 FPS 的算术均值。", "",
             "| 模型 | 总参数 | 新增参数 | 可训练参数 | 最优轮 / 实跑轮 | 峰值分配 | 峰值保留 | 训练耗时 | 平均 FPS |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, entry in data.items():
        m = entry["meta"]
        fps = entry["test"]["五集宏平均"]["fps"]
        lines.append(f"| {name} | {m['total_params']:,} | {m['total_params'] - base:,} | "
                     f"{m['trainable_params']:,} | {m['best_epoch']} / {m['epochs_completed']} | "
                     f"{m['peak_vram_gb']:.4f} | {m['peak_reserved_gib']:.4f} | "
                     f"{duration(m['training_seconds'])} | {fps:.2f} |")
    lines += ["", "## 表 2　固定验证子集", "",
              "小病灶按面积占比 < 0.07 选取，超低对比度按 GT 内外 5 px 环带灰度差 < 5.5 选取。"
              "B2 Worst-20 对五个模型使用同一名单。全部按图像路径配对。", "",
              "| 验证子集 | N | 模型 | mDice | HD95 (px) | NSD |", "|---|---:|---|---:|---:|---:|"]
    for (key, label), n in zip(GROUP_LABELS.items(), (145, 54, 44, 20), strict=True):
        for name, entry in data.items():
            lines.append(f"| {label} | {n} | {name} | {metric_cells(entry['val'][key], VAL_KEYS)} |")
    lines += ["", "## 表 3　五个测试子集及宏平均", "",
              "同域两集为 Kvasir 与 CVC-ClinicDB，外部三集为 CVC-300、CVC-ColonDB 和 ETIS。"
              "均值按子集等权，基于各次正式评测表的保存精度计算。", "",
              "| 测试范围 | 模型 | mDice | mIoU | HD95 (px) | NSD |", "|---|---|---:|---:|---:|---:|"]
    for key in (*SUBSETS, *AVERAGES):
        for name, entry in data.items():
            lines.append(f"| {key} | {name} | {metric_cells(entry['test'][key], TEST_KEYS[:4])} |")
    lines += ["", "## 组件净变化", "",
              "双门控取 p3_sfg 减 p3_no_gate，去 LL 取 p3_sfg 减 p3_with_ll。"
              "HD95 为负表示距离改善，mDice 和 NSD 为正表示改善。先求差再舍入。", "",
              "| 范围 | 对照项 | ΔmDice | ΔHD95 (px) | ΔNSD |", "|---|---|---:|---:|---:|"]
    for section, labels in (("val", GROUP_LABELS), ("test", {k: k for k in (*SUBSETS, *AVERAGES)})):
        for key, display in labels.items():
            full = data["p3_sfg"][section][key]
            for label, variant in (("双门控", "p3_no_gate"), ("去 LL", "p3_with_ll")):
                ref = data[variant][section][key]
                diff = {k: full[k] - ref[k] for k in VAL_KEYS}
                lines.append(f"| {display} | {label} | {metric_cells(diff, VAL_KEYS, True)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no_gate_run", type=Path, required=True)
    parser.add_argument("--with_ll_run", type=Path, required=True)
    args = parser.parse_args()
    print(tables(collect(args.no_gate_run, args.with_ll_run)))
