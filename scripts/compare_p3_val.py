"""Locked B2/B3/P3 validation-only comparison, with no model or test inference."""
import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ROOT
from scripts.compare_val_subgroups import read_csv, read_run
from src.utils.logger import sha256
from src.utils.p2 import B2_RUN, GROUP_LABELS, LOCKED_SPLITS, paired_summary, validation_groups

B3_RUN = "baseline3_dwt_20261219_125441_057731"
B3_DIGEST = "0b74387c2074236893a90314b4abe6ffedb78e286c7eff4845a61c4ee2e52178"
METRICS = ("dice", "iou", "hd95", "nsd")
LABELS = ("B2", "B3", "P3")


def checked_rows(p3):
    val = ROOT / "data" / "splits" / "val.csv"
    if val.resolve() != val or sha256(val) != LOCKED_SPLITS["val.csv"]:
        raise ValueError("Validation manifest differs from locked B2")
    names = {r["image"] for r in read_csv(val)}
    if len(names) != 145 or any(not n.startswith("TrainDataset/images/") for n in names):
        raise ValueError("Unexpected validation IDs")
    runs = (ROOT / "runs" / B2_RUN, ROOT / "runs" / B3_RUN, p3)
    if sha256(runs[1] / "val_failure_features.csv") != B3_DIGEST:
        raise ValueError("The B3 reference changed")
    rows = []
    for run, mode in zip(runs, ("baseline2", "baseline3_dwt", "p3_sfg"), strict=True):
        cfg, meta, current = read_run(run, mode)
        if not rows:
            reference, init = cfg, meta["weights_sha256"]
        elif cfg != dict(reference, exp_name=mode, mode=mode) or meta["weights_sha256"] != init:
            raise ValueError(f"Different configuration or pretrained weights at {run.name}")
        if len(current) != len(names) or {r["image"] for r in current} != names:
            raise ValueError(f"Repeated or missing validation IDs in {run.name}")
        if current != sorted(current, key=lambda r: (float(r["dice"]), r["image"])):
            raise ValueError("Expected Dice ordering")
        for row in current:
            fp, fn = int(row["fp"]), int(row["fn"])
            if row["dominant"] != ("FP" if fp > fn else "FN" if fn > fp else "FP=FN"):
                raise ValueError("Incorrect FP/FN label")
        best = max(read_csv(run / "metrics.csv"), key=lambda r: float(r["val_dice"]))
        if int(best["epoch"]) != meta["best_epoch"]:
            raise ValueError(f"Unexpected validation epoch for {run.name}")
        for key in METRICS:
            if not math.isclose(fmean(float(r[key]) for r in current), float(best["val_" + key]),
                                rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"{key} does not match the selected epoch of {run.name}")
        rows.append(current)
    return rows, names


def pair_rows(rows, names):
    b2, b3, p3 = rows
    base = paired_summary(b2, b3, names)
    new = paired_summary(b2, p3, names)
    indices = [{r["image"]: r for r in model} for model in rows]
    groups = validation_groups({n: {k: float(r[k]) for k in ("area", "contrast", "dice")}
                                for n, r in indices[0].items()})
    if [len(v) for v in groups.values()] != [145, 54, 44, 20]:
        raise ValueError("Validation subgroup membership changed")
    records = []
    for n in groups["all"]:
        record = dict(image=n, area=indices[0][n]["area"], contrast=indices[0][n]["contrast"])
        record.update({k: int(n in ids) for k, ids in groups.items() if k != "all"})
        for label, index in zip(("b2", "b3", "p3"), indices, strict=True):
            for k in ("rank", *METRICS, "fp", "fn", "dominant"):
                record[f"{label}_{k}"] = index[n][k]
        for k in (*METRICS, "fp", "fn"):
            record["delta_" + k] = float(record["p3_" + k]) - float(record["b2_" + k])
        records.append(record)
    comparisons = {}
    for key, ids in groups.items():
        values = dict(n=len(ids), improved=new[key]["improved"],
                      median_delta_dice=new[key]["median_delta_dice"])
        for metric in ("dice", "hd95", "nsd"):
            first, second, _ = base[key][metric]
            third = new[key][metric][1]
            values[metric] = [first, second, third, third - first, third - second]
        comparisons[key] = values
    return records, comparisons, indices, groups


def error_counts(indices, groups):
    # Keep the own-model tails separate from the same-image comparisons.
    counts = {}
    for label, size, fixed in (("各自 Worst-5", 5, None), ("各自 Worst-20", 20, None),
                               ("固定 B3 Worst-5", 5, list(indices[1])[:5]),
                               ("固定 B2 Worst-20", 20, groups["b2_worst20"]),
                               ("全验证集", 145, groups["all"])):
        counts[label] = {}
        for model, table in zip(LABELS, indices, strict=True):
            subset = [table[name] for name in (fixed or list(table)[:size])]
            freq = Counter(r["dominant"] for r in subset)
            counts[label][model] = dict(fp=freq["FP"], fn=freq["FN"], tied=freq["FP=FN"],
                                        fp_pixels=sum(int(r["fp"]) for r in subset),
                                        fn_pixels=sum(int(r["fn"]) for r in subset))
    return counts


def tables(stats, errors):
    lines = ["| 子集 | N | 指标 | B2 | B3 | P3 | P3 − B2 | P3 − B3 |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for key, group in stats.items():
        for metric, label, digits in (("dice", "mDice", 5), ("hd95", "HD95 (px)", 3),
                                      ("nsd", "NSD", 5)):
            nums = [f"{x:.{digits}f}" if i < 3 else f"{x:+.{digits}f}"
                    for i, x in enumerate(group[metric])]
            lines.append(f"| {GROUP_LABELS[key]} | {group['n']} | {label} | " + " | ".join(nums) + " |")
    lines.extend(["", "| 子集 | P3 相对 B2 的 Dice 提高图数 | 逐图 ΔDice 中位数 |",
                  "|---|---:|---:|"])
    for key, group in stats.items():
        lines.append(f"| {GROUP_LABELS[key]} | {group['improved']}/{group['n']} | "
                     f"{group['median_delta_dice']:+.5f} |")
    lines += ["", "### 错误主导类型", "",
              "按每张图的 FP 与 FN 像素数比较。各格依次为 FP 主导、FN 主导、两者相同的图数。"
              "各自最差组的图像名单可以不同，固定组按同一批图像比较。", "",
              "| 范围 | B2 | B3 | P3 |", "|---|---:|---:|---:|"]
    for label, entry in errors.items():
        vals = [f"{r['fp']} / {r['fn']} / {r['tied']}" for r in entry.values()]
        lines.append("| " + " | ".join([label, *vals]) + " |")
    lines += ["", "以下为相同图像上累计的 FP / FN 像素数，使用统一的 256×256 网格。", "",
              "| 范围 | B2 | B3 | P3 |", "|---|---:|---:|---:|"]
    for label, entry in errors.items():
        if label.startswith("各自"):
            continue
        vals = [f"{r['fp_pixels']:,} / {r['fn_pixels']:,}" for r in entry.values()]
        lines.append("| " + " | ".join([label, *vals]) + " |")
    return "\n".join(lines)


def scatter(path, records, stats):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "mpl"))
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 7.5), facecolor="white")
    ink, muted, up, down = "#163349", "#466174", "#007c6b", "#ba4626"
    fig.text(.045, .928, "Paired validation Dice    /    B2 vs P3", color=ink, fontsize=19, weight="bold")
    fig.text(.045, .874, "One point per image   ·   Locked validation split   ·   Dotted line = equal Dice",
             color=muted, fontsize=11)
    fig.text(.60, .925, "●  P3 higher", fontsize=11, color=up)
    fig.text(.73, .925, "×  P3 lower", fontsize=11, color=down)
    fig.text(.86, .925, "■  Equal", fontsize=11, color=muted)
    labels = ("All validation images", "Small lesions", "Very low contrast", "B2 Worst-20")
    for i, (key, group) in enumerate(stats.items()):
        left = .046 + .241 * i
        subset = [r for r in records if key == "all" or r[key]]
        fig.text(left, .79, labels[i], ha="left", fontsize=12, color=ink, weight="bold")
        fig.text(left, .747, f"n = {len(subset)}     ΔmDice {group['dice'][3]:+.5f}",
                 color=muted, fontsize=10.5)
        for j, low in enumerate([0, .8]):
            ax = fig.add_axes([left, .37 if not j else .083, .207, .341 if not j else .222])
            ax.set_aspect("equal", adjustable="box")
            ax.plot([low, 1], [low, 1], ls=":", lw=1.2, color=muted, zorder=0)
            visible = [r for r in subset if min(float(r['b2_dice']), float(r['p3_dice'])) >= low]
            for direction, color, marker in ((1, up, "o"), (-1, down, "x"), (0, muted, "s")):
                pts = [r for r in visible if (r["delta_dice"] > 0) - (r["delta_dice"] < 0) == direction]
                ax.scatter([float(r["b2_dice"]) for r in pts], [float(r["p3_dice"]) for r in pts],
                           s=17, marker=marker, color=color, linewidths=.9, alpha=.72)
            ticks = [0, .25, .5, .75, 1] if not j else [.8, .9, 1]
            pad = .022 * (1-low)
            ax.set(xticks=ticks, yticks=ticks, xlim=(low-pad, 1+pad), ylim=(low-pad, 1+pad))
            ax.tick_params(labelsize=8, colors=muted, length=0)
            ax.grid(color="#d0dbe0", alpha=.55, linewidth=.65)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color("#b6cad5")
            if i == 0:
                ax.set_ylabel("P3 Dice", color=muted)
            if j:
                ax.set_title(f"Both ≥ 0.80   ·   n = {len(visible)}", fontsize=9, color=muted)
                ax.set_xlabel("B2 Dice", color=muted)
    fig.savefig(path, dpi=155)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p3_run", type=Path, required=True)
    p3 = parser.parse_args().p3_run.resolve()
    rows, names = checked_rows(p3)
    records, stats, indices, groups = pair_rows(rows, names)
    errors = error_counts(indices, groups)
    with (p3 / "B2_P3_val_paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = "\n".join([
        "# B2、B3、P3 验证集配对分析", "",
        f"运行依次为 `{B2_RUN}`、`{B3_RUN}`、`{p3.name}`。",
        f"验证集 SHA-256 为 `{LOCKED_SPLITS['val.csv']}`。", "",
        "同一文件名逐图配对，用未舍入值计算差值。HD95 越低越好，NSD 容差 2 px。"
        "小病灶按面积占比 < 0.07、超低对比度按内外 5 px 环灰度差 < 5.5 划分。两组重叠 18 张。"
        "B2 Worst-20 固定取 B2 最低分的 20 张。", "",
        tables(stats, errors), "",
        "CSV 中 delta 字段为 P3 减 B2。散点图下排为高分区域放大图。"
        "三个模型都由同一验证集选模，B2 Worst-20 的差值还可能受回归均值影响。", "",
    ])
    (p3 / "b2_b3_p3_val_subgroups.md").write_text(report, encoding="utf-8")
    (p3 / "b2_b3_p3_val_subgroups.json").write_text(
        json.dumps(dict(stats=stats, errors=errors), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8")
    scatter(p3 / "B2_P3_val_paired.png", records, stats)
    print(report)


if __name__ == "__main__":
    main()
