"""P4-B. Aggregate nine locked runs without inference or test-image inspection."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import fmean, median, stdev
import sys

import numpy as np
import scipy
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_val_subgroups import read_csv
from scripts.summarize_p4a import SUBSETS, AVERAGES, duration, read_test_summary
from src import ROOT, WEIGHTS
from src.utils.logger import load_config, sha256
from src.utils.p2 import LOCKED_SPLITS

MODELS = {"B2": "baseline2_lora", "p3_sfg": "p3_sfg", "p3_with_ll": "p3_with_ll"}
SEEDS = (42, 123, 2026)
METRICS = ("dice", "iou", "hd95", "nsd")
PAIRS = (("p3_sfg", "B2"), ("p3_with_ll", "B2"), ("p3_with_ll", "p3_sfg"))
SCOPES = ("Val", *SUBSETS, *AVERAGES)
POOLS = {**{s: (s,) for s in SUBSETS}, "外部三集": AVERAGES["外部三集"],
         "全五集": tuple(SUBSETS)}


def read_images(path, sizes=SUBSETS):
    """Return full-precision values keyed by subset AND relative path. Never pair by row."""
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["subset", "image", *METRICS]:
            raise ValueError(f"Wrong columns in {path}")
        for r in reader:
            key = r["subset"], r["image"]
            if not key[1] or key in values:
                raise ValueError(f"Invalid or duplicate image key in {path}")
            x = np.array([float(r[k]) for k in METRICS])
            if not np.isfinite(x).all() or (x < 0).any() or (x[[0, 1, 3]] > 1).any():
                raise ValueError(f"Invalid metric in {path}")
            values[key] = x
    if Counter(s for s, _ in values) != sizes:
        raise ValueError(f"Incomplete evaluation in {path}")
    return values


def aggregate(images):
    """Compute dataset means first, then give datasets equal weight within a run."""
    results = {}
    for subset in SUBSETS:
        vals = [row for (s, _), row in images.items() if s == subset]
        results[subset] = dict(zip(METRICS, map(fmean, zip(*vals, strict=True)), strict=True))
    for scope, subsets in AVERAGES.items():
        results[scope] = {k: fmean(results[s][k] for s in subsets) for k in METRICS}
    return results


def read_runs(paths):
    """Validate all nine val-selected epochs before reading any per-image test metric."""
    for name, digest in LOCKED_SPLITS.items():
        if sha256(ROOT / "data/splits" / name) != digest:
            raise ValueError("Locked split mismatch")
    runs = {}
    official = sha256(WEIGHTS)
    for path in paths:
        path = path.resolve()
        if path.parent != ROOT / "runs":
            raise ValueError("Expected a run directory in runs/")
        cfg = load_config(path / "config.yaml")
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        seed = cfg["seed"]
        name = "B2" if cfg["mode"] == "baseline2" else cfg["mode"]
        if name not in MODELS or seed not in SEEDS or (name, seed) in runs:
            raise ValueError(f"Unsupported or duplicate model/seed in {path.name}")
        base = MODELS[name]
        expected = dict(load_config(ROOT / "configs" / f"{base}.yaml"), smoke=False, random_init=False)
        if seed != 42:
            expected.update(seed=seed, split_seed=42, exp_name=f"{base}_s{seed}")
            if meta.get("platform") == "Linux" and meta.get("num_workers") == 2:
                from colab.pipeline import identity, verify
                from colab.storage import read
                binding = read(path / "DONE.json")["identity"]
                verify(path, "DONE.json", identity(expected["exp_name"], binding))
                expected["num_workers"] = 2
        if (cfg != expected or meta["seed"] != seed or meta.get("split_seed", seed) != 42
                or meta["status"] != "complete" or meta["selection"] != "max val_dice"
                or meta["train_count"] != 1305 or meta["val_count"] != 145
                or meta["splits_sha256"] != LOCKED_SPLITS or meta["weights_sha256"] != official
                or not meta["train_augment"] or meta["val_augment"] or meta["p0_audit"] != "checked"):
            raise ValueError(f"Protocol mismatch in {path.name}")
        rows = read_csv(path / "metrics.csv")
        best = max(rows, key=lambda r: float(r["val_dice"]))
        if (int(best["epoch"]) != meta["best_epoch"] or len(rows) != meta["epochs_completed"]
                or float(best["val_dice"]) != meta["best_val_dice"]
                or abs(meta["reloaded_val_dice"] - meta["best_val_dice"]) > 1e-6):
            raise ValueError(f"Invalid validation selection in {path.name}")
        val = {k: float(best["val_" + k]) for k in METRICS}
        runs[name, seed] = dict(path=path, meta=meta, scores={"Val": val},
                                checkpoint=sha256(path / "best_model.pth"),
                                config=sha256(path / "config.yaml"))
    order = [(name, seed) for name in MODELS for seed in SEEDS]
    if runs.keys() != set(order):
        raise ValueError("Expected all nine distinct model/seed combinations")
    runs = {key: runs[key] for key in order}
    reference = None
    for entry in runs.values():
        path = entry["path"]
        images = read_images(path / "test_per_image.csv")
        if reference is None:
            reference = images.keys()
        if images.keys() != reference:
            raise ValueError("Unpaired test image keys across runs")
        entry["images"] = images
        entry["scores"].update(aggregate(images))
        saved = read_test_summary(path / "test_metrics.md")
        for subset in SUBSETS:
            for k in METRICS:
                tol = .0005 if k == "hd95" else .000005
                if abs(float(saved[subset][k]) - entry["scores"][subset][k]) > tol + 1e-12:
                    raise ValueError(f"{path.name} disagrees with its registered table")
    return runs


def summarize(runs):
    stats = {}
    for scope in SCOPES:
        for name in MODELS:
            for k in METRICS:
                values = [runs[name, s]["scores"][scope][k] for s in SEEDS]
                stats[scope, name, k] = dict(zip(("s42", "s123", "s2026"), values, strict=True),
                                             mean=fmean(values), sd=stdev(values))
    return stats


def signed_rank(deltas):
    # Suppress artificial rank differences at machine precision, especially tied HD95.
    d = np.round(np.asarray(deltas, dtype=float), 12)
    if not d.size or not np.isfinite(d).all():
        raise ValueError("Expected finite paired differences")
    n = int(np.count_nonzero(d))
    if not n:
        return dict(n=len(d), nonzero=0, median=0., w=0., p=1.)
    result = wilcoxon(d, zero_method="wilcox", correction=False, alternative="two-sided",
                      method="auto")
    return dict(n=len(d), nonzero=n, median=float(median(d)), w=float(result.statistic),
                p=float(result.pvalue))


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.] * len(order)
    last = 0.
    for i, j in enumerate(order):
        last = min(1., max(last, pvalues[j] * (len(order) - i)))
        adjusted[j] = last
    return adjusted


def compare(runs):
    """Pool images, not seed observations. Positive differences mean higher metric values."""
    keys = sorted(runs["B2", 42]["images"])
    if any(entry["images"].keys() != set(keys) for entry in runs.values()):
        raise ValueError("Unpaired test image keys across runs")
    means = {m: np.mean([[runs[m, s]["images"][key] for key in keys] for s in SEEDS], axis=0)
             for m in MODELS}
    results = {}
    for group, subsets in POOLS.items():
        keep = np.array([s in subsets for s, _ in keys])
        for a, b in PAIRS:
            for k in ("dice", "hd95"):
                j = METRICS.index(k)
                results[group, a, b, k] = signed_rank(means[a][keep, j] - means[b][keep, j])
    for row, p in zip(results.values(), holm([v["p"] for v in results.values()]), strict=True):
        row["p_holm"] = p
    return results


def write_summary(out, stats):
    with (out / "multiseed_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "model", "metric", "seed_42", "seed_123", "seed_2026", "mean", "std"])
        for key, row in stats.items():
            writer.writerow([*key, *(row[k] for k in ("s42", "s123", "s2026", "mean", "sd"))])


def mean_sd(row, k):
    digits = 3 if k == "hd95" else 5
    return f"{row['mean']:.{digits}f} ± {row['sd']:.{digits}f}"


def run_table(runs):
    lines = ["## 表 1　正式运行与验证选模", "",
             "每行列出该种子独立按验证 mDice 选定的模型。测试列均为 mDice，峰值为分配 / 保留显存，单位 GiB。"
             "耗时按时、分、秒列出，包含逐轮训练、验证和保存最优权重。", "",
             "| 模型 | 种子 | 运行 ID | 最优 / 实跑 | Val | Kvasir | ClinicDB | CVC-300 | ColonDB | ETIS | 外部三集 | 五集宏平均 | 峰值 | 耗时 | 权重 SHA-256 |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for (name, seed), entry in runs.items():
        meta = entry["meta"]
        dice = [f"{entry['scores'][s]['dice']:.5f}" for s in ("Val", *SUBSETS, "外部三集", "五集宏平均")]
        cells = [name, str(seed), f"`{entry['path'].name}`",
                 f"{meta['best_epoch']} / {meta['epochs_completed']}", *dice,
                 f"{meta['peak_vram_gb']:.4f} / {meta['peak_reserved_gib']:.4f}",
                 duration(meta["training_seconds"]), f"`{entry['checkpoint']}`"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main_table(stats):
    lines = ["## 表 2　三种子均值 ± 样本标准差", "",
             "每次先在各子集内逐图等权，再对同域两集、外部三集和全五集分别按子集等权。"
             "最后对 42、123、2026 三个训练种子求均值和样本标准差（ddof=1）。"
             "同域为 Kvasir、CVC-ClinicDB，外部为 CVC-300、CVC-ColonDB、ETIS。", "",
             "| 范围 | 模型 | mDice ↑ | mIoU ↑ | HD95 (px) ↓ | NSD @ 2 px ↑ |",
             "|---|---|---:|---:|---:|---:|"]
    counts = {"Val": 145, **SUBSETS}
    for scope in SCOPES:
        label = f"{scope} ({counts[scope]})" if scope in counts else scope
        for model in MODELS:
            vals = [mean_sd(stats[scope, model, k], k) for k in METRICS]
            lines.append("| " + " | ".join([label, model, *vals]) + " |")
    return "\n".join(lines)


def test_table(tests):
    lines = ["## 表 3　双侧配对 Wilcoxon 符号秩检验", "",
             "用子集与相对图像路径联合配对。每张图先在模型内对三个种子取均值，再按表中前者减后者。"
             "Δ 为配对差的中位数，Dice 为正、HD95 为负表示前者更好。"
             "合并检验按图像等权，外部 636 张，全部 798 张，与表 2 的子集等权口径不同。", "",
             f"SciPy {scipy.__version__}，差值保留 12 位小数以消除浮点伪秩，"
             "零差参与中位数，检验剔除零差（wilcox），method=auto，无连续性校正。"
             "同时给出双侧原始 p 值与对全部 42 项比较统一做 Holm 校正的 p 值，显著性水平 0.05。"
             "符号秩检验针对配对差的分布，不能直接检验跨种子方差。", "",
             "| 范围 | 比较 | 指标 | 总数 | 非零配对 | Δ 中位数 | W | p | Holm p |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for (group, a, b, k), r in tests.items():
        metric = "Dice" if k == "dice" else "HD95 (px)"
        lines.append(f"| {group} | {a} − {b} | {metric} | {r['n']} | {r['nonzero']} | "
                     f"{r['median']:+.7f} | {r['w']:.1f} | {r['p']:.7g} | {r['p_holm']:.7g} |")
    return "\n".join(lines)


def plot(stats, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(12.8, 8.4), facecolor="white")
    ink, muted = "#162D3B", "#445C6B"
    series = (("#536480", "o"), ("#007C75", "s"), ("#C35416", "^"))
    scopes = (*SUBSETS, "外部三集", "五集宏平均")
    names = ["Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB",
             "External mean", "Macro mean"]
    y = np.arange(len(scopes), dtype=float)
    y[5:] += .24
    fig.text(.025, .951, "Polyp segmentation across three training seeds",
             fontsize=18, color=ink, weight="bold")
    fig.text(.025, .915, "Fixed PraNet split   /   Seeds 42, 123 and 2026   /   Mean ± 1 sample SD",
             fontsize=10.5, color=muted)
    handles = []
    for col, (metric, title) in enumerate((("dice", "A    mDice    ↑"), ("hd95", "B    HD95 (px)    ↓"))):
        ax = fig.add_axes([.171 + col * .423, .118, .272, .697])
        ax.set_title(title, fontsize=12, color=ink, weight="bold", loc="left", pad=15)
        ax.set_ylim(y[-1] + .5, -.5)
        ax.set_yticks(y, labels=names if not col else [""] * len(y))
        for label in ax.get_yticklabels()[-2:]:
            label.set_weight("bold")
        ax.tick_params(axis="y", length=0, pad=10, labelcolor=ink, labelsize=10)
        ax.tick_params(axis="x", color="#CAD4DB", labelcolor=muted, labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="x", color="#DDE6EA", linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#C6D1D6")
        for i in range(1, len(y)):
            ax.axhline((y[i] + y[i-1]) / 2, color="#A0B4BF" if i == 5 else "#DDE6EA",
                       lw=1.1 if i == 5 else .6)
        for offset, model, (color, marker) in zip((-.255, 0, .255), MODELS, series, strict=True):
            values = [stats[s, model, metric] for s in scopes]
            means, errors = ([r[k] for r in values] for k in ("mean", "sd"))
            h = ax.errorbar(means, y + offset, xerr=errors, fmt=marker, color=color,
                            markersize=5.3, capsize=3.0, elinewidth=1.45, capthick=1.15, label=model)
            if not col:
                handles.append(h)
            digits = 4 if not col else 2
            for pos, mean, sd in zip(y + offset, means, errors, strict=True):
                ax.text(1.06, pos, f"{mean:.{digits}f} ± {sd:.{digits}f}", color=color,
                        transform=ax.get_yaxis_transform(), ha="left", va="center",
                        fontsize=9, family="DejaVu Sans Mono")
        ax.margins(x=.08)
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.984, .951),
               ncol=3, frameon=False, handlelength=1.3, columnspacing=1.3, fontsize=10)
    fig.text(.025, .035, "External mean covers CVC-300, CVC-ColonDB and ETIS.  "
             "Macro mean covers all five subsets.  Each subset has equal weight.", fontsize=9, color=muted)
    fig.savefig(path, dpi=300)


def report(runs, stats, tests):
    mixed = any(r["meta"].get("platform") == "Linux" and r["meta"].get("num_workers") == 2
                for r in runs.values())
    setting = ("跨平台复现实验包含 Linux 双工作进程与本地历史运行，硬件和增强随机序列可能不同。"
               "种子间差异也可能包含平台影响。" if mixed else
               "仅改变训练随机种子，控制初始化、训练顺序和同步几何增强。")
    lines = ["# P4-B　LiteMedSAM 三种子稳健性实验", "",
             "## 核心发现", "",
             "以五集宏平均 mDice 的跨种子样本标准差作为主要稳定性指标，另列验证集和外部三集。"
             "波动小表示本次三次训练的结果更接近。均值表示性能水平，两者分开解读。", ""]
    for scope in ("五集宏平均", "外部三集", "Val"):
        first, second = [stats[scope, m, "dice"]["sd"] for m in ("p3_sfg", "p3_with_ll")]
        lower = "两者相同" if first == second else ("p3_sfg 较低" if first < second else "p3_with_ll 较低")
        lines.append(f"- {scope} mDice 标准差为 p3_sfg {first:.6f}、p3_with_ll {second:.6f}，{lower}。")
    count = sum(r["p_holm"] < .05 for r in tests.values())
    lines += ["", f"42 项检验中有 {count} 项经 Holm 校正后 p < 0.05。"
              "每个模型只训练三个种子，方差估计不精确。逐图检验以图像为单位，不能排除同患者或同视频帧的相关性。"
              "外部三集指本次 PraNet 监督微调未使用的子集，不能排除上游预训练重叠。", "",
              "![三种子误差棒](multiseed_comparison.png)", "", "## 实验协议", "",
              f"固定划分种子 42，1,305 张训练图和 145 张验证图。{setting}"
              "输入 256×256，FP16 AMP，批量 8、累积 2，LoRA r=4、α=8。等权 BCE 与 Dice 损失，"
              "AdamW 初始学习率 0.0001、权重衰减 0.01，余弦退火。最多 50 轮，连续 10 轮验证 mDice 未提高早停。"
              "阈值 0.5，NSD 容差 2 px。全部选模在验证集内完成。", "",
              "三份 seed 42 运行复用历史权重。每份权重和运行配置先锁定再只读评测一次。"
              "逐图 CSV 按原始精度汇总，与已保存的各测试表按发布精度核对。"
              "吞吐量不参与一致性判断。测试图像仅用于独立评测与配对统计。", "",
              run_table(runs), "", main_table(stats), "", test_table(tests), "",
              "## 文件校验", "", f"- 初始权重 SHA-256 为 `{sha256(WEIGHTS)}`。"]
    for name, digest in LOCKED_SPLITS.items():
        lines.append(f"- {name} 的 SHA-256 为 `{digest}`。")
    lines += ["", "| 模型 | 种子 | 运行配置 SHA-256 | 逐图 CSV SHA-256 |", "|---|---:|---|---|"]
    for (model, seed), entry in runs.items():
        digest = sha256(entry["path"] / "test_per_image.csv")
        lines.append(f"| {model} | {seed} | `{entry['config']}` | `{digest}` |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=9, required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = read_runs(args.runs)
    stats = summarize(runs)
    tests = compare(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    write_summary(args.out, stats)
    plot(stats, args.out / "multiseed_comparison.png")
    (args.out / "P4B_MULTISEED_RESULTS.md").write_text(report(runs, stats, tests), encoding="utf-8")
    print(f"Verified {len(runs)} runs, {len(stats)} summaries and {len(tests)} paired tests.")


if __name__ == "__main__":
    main()
