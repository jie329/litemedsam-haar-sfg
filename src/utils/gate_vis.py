"""Spatial gates on the locked validation grid. Display a fixed B2 rank sample."""
from pathlib import Path

import numpy as np

# Worst, middle, and last of the B2 worst 20, then quartiles of the remaining 125.
GATE_RANKS = (1, 10, 20, 52, 83, 114)


def gate_regions(gate, gt, edge, far):
    if (gate.shape != gt.shape or not np.isfinite(gate).all()
            or gate.min() < 0 or gate.max() > 1 or not far.any()):
        raise ValueError("Expected a finite [0,1] spatial gate and a nonempty outer background")
    return {key: float(gate[mask].mean(dtype=np.float64)) for key, mask in
            (("g_lesion", gt), ("g_background", ~gt), ("g_edge", edge), ("g_far", far))}


def gate_panel(dest, rank, rgb, gt, pred, gate, row):
    """The fourth tile overlays the unscaled sigmoid values on the resized RGB."""
    from matplotlib.figure import Figure

    dest.mkdir(exist_ok=True)
    name = Path(row["image"]).name
    fig = Figure(figsize=(13.6, 4.6), facecolor="white")
    ink, gray = "#173348", "#425d70"
    group = "B2 Worst-20" if rank <= 20 else "B2 Rest-125"
    fig.text(.018, .928, f"{group}    /    rank {rank:03d}    /    {name}",
             fontsize=14, weight="bold", color=ink)
    fig.text(.98, .928, f"P3 Dice  {row['dice']:.4f}     FP  {row['fp']:,}     FN  {row['fn']:,}",
             fontsize=11, color=ink, ha="right")
    for i, (data, title) in enumerate(zip((rgb, gt, pred, rgb),
                                          ("Image", "Ground truth", "P3 prediction", "Spatial gate"))):
        ax = fig.add_axes([.018 + i * .233, .158, .224, .224 * 13.6 / 4.6])
        ax.imshow(data, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if i == 3:
            heat = ax.imshow(gate, vmin=0, vmax=1, cmap="viridis", alpha=.58, interpolation="nearest")
            cb = fig.colorbar(heat, cax=fig.add_axes([.951, .158, .008, .224 * 13.6 / 4.6]),
                              ticks=[0, .25, .5, .75, 1])
            cb.ax.tick_params(labelsize=8, length=0, pad=2, colors=gray)
            cb.outline.set_visible(False)
        ax.set_title(title, fontsize=11, fontweight="medium", color=gray, pad=6)
        ax.set_axis_off()
    fig.text(.018, .066, "Spatial gate   /   fixed 0–1 scale    ·    opacity 58%", color=gray, fontsize=10)
    fig.text(.98, .066, f"Mean gate     lesion  {row['g_lesion']:.3f}     background  "
             f"{row['g_background']:.3f}     edge ±5 px  {row['g_edge']:.3f}     "
             f"outer >5 px  {row['g_far']:.3f}", ha="right", color=ink, fontsize=10)
    fig.savefig(dest / f"b2_rank_{rank:03d}_{Path(name).stem}.png", dpi=125)


def gate_text(rows):
    lesion, bg, edge, far = (np.asarray([r[key] for r in rows])
                             for key in ("g_lesion", "g_background", "g_edge", "g_far"))
    return [
        "", "## 空间门控", "",
        "将 Sigmoid 输出按双线性插值对齐至 GT 网格，各区域先逐图求均值再等权汇总。"
        "边界为 GT 内外各 5 px 的并集，远背景为 GT 外距离大于 5 px 的区域。", "",
        "| 比较 | 区域一 | 区域二 | 均值差 | 区域一较高的图数 |",
        "|---|---:|---:|---:|---:|",
        f"| 病灶与全部背景 | {lesion.mean():.5f} | {bg.mean():.5f} | "
        f"{(lesion-bg).mean():+.5f} | {int((lesion>bg).sum())}/{len(rows)} |",
        f"| 边界与远背景 | {edge.mean():.5f} | {far.mean():.5f} | "
        f"{(edge-far).mean():+.5f} | {int((edge>far).sum())}/{len(rows)} |", "",
        "配图按 B2 的验证 Dice 从低到高预选第 1、10、20、52、83、114 名。"
        "四联图顺序为原图、GT、P3 预测、空间门控叠加。色标固定 0–1，热力图叠加权重为 58%。"
        "空间门值不等同于病灶概率，也不包含通道门和回注卷积的作用。没有褶皱标注，不能据此认定某类组织被抑制。",
    ]
