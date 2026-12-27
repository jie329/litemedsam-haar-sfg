"""Validation-only worst-Dice panels. Keep at most k examples in RAM."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def error_map(pred, gt):
    p, g = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    return np.stack((p & ~g, p & g, ~p & g), axis=-1).astype(np.uint8) * 255


def make_panel(path, pred, gt, dice):
    h, w = gt.shape
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    panels = [rgb, Image.fromarray(gt.astype(np.uint8) * 255),
              Image.fromarray(pred.astype(np.uint8) * 255), Image.fromarray(error_map(pred, gt))]
    canvas = Image.new("RGB", (4 * w, h + 36), (23, 34, 49))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for i, (tile, title) in enumerate(zip(panels, ["Image", "GT", f"Prediction   Dice {dice:.4f}", "Error"])):
        canvas.paste(tile, (i * w, 36))
        draw.text((i * w + 12, 9), title, font=font, fill="white")
    for i, (label, color) in enumerate([("TP", "#00ff00"), ("FP", "#ff0000"), ("FN", "#0000ff")]):
        x = 3 * w + 78 + i * 55
        draw.rectangle((x, 13, x + 10, 23), fill=color)
        draw.text((x + 15, 9), label, font=font, fill="white")
    return canvas


class WorstCases:
    def __init__(self, k=20):
        self.k = k
        self.rows = []

    def add(self, name, pred, gt, metrics):
        if not name.startswith("TrainDataset/images/"):
            raise ValueError("Failure panels must originate from the internal validation set")
        self.rows.append((metrics["dice"], name, pred.copy(), gt.copy(), metrics))
        self.rows.sort(key=lambda item: item[:2])
        del self.rows[self.k:]

    def export(self, root: Path, dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / "index.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["rank", "image", "file", "dice", "iou", "hd95", "nsd"])
            writer.writeheader()
            for rank, (dice, name, pred, gt, metrics) in enumerate(self.rows, 1):
                filename = f"{rank:02d}_dice_{dice:.5f}.png"
                make_panel(root / name, pred, gt, dice).save(dest / filename)
                writer.writerow({"rank": rank, "image": name, "file": filename, **metrics})
        return len(self.rows)
