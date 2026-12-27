"""Reproducible GPU smoke test. All generated input data are temporary."""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image

from src import ROOT, IMAGE_SIZE
from src.datasets.polyp_dataset import TEST_SUBSETS
from src.p5 import MOBILE_MODES, SOTA_MODES
from src.utils.logger import COLUMNS, load_config, sha256

CONFIGS = ["baseline1_frozen_enc", "baseline2_lora"]


def fixtures(root, count=200):
    rng = np.random.default_rng(2026)
    y, x = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
    (root / ".synthetic").write_text("Generated smoke data", encoding="ascii")
    for subset, n in [("TrainDataset", count)] + [(f"TestDataset/{s}", 2) for s in TEST_SUBSETS]:
        folder = root / subset
        for sub in ("images", "masks"):
            (folder / sub).mkdir(parents=True)
        for i in range(n):
            cx, cy = rng.integers(72, 184, 2)
            rx, ry = rng.integers(15, 66, 2)
            mask = ((x - cx) / rx)**2 + ((y - cy) / ry)**2 <= 1
            rgb = rng.integers(10, 86, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
            rgb[mask] += np.array([115, 57, 69], dtype=np.uint8)
            Image.fromarray(rgb).save(folder / "images" / f"syn_{i:04d}.png", compress_level=1)
            Image.fromarray(mask.astype(np.uint8) * 255).save(folder / "masks" / f"syn_{i:04d}.png")


def command(*args, capture=False):
    print("+ python", *args, flush=True)
    return subprocess.run([sys.executable, "-u", *map(str, args)], check=True, cwd=ROOT,
                          stdout=subprocess.PIPE if capture else None, text=True).stdout


def verify_run(path, data):
    import torch
    for name in ("config.yaml", "meta.json", "metrics.csv", "curves.png", "best_model.pth",
                 "failure_cases/index.csv"):
        assert (path / name).stat().st_size > 0, name
    cfg = load_config(path / "config.yaml")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    assert cfg["random_init"] and cfg["smoke"] and cfg["epochs"] == 1
    assert meta["status"] == "complete" and meta["best_epoch"] == 1
    expected = math.ceil(meta["train_count"] / (cfg["batch_size"] * cfg["grad_accum_steps"]))
    assert meta["optimizer_updates"] > 0 and meta["optimizer_updates"] + meta["amp_skips"] == expected
    assert 0 < meta["peak_vram_gb"] <= meta["peak_reserved_gib"] < meta["vram_total_gib"]
    assert math.isclose(meta["best_val_dice"], meta["reloaded_val_dice"], abs_tol=1e-6)
    with (path / "metrics.csv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 1 and tuple(records[0]) == COLUMNS
    assert all(math.isfinite(float(v)) for v in records[0].values())
    with Image.open(path / "curves.png") as im:
        im.verify()
    with (data / "splits/val.csv").open(encoding="utf-8") as f:
        val_names = {row["image"] for row in csv.DictReader(f)}
    with (path / "failure_cases/index.csv").open(encoding="utf-8") as f:
        panels = list(csv.DictReader(f))
    assert len(panels) == min(20, len(val_names)) == len(list((path / "failure_cases").glob("*.png")))
    assert len({r["image"] for r in panels}) == len(panels)
    scores = [float(row["dice"]) for row in panels]
    assert scores == sorted(scores)
    for row in panels:
        assert row["image"] in val_names
        with Image.open(path / "failure_cases" / row["file"]) as im:
            assert im.size == (4 * IMAGE_SIZE, IMAGE_SIZE + 36)
            grid = np.asarray(im)[36:]
            _, gt, pred, err = np.split(grid, 4, axis=1)
            g, p = gt[:, :, 0] > 0, pred[:, :, 0] > 0
            assert np.array_equal(err, np.stack([p & ~g, p & g, ~p & g], axis=-1) * 255)
    saved = torch.load(path / "best_model.pth", weights_only=True, map_location="cpu")
    assert saved["config"] == cfg and saved["val_dice"] == meta["best_val_dice"]
    adapters = [v for name, v in saved["model"].items() if name.endswith("lora_B.weight")]
    assert len(adapters) == len(meta["lora_targets"])
    if cfg["mode"] in ("baseline2", *MOBILE_MODES):
        assert adapters and all(torch.count_nonzero(v) > 0 for v in adapters)
    else:
        assert not adapters
    print(f"PASS | {path.name} | {len(panels)} panels | LoRA updated={len(adapters)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p5", action="store_true", help="Exercise both MobileSAM and all SOTA paths")
    args = parser.parse_args()
    configs = [m + "_s42" for m in MOBILE_MODES + SOTA_MODES] if args.p5 else CONFIGS
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="polyp_smoke_", dir=work) as folder:
        data = Path(folder).resolve()
        if data.parent != work.resolve():
            raise RuntimeError("Unexpected fixture location")
        fixtures(data, count=36 if args.p5 else 200)
        command("scripts/prepare_splits.py", "--smoke", "--data_root", data)
        selected = []
        for name in configs:
            before = set((ROOT / "runs").glob(f"{name}_smoke_*"))
            command("train_baseline.py", "--config", f"configs/{name}.yaml", "--epochs", 1,
                    "--random_init", "--smoke", "--data_root", data)
            path, = set((ROOT / "runs").glob(f"{name}_smoke_*")) - before
            verify_run(path, data)
            selected.append(path)
        for path in selected:
            checkpoint = path / "best_model.pth"
            digest = sha256(checkpoint)
            csv_path = path / "synthetic_per_image.csv"
            table = command("eval_test.py", "--checkpoint", checkpoint,
                            "--save_per_image_csv", csv_path,
                            "--eval_state_dir", path / "synthetic_state", capture=True)
            assert all(f"| {name} | 2 |" in table for name in TEST_SUBSETS)
            with csv_path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == len(TEST_SUBSETS) * 2
            assert list(rows[0]) == ["subset", "image", "dice", "iou", "hd95", "nsd"]
            assert all(math.isfinite(float(r[k])) for r in rows for k in list(r)[2:])
            assert sha256(checkpoint) == digest
            (path / "synthetic_eval.md").write_text(table, encoding="utf-8")
            print("PASS | read-only synthetic 5-subset evaluation |", path.name)
    assert not data.exists()
    print("PASS | temporary synthetic inputs removed")


if __name__ == "__main__":
    main()
