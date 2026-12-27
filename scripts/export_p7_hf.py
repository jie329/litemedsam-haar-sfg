"""One supplementary image-level decomposition of the archived HF-only evaluation."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab.run_queue_colab import SPLITS
from colab.storage import read, write_json
from scripts.p6_records import PINS, NG, checked, require, validate_history
from scripts.summarize_p4b import METRICS, SUBSETS, aggregate, read_images, read_test_summary
from src import ROOT
from src.utils.logger import load_config, sha256, source_hash

OUT = ROOT / "outputs/p7"
HISTORY = OUT / "hf_only_s42"
ARCHIVE = "runs/p3_no_gate_20261219_174909_576886"
CSV = "test_per_image.csv"
PINS_SHA = "79159536fb3e497cc218f433ce1116d38283c30f05d5eb31597e0375a83bd036"


def now():
    return datetime.now(timezone.utc).isoformat()


def inputs():
    checked(PINS, PINS_SHA)
    files = read(PINS)["runs"][ARCHIVE]
    path = ROOT / ARCHIVE
    for name, digest in files.items():
        checked(path / name, digest)
    for name, digest in SPLITS.items():
        checked(ROOT / "data/splits" / name, digest)
    cfg = load_config(path / "config.yaml")
    meta = read(path / "meta.json")
    require(cfg["mode"] == NG and cfg["seed"] == 42 and cfg["data_root"] == "data"
            and meta["best_epoch"] == 29 and not (ROOT / "data/.synthetic").exists(), ARCHIVE)
    validate_history(path, cfg, meta)
    return files, cfg, meta


def compare(images, table):
    scores = aggregate(images)
    checks = {}
    for subset in SUBSETS:
        checks[subset] = {}
        for k in METRICS:
            tol = 5e-4 if k == "hd95" else 5e-6
            value = scores[subset][k]
            error = abs(value - float(table[subset][k]))
            require(error <= tol, f"{subset} {k}: difference {error} exceeds {tol}")
            checks[subset][k] = dict(mean=value, original=str(table[subset][k]),
                                     absolute_error=error, tolerance=tol)
    return checks


def verified_images():
    files, _, _ = inputs()
    receipt = read(HISTORY / "metadata.json")
    require(receipt["inputs"] == files and receipt["archive"] == ARCHIVE
            and receipt["count"] == 798 and receipt["supplementary"] is True, ARCHIVE)
    checked(HISTORY / CSV, receipt["csv_sha256"])
    images = read_images(HISTORY / CSV)
    require(receipt["checks"] == compare(images, read_test_summary(ROOT / ARCHIVE / "test_metrics.md")),
            "Incorrect historical comparisons")
    return images


def export():
    files, cfg, meta = inputs()
    print("Pinned checkpoint and config verified:", files["best_model.pth"], files["config.yaml"],
          flush=True)
    if (HISTORY / "metadata.json").exists():
        print("Already verified", len(verified_images()), "rows. No inference.")
        return
    import torch
    from torch.utils.data import DataLoader
    from eval_test import write_per_image
    from src.datasets.polyp_dataset import PolypDataset, collect_pairs
    from src.engine import build_model, evaluate, restore_model
    from src.utils.runtime import cuda_device
    from src.utils.seed import seed_everything

    device = cuda_device()
    require("4060" in torch.cuda.get_device_name(device), "Expected local RTX 4060")
    seed_everything(cfg["seed"])
    model = build_model(cfg, device, restore=True)
    epoch, dice = restore_model(model, ROOT / ARCHIVE / "best_model.pth", cfg)
    require((epoch, dice) == (meta["best_epoch"], meta["best_val_dice"]), "Wrong selection")
    # An existing directory blocks replay, including after an interrupted evaluation.
    HISTORY.mkdir(parents=True, exist_ok=False)
    record = dict(archive=ARCHIVE, epoch=epoch, inputs=files, supplementary=True,
                  purpose="Supplementary per-image decomposition of an already evaluated locked checkpoint",
                  started_utc=now(), source_sha256=source_hash(), pytorch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(device), splits=SPLITS, seed=42, batch_size=1,
                  precision="FP16 AMP", threshold=cfg["threshold"], warmup_passes=0)
    write_json(HISTORY / "started.json", record)
    rows = []
    for subset, n in SUBSETS.items():
        pairs = collect_pairs(ROOT / "data", Path("TestDataset") / subset)
        require(len(pairs) == n, subset)
        loader = DataLoader(PolypDataset(ROOT / "data", pairs, augment=False),
                            batch_size=1, shuffle=False, num_workers=0, pin_memory=True)
        measured = []
        evaluate(model, loader, device, cfg, benchmark=False, per_image=measured)
        require([r["image"] for r in measured] == [p.image for p in pairs], subset)
        rows.extend(dict(subset=subset, **r) for r in measured)
        print(subset, n, flush=True)
    write_per_image(HISTORY / CSV, rows)
    checks = compare(read_images(HISTORY / CSV), read_test_summary(ROOT / ARCHIVE / "test_metrics.md"))
    require(inputs()[0] == files and len(rows) == 798, "Changed inputs or incomplete export")
    write_json(HISTORY / "metadata.json", dict(record, finished_utc=now(), checks=checks,
                                               csv_sha256=sha256(HISTORY / CSV), count=len(rows)))
    print(len(verified_images()), "rows, 20 checks passed.", sha256(HISTORY / CSV))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-once", action="store_true", required=True)
    parser.parse_args()
    export()
