"""Read-only evaluation of a validation-selected checkpoint, optionally saving paired metrics."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

from src import ROOT
from src.datasets.polyp_dataset import TEST_SUBSETS, PolypDataset, collect_pairs
from src.engine import build_model, evaluate, restore_model
from src.p5 import P5_MODES, formal_config
from src.utils.logger import load_config, sha256
from src.utils.runtime import cuda_device
from src.utils.seed import seed_everything


def write_per_image(path, rows):
    """Keep full precision and the dataset-relative image path for unambiguous pairing."""
    keys = {(r["subset"], r["image"]) for r in rows}
    if not rows or len(keys) != len(rows):
        raise ValueError("Expected nonempty, unique (subset, image) pairs")
    for subset, name in keys:
        if (subset not in TEST_SUBSETS or "\\" in name or Path(name).name in ("", ".", "..")
                or name != f"TestDataset/{subset}/images/{Path(name).name}"):
            raise ValueError("Expected a dataset-relative POSIX path for each image")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("subset", "image", "dice", "iou", "hd95", "nsd"))
        writer.writeheader()
        writer.writerows(rows)


def subset_scores(model, device, cfg, loader, rows, journal, identity):
    """Keep finished subsets across VM resets, bound to one locked model and configuration."""
    if journal is None:
        return evaluate(model, loader, device, cfg, benchmark=True, per_image=rows)

    from colab.storage import read, write_json

    def digest(payload):
        return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()

    if journal.is_file():
        entry = read(journal)
        payload = entry["payload"]
        if entry["sha256"] != digest(payload) or payload["identity"] != identity:
            raise ValueError(f"Damaged or incompatible evaluation record: {journal}")
        rows.extend(payload["rows"])
        return payload["scores"]
    scores = evaluate(model, loader, device, cfg, benchmark=True, per_image=rows)
    payload = dict(identity=identity, scores=scores, rows=rows)
    write_json(journal, dict(sha256=digest(payload), payload=payload))
    return scores


def check_p5_lock(cfg, checkpoint, config_path, root, identity):
    """Fail before opening a real test image unless the queue has locked this exact pair."""
    from colab.run_queue_colab import SPLITS
    from colab.storage import read

    if identity is None or cfg != formal_config(ROOT, cfg["exp_name"], cfg["num_workers"]):
        raise ValueError("P5 requires a formal configuration and --eval_state_dir")
    if any(sha256(root / "splits" / k) != digest for k, digest in SPLITS.items()):
        raise ValueError("P5 split or audit mismatch")
    if checkpoint.parent != config_path.parent or (checkpoint.parent / "DONE.json").exists():
        raise ValueError("Expected one pending locked P5 run")
    record = read(checkpoint.with_name("TRAIN_LOCK.json"))
    if (record["identity"]["exp_name"] != cfg["exp_name"]
            or record["sha256"]["best_model.pth"] != identity["weights"]
            or record["sha256"]["config.yaml"] != identity["config"]):
        raise ValueError("P5 training lock mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to config.yaml next to checkpoint")
    parser.add_argument("--data_root", type=Path, help="Override only the dataset location")
    parser.add_argument("--save_per_image_csv", type=Path,
                        help="New CSV for paired statistical tests only")
    parser.add_argument("--eval_state_dir", type=Path,
                        help="Colab recovery directory for completed subsets of this evaluation")
    args = parser.parse_args(argv)
    if args.eval_state_dir and not args.save_per_image_csv:
        parser.error("--eval_state_dir requires --save_per_image_csv")
    if args.save_per_image_csv is not None and args.save_per_image_csv.exists():
        parser.error("Per-image output already exists. Choose a new path.")
    config_path = args.config or args.checkpoint.with_name("config.yaml")
    cfg = load_config(config_path)
    identity = None
    if args.eval_state_dir:
        identity = dict(weights=sha256(args.checkpoint), config=sha256(config_path))
    root = args.data_root or (ROOT / cfg["data_root"])
    root = root.resolve()
    if (root / ".synthetic").exists() != cfg["smoke"]:
        parser.error("Synthetic checkpoint and dataset must be isolated from real test data")
    formal_p5 = cfg["mode"] in P5_MODES and not cfg["smoke"]
    if formal_p5:
        check_p5_lock(cfg, args.checkpoint, config_path, root, identity)
    seed_everything(cfg["seed"])
    device = cuda_device()
    model = build_model(cfg, device, restore=True)
    epoch, _ = restore_model(model, args.checkpoint, cfg)
    label = "SYNTHETIC ONLY" if cfg["smoke"] else "Independent test"
    print(f"{label} | {cfg['mode']} | selected epoch {epoch} | FP16 AMP | batch=1", file=sys.stderr)
    lines = ["| Subset | N | mDice | mIoU | HD95 (px) | NSD @ 2px | FPS | Peak VRAM (GiB) |",
             "|:--|--:|--:|--:|--:|--:|--:|--:|"]
    records = []
    for subset in TEST_SUBSETS:
        pairs = collect_pairs(root, Path("TestDataset") / subset)
        if formal_p5:
            from colab.run_queue_colab import COUNTS
            if len(pairs) != COUNTS["TestDataset/" + subset]:
                raise ValueError(f"Unexpected test count for {subset}")
        loader = DataLoader(PolypDataset(root, pairs, augment=False), batch_size=1, shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True)
        subset_rows = [] if args.save_per_image_csv is not None else None
        journal = args.eval_state_dir / f"{subset}.json" if args.eval_state_dir else None
        scores = subset_scores(model, device, cfg, loader, subset_rows, journal, identity)
        if subset_rows is not None:
            if [r["image"] for r in subset_rows] != [p.image for p in pairs]:
                raise ValueError(f"Unexpected evaluation sample order for {subset}")
            records.extend(dict(subset=subset, **r) for r in subset_rows)
        lines.append(f"| {subset} | {len(pairs)} | " +
                     "{dice:.5f} | {iou:.5f} | {hd95:.3f} | {nsd:.5f} | "
                     "{fps:.2f} | {peak_vram_gb:.4f} |".format(**scores))
    if args.save_per_image_csv is not None:
        write_per_image(args.save_per_image_csv, records)
    if cfg["smoke"]:
        print("**Synthetic smoke test only. No experimental test scores.**\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
