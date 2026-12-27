"""Run one fixed P4-B or P5 stage. Test scores never enter the training process."""
import csv
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import TemporaryDirectory

from colab.storage import publish, read, sha, write_json
from src.p5 import INITIAL, STAGES, formal_config

JOBS = tuple(f"{base}_s{seed}" for base in ("baseline2_lora", "p3_sfg", "p3_with_ll")
             for seed in (123, 2026))
TRAIN_FILES = {"best_model.pth", "config.yaml", "meta.json", "metrics.csv", "curves.png",
               "failure_cases/index.csv"}
TEST_FILES = ("test_per_image.csv", "test_metrics.md")


def identity(name, package):
    stage = next((s for s, names in STAGES.items() if name in names), None)
    if stage is None and name not in JOBS:
        raise ValueError(name)
    mode, seed = name.rsplit("_s", 1)
    result = dict(exp_name=name, seed=int(seed), split_seed=42, num_workers=2,
                  **{k: package[k] for k in ("project_commit", "medsam_commit", "data_sha256")})
    if stage:
        return dict(result, stage=stage, weights_sha256=INITIAL[mode][2])
    return dict(result, weights_sha256=package["weights_sha256"])


def verify(folder, filename, expected):
    record = read(folder / filename)
    hashes = record["sha256"]
    required = TRAIN_FILES.copy()
    if filename == "DONE.json":
        required.update(("TRAIN_LOCK.json", *TEST_FILES))
    if (record["identity"] != expected or not required.issubset(hashes)
            or sum(k.startswith("failure_cases/") and k.endswith(".png") for k in hashes) != 20):
        raise ValueError(f"Incomplete or mismatched {folder / filename}. Retaining the run.")
    for rel, digest in hashes.items():
        key = PurePosixPath(rel)
        path = folder / rel
        if (key.is_absolute() or "\\" in rel or ":" in rel or ".." in key.parts
                or not path.is_file() or sha(path) != digest):
            raise ValueError(f"Missing file or SHA-256 mismatch at {path}. Restore the original file.")
    if filename == "DONE.json":
        locked = read(folder / "TRAIN_LOCK.json")
        if ("stage" in expected and (record.get("rows") != 798
                                     or not TRAIN_FILES.issubset(locked["sha256"]))):
            raise ValueError(f"Incomplete P5 receipt at {folder}")
        if (locked["identity"] != expected or locked["run_id"] != record["run_id"]
                or any(hashes.get(k) != v for k, v in locked["sha256"].items())):
            raise ValueError(f"Training lock mismatch at {folder}")
    return record


def pending(drive, package, names=JOBS):
    jobs = []
    for name in names:
        folder = drive / "runs_colab" / name
        if (folder / "DONE.json").is_file():
            verify(folder, "DONE.json", identity(name, package))
            print(f"SKIP {name} | verified DONE.json", flush=True)
        else:
            jobs.append(name)
    return jobs


def validate_training(root, run, expected):
    from src.utils.logger import load_config
    from src.utils.p2 import LOCKED_SPLITS

    if "stage" in expected:
        cfg = formal_config(root, expected["exp_name"], expected["num_workers"])
    else:
        base = expected["exp_name"].rsplit("_s", 1)[0]
        cfg = load_config(root / "configs" / f"{base}.yaml")
        cfg.update(smoke=False, random_init=False, **{k: expected[k] for k in
                                                     ("exp_name", "seed", "split_seed", "num_workers")})
    meta = read(run / "meta.json")
    required = dict(status="complete", selection="max val_dice", train_count=1305, val_count=145,
                    seed=cfg["seed"], split_seed=42, num_workers=2, platform="Linux",
                    train_augment=True, val_augment=False, p0_audit="checked", failure_cases=20,
                    splits_sha256=LOCKED_SPLITS, git_commit=expected["project_commit"],
                    medsam_commit=expected["medsam_commit"], weights_sha256=expected["weights_sha256"])
    if "stage" in expected:
        from colab.run_queue_colab import SPLITS
        required.update(p0_sha256=SPLITS["md5_report.json"], random_init=False, synthetic=False,
                        initialization_url=INITIAL[cfg["mode"]][1])
    if load_config(run / "config.yaml") != cfg or any(meta.get(k) != v for k, v in required.items()):
        raise ValueError("Training protocol differs from the locked protocol")
    with (run / "metrics.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda r: float(r["val_dice"]))
    if (len(rows) != meta["epochs_completed"] or int(best["epoch"]) != meta["best_epoch"]
            or float(best["val_dice"]) != meta["best_val_dice"]
            or abs(meta["reloaded_val_dice"] - meta["best_val_dice"]) > 1e-6
            or not (len(rows) == cfg["epochs"] or len(rows) - meta["best_epoch"] == cfg["patience"])):
        raise ValueError("Invalid early stopping or validation selection")
    if "stage" in expected:
        last_best = 0
        for i, row in enumerate(rows, 1):
            val = float(row["val_dice"])
            if int(row["epoch"]) != i or not 0 <= val <= 1 or i > cfg["epochs"]:
                raise ValueError("Invalid validation history")
            if not last_best or val > float(rows[last_best - 1]["val_dice"]):
                last_best = i
            if i - last_best >= cfg["patience"] and i < len(rows):
                raise ValueError("Training continued past early stopping")
    return best


def train(name, root, state, remote, expected):
    before = set((root / "runs").glob(name + "_*"))
    subprocess.run([sys.executable, "-u", "train_baseline.py", "--config", f"configs/{name}.yaml",
                    "--num_workers", "2", "--resume_dir", str(state / "training")],
                   cwd=root, check=True)
    run, = set((root / "runs").glob(name + "_*")) - before
    validate_training(root, run, expected)
    hashes = {f.relative_to(run).as_posix(): sha(f) for f in sorted(run.rglob("*")) if f.is_file()}
    for rel, digest in hashes.items():
        publish(run / rel, remote / rel, digest)
    write_json(remote / "TRAIN_LOCK.json", dict(identity=expected, run_id=run.name, sha256=hashes))


def check_results(local):
    from scripts.summarize_p4b import METRICS, SUBSETS, aggregate, read_images, read_test_summary

    averages = aggregate(read_images(local / "test_per_image.csv"))
    table = read_test_summary(local / "test_metrics.md")
    for subset in SUBSETS:
        for key in METRICS:
            tolerance = .0005 if key == "hd95" else .000005
            if abs(averages[subset][key] - float(table[subset][key])) > tolerance + 1e-12:
                raise ValueError(f"Per-image vs printed metric mismatch: {subset}/{key}")


def evaluate_locked(root, state, remote, lock):
    hashes = {**lock["sha256"], "TRAIN_LOCK.json": sha(remote / "TRAIN_LOCK.json")}
    # If Drive received both files but not DONE.json, only finish the interrupted publication.
    receipt = state / "evaluation.json"
    if ("stage" in lock["identity"] and not receipt.exists()
            and any((remote / name).exists() for name in TEST_FILES)):
        raise ValueError("Missing P5 evaluation receipt. Retain the outputs instead of retesting.")
    if receipt.is_file():
        saved = read(receipt)
        if saved["TRAIN_LOCK.json"] != hashes["TRAIN_LOCK.json"]:
            raise ValueError("Evaluation belongs to another training lock")
        if all((remote / k).is_file() and sha(remote / k) == saved[k] for k in TEST_FILES):
            return {**hashes, **{k: saved[k] for k in TEST_FILES}}
        from colab.run_queue_colab import COUNTS
        if any(not (state / "subsets" / (key.split("/")[1] + ".json")).is_file()
               for key in COUNTS if key.startswith("TestDataset/")):
            raise ValueError("Missing evaluation receipts. Restore the completed results.")
    with TemporaryDirectory(dir=root, prefix="eval_") as tmp:
        local = Path(tmp)
        for rel in ("best_model.pth", "config.yaml"):
            publish(remote / rel, local / rel, hashes[rel])
        if "stage" in lock["identity"]:
            publish(remote / "TRAIN_LOCK.json", local / "TRAIN_LOCK.json", hashes["TRAIN_LOCK.json"])
        with (local / "test_metrics.md").open("w", encoding="utf-8") as table:
            subprocess.run([sys.executable, "-u", "eval_test.py",
                            "--checkpoint", str(local / "best_model.pth"),
                            "--config", str(local / "config.yaml"),
                            "--save_per_image_csv", str(local / "test_per_image.csv"),
                            "--eval_state_dir", str(state / "subsets")],
                           stdout=table, cwd=root, check=True)
        check_results(local)
        outputs = {rel: sha(local / rel) for rel in TEST_FILES}
        write_json(receipt, {**outputs, "TRAIN_LOCK.json": hashes["TRAIN_LOCK.json"]})
        for rel, digest in outputs.items():
            publish(local / rel, remote / rel, digest)
        print((local / "test_metrics.md").read_text(encoding="utf-8"), flush=True)
    return {**hashes, **outputs}


def process(name, root, drive, package):
    expected = identity(name, package)
    remote = drive / "runs_colab" / name
    state = remote.parent / "_state" / name
    if (remote / "DONE.json").exists():
        verify(remote, "DONE.json", expected)
        return
    binding = state / "identity.json"
    if binding.exists():
        if read(binding) != expected:
            raise ValueError(f"Different experiment in {state}. Keep the original Drive directory.")
    else:
        write_json(binding, expected)
    jobs = STAGES.get(expected.get("stage"), JOBS)
    print(f"\n[{jobs.index(name) + 1}/{len(jobs)}] {name}", flush=True)
    if not (remote / "TRAIN_LOCK.json").exists():
        if (state / "subsets").exists() or any((remote / f).exists() for f in TEST_FILES):
            raise ValueError("Missing training lock for an evaluation already started")
        train(name, root, state, remote, expected)
    lock = verify(remote, "TRAIN_LOCK.json", expected)
    if "stage" in expected:
        validate_training(root, remote, expected)
    print("Locked best_model.pth", lock["sha256"]["best_model.pth"],
          "| config.yaml", lock["sha256"]["config.yaml"], flush=True)
    hashes = evaluate_locked(root, state, remote, lock)
    if any(sha(remote / k) != hashes[k] for k in ("best_model.pth", "config.yaml", "TRAIN_LOCK.json")):
        raise ValueError("Locked training inputs changed during evaluation")
    write_json(remote / "DONE.json", dict(lock, sha256=hashes, rows=798,
                                         completed_utc=datetime.now(timezone.utc).isoformat()))
    verify(remote, "DONE.json", expected)
    print(f"DONE {name} | Drive verified", flush=True)
