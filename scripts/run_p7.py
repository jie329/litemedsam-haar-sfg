"""Local P7 queue. Without --run only verify the locked plan and inputs."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from colab.run_queue_colab import SPLITS, UPSTREAM, WEIGHT
from colab.storage import read, write_json
from scripts.export_p7_hf import HISTORY, OUT, CSV, now, verified_images
from scripts.p6_records import checked, require, test_scores, validate_history, PINS
from scripts.run_p4a_controls import PAIR, frozen_count, run_script
from src import OFFICIAL, ROOT, WEIGHTS
from src.utils.logger import load_config, revision, sha256, source_hash

CONFIGS = ROOT / "configs"
PLAN = CONFIGS / "p7_plan.json"
LOCK = CONFIGS / "p7_lock.json"
RESULTS = OUT / "runs"
ARTIFACTS = (*PAIR, "selection.sha256", "meta.json", "metrics.csv", "curves.png",
             "test_metrics.md", CSV)
EXTRA = {"p3_pu_with_ll": 54113, "p3_no_gate": 27072, "p3_ll_no_gate": 29120,
         "p3_ll_channel": 45568, "p3_ll_spatial": 37665}


def name(job):
    return f"{job['mode']}_s{job['seed']}"


def config_path(job):
    return CONFIGS / (name(job) + ".yaml")


def config(job):
    cfg = load_config(config_path(job))
    expected = dict(load_config(CONFIGS / "p3_with_ll_s123.yaml"), exp_name=name(job),
                    mode=job["mode"], seed=job["seed"], split_seed=42)
    require(cfg == expected, f"Unexpected protocol for {name(job)}")
    return dict(cfg, smoke=False, random_init=False)


def fingerprint(plan):
    files = [PLAN, PINS, ROOT / "outputs/p6/SHA256SUMS", CONFIGS / "p3_with_ll_s123.yaml",
             HISTORY / CSV, HISTORY / "metadata.json", *(config_path(j) for j in plan["jobs"])]
    return dict(source_sha256=source_hash(), weights=WEIGHT, splits=SPLITS,
                sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in files})


def registration(create=False):
    plan = read(PLAN)
    jobs = plan["jobs"]
    require(len(jobs) == len({name(j) for j in jobs}) == 11, "P7 job list")
    for job in jobs:
        config(job)
    snapshot = fingerprint(plan)
    if create:
        require(not RESULTS.exists() and not (OUT / "jobs").exists(), "Cannot register after launch")
        verified_images()
        with LOCK.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(dict(registered_utc=now(), **snapshot), f, indent=2, sort_keys=True)
            f.write("\n")
    lock = read(LOCK)
    require(bool(lock.pop("registered_utc")) and lock == snapshot, "P7 registration mismatch")
    return plan, snapshot["source_sha256"]


def preflight():
    from train_baseline import training_split
    checked(WEIGHTS, WEIGHT)
    require(revision(OFFICIAL) == UPSTREAM, "Upstream revision mismatch")
    images = verified_images()
    require(torch.cuda.is_available() and "4060" in torch.cuda.get_device_name(0), "Expected RTX 4060")
    train, val, audit = training_split(ROOT / "data", config(read(PLAN)["jobs"][0]))
    require((len(train), len(val), audit["status"]) == (1305, 145, "checked"), "Split mismatch")
    print("GPU", torch.cuda.get_device_name(0), "available GiB", round(shutil.disk_usage(ROOT).free / 2**30, 2))
    print("Split 42:", len(train), len(val), "P0 checked. Weights:", WEIGHT, flush=True)
    return set(images)


def check_training(run, job, source):
    cfg = config(job)
    require(load_config(run / "config.yaml") == cfg, "Unexpected saved config")
    meta = read(run / "meta.json")
    val = validate_history(run, cfg, meta)
    extra = EXTRA[job["mode"]]
    require(meta["amp_skips"] == 0 and meta["source_sha256"] == source
            and meta["sfg_params"] == extra and "4060" in meta["gpu"]
            and meta["total_params"] == 9835844 + extra
            and meta["trainable_params"] == 4102884 + extra, "Training audit failed")
    checkpoint = torch.load(run / PAIR[0], map_location="cpu", weights_only=True)
    require(checkpoint["config"] == cfg and checkpoint["epoch"] == meta["best_epoch"]
            and checkpoint["val_dice"] == meta["best_val_dice"], "Wrong validation selection")
    base = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    require(frozen_count(checkpoint["model"], base) == 315, "Incomplete frozen check")
    return val


def selected(pair):
    return "".join(f"{pair[k]}  {k}\n" for k in PAIR).encode("ascii")


def evaluate_once(run, pair):
    selection = run / "selection.sha256"
    dest = run / "test_metrics.md"
    staging = dest.with_suffix(".md.part")
    journal = run / "evaluation"
    csv_path = run / CSV
    if not selection.exists():
        require(not any(p.exists() for p in (dest, staging, journal, csv_path)),
                "Test artifacts without selection lock")
        with selection.open("xb") as f:
            f.write(selected(pair))
    require(selection.read_bytes() == selected(pair), "Selection lock changed")
    if dest.exists():
        require(csv_path.is_file(), "Missing paired data")
        return
    if not csv_path.exists():
        with staging.open("wb") as stream:
            run_script("eval_test.py", "--checkpoint", run / PAIR[0], "--config", run / PAIR[1],
                       "--save_per_image_csv", csv_path, "--eval_state_dir", journal, stdout=stream)
    require(staging.is_file() and csv_path.is_file(), "Incomplete evaluation. Review existing outputs.")
    staging.replace(dest)


def audit_run(run, job, source, keys, *, finish=False):
    """Fail closed on any changed receipt. Never repeat scoring of a completed run."""
    proof = run / "audit.json"
    complete = proof.exists()
    require(finish or complete, f"Missing audit: {run}")
    if complete:
        prior = read(proof)
        require(set(prior["sha256"]) == set(ARTIFACTS), "Incomplete artifact list")
        for k, h in prior["sha256"].items():
            checked(run / k, h)
    pair = {k: sha256(run / k) for k in PAIR}
    val = check_training(run, job, source)
    for k, h in pair.items():
        checked(run / k, h)
    if not complete:
        require(source_hash() == source, "Changed code before evaluation")
        evaluate_once(run, pair)
    digests = {k: sha256(run / k) for k in ARTIFACTS}
    require(all(digests[k] == h for k, h in pair.items())
            and (run / "selection.sha256").read_bytes() == selected(pair), "Changed selection")
    scores, images = test_scores(run, digests)
    require(len(images) == 798 and images.keys() == keys, "Unexpected image keys")
    require(source_hash() == source, "Changed code")
    receipt = dict(exp_name=name(job), source_sha256=source, registration_sha256=sha256(LOCK),
                   frozen_tensors=315, max_abs_diff=0, amp_skips=0, test_images=798, sha256=digests)
    if complete:
        require(receipt == prior, "Invalid audit")
    else:
        write_json(proof, receipt)
    return dict(scores={"Val": val, **scores}, images=images)


def train_pending(job, workspace, result):
    """Resume the last checked epoch, or promote an already finished attempt."""
    attempts = workspace / "attempts"
    recovery = workspace / "recovery"

    def completed():
        matches = []
        for meta in attempts.glob("*/meta.json"):
            if read(meta).get("status") == "complete":
                matches.append(meta.parent)
        require(len(matches) < 2, "Ambiguous completed attempts")
        return matches

    ready = completed()
    if not ready:
        run_script("train_baseline.py", "--config", config_path(job),
                   "--resume_dir", recovery, "--runs_root", attempts)
        ready = completed()
    require(len(ready) == 1, "Training did not complete")
    result.parent.mkdir(parents=True, exist_ok=True)
    ready[0].rename(result)


def process(job, source, keys):
    run = RESULTS / name(job)
    if not run.exists():
        train_pending(job, OUT / "jobs" / name(job), run)
    skip = (run / "audit.json").exists()
    audit_run(run, job, source, keys, finish=True)
    print("Verified, skipped" if skip else "Audited", name(job), flush=True)


@contextmanager
def exclusive_queue():
    # The operating system releases this lock even when the queue is interrupted.
    import msvcrt
    with (OUT / "queue.lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--register", action="store_true", help="Write the one-time statistical lock")
    mode.add_argument("--run", action="store_true", help="Explicitly start or resume the 11 training runs")
    args = parser.parse_args(argv)
    keys = preflight()
    plan, source = registration(args.register)
    print("Source", source, "Plan lock", sha256(LOCK), flush=True)
    if not args.run:
        print("Preflight only. No training.", len(plan["jobs"]), "jobs")
        return
    with exclusive_queue():
        for i, job in enumerate(plan["jobs"], 1):
            print(f"Stage {job['stage']} [{i}/11] {name(job)}", flush=True)
            require(registration() == (plan, source), "Plan changed")
            checked(WEIGHTS, WEIGHT)
            for filename, digest in SPLITS.items():
                checked(ROOT / "data/splits" / filename, digest)
            process(job, source, keys)
        run_script("scripts/summarize_p7.py")


if __name__ == "__main__":
    main()
