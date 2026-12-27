"""Train and verify the three four-band controls in a fixed order."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from colab.run_queue_colab import SPLITS, WEIGHT
from colab.storage import read
from scripts.p6_records import (CONTROLS, LL, checked, require, test_scores,
                                validate_history)
from src import ROOT, WEIGHTS
from src.utils.logger import load_config, sha256, source_hash

PAIR = ("best_model.pth", "config.yaml")
RESULTS = ("meta.json", "metrics.csv", "val_failure_features.csv", "val_failure_analysis.md",
           "selection.sha256", "test_metrics.md", "test_per_image.csv")


def frozen_count(state, base):
    prefixes = ("image_encoder.", "prompt_encoder.")
    expected = {k for k in base if k.startswith(prefixes)}
    seen = set()
    for key, value in state.items():
        if not key.startswith(prefixes) or ".lora_" in key:
            continue
        name = key.replace(".block.", ".").replace(".base.", ".")
        require(name in expected and name not in seen, key)
        require(value.dtype == base[name].dtype and torch.equal(value, base[name]), key)
        seen.add(name)
    require(seen == expected and len(seen) == 315, "Incomplete frozen encoder comparison")
    return len(seen)


def run_script(script, *args, stdout=None):
    subprocess.run([sys.executable, "-B", script, *args], check=True, cwd=ROOT, stdout=stdout)


def complete(run, mode, source):
    cfg = load_config(run / "config.yaml")
    expected = dict(load_config(ROOT / f"configs/{LL}.yaml"), exp_name=mode, mode=mode,
                    random_init=False, smoke=False)
    require(cfg == expected, run)
    meta = read(run / "meta.json")
    validate_history(run, cfg, meta)
    require(meta["amp_skips"] == 0 and meta["source_sha256"] == source == source_hash(), run)
    pair = {k: sha256(run / k) for k in PAIR}
    proof = run / "audit.json"
    if proof.exists():
        prior = read(proof)
        require(prior["source_sha256"] == source and set(prior["sha256"]) == set(PAIR + RESULTS), run)
        for name, h in prior["sha256"].items():
            checked(run / name, h)
        return
    checkpoint = run / "best_model.pth"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(saved["config"] == cfg and saved["epoch"] == meta["best_epoch"]
            and saved["val_dice"] == meta["best_val_dice"], "Selection mismatch")
    count = frozen_count(saved["model"], torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    print(f"{mode}: {count} frozen tensors equal, best epoch {saved['epoch']}, AMP skips 0", flush=True)
    require(not any((run / k).exists() for k in RESULTS[4:]), "Existing test selection or export")
    run_script("scripts/analyze_val_failures.py", "--checkpoint", checkpoint)
    for name, h in pair.items():
        checked(run / name, h)
    with (run / "selection.sha256").open("x", encoding="utf-8", newline="\n") as f:
        for name, h in pair.items():
            f.write(f"{h}  {name}\n")
    with (run / "test_metrics.md").open("xb") as stream:
        run_script("eval_test.py", "--checkpoint", checkpoint, "--config", run / "config.yaml",
                   "--save_per_image_csv", run / "test_per_image.csv", stdout=stream)
    for name, h in pair.items():
        checked(run / name, h)
    hashes = {**pair, **{k: sha256(run / k) for k in RESULTS}}
    _, images = test_scores(run, hashes)
    require(len(images) == 798 and source_hash() == source, run)
    with proof.open("x", encoding="utf-8") as f:
        json.dump(dict(frozen_tensors=count, max_abs_diff=0.0, amp_skips=0, test_images=len(images),
                       source_sha256=source, sha256=hashes), f, indent=2)
    print(f"Verified {run.name}", flush=True)


def main():
    source = source_hash()
    runs = ROOT / "runs"
    print(f"Source SHA-256: {source}", flush=True)
    for mode in CONTROLS:
        checked(WEIGHTS, WEIGHT)
        for name, h in SPLITS.items():
            checked(ROOT / "data/splits" / name, h)
        config = ROOT / f"configs/{mode}.yaml"
        require(load_config(config) == dict(load_config(ROOT / f"configs/{LL}.yaml"),
                                           mode=mode, exp_name=mode), config)
        require(source_hash() == source, "Source changed between runs")
        found = list(runs.glob(mode + "_[0-9]*"))
        if not found:
            run_script("train_baseline.py", "--config", config)
            found = list(runs.glob(mode + "_[0-9]*"))
        require(len(found) == 1, f"Ambiguous run directory for {mode}")
        complete(found[0], mode, source)


if __name__ == "__main__":
    main()
