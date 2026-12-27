"""Offline P7 summaries and two fixed image-level families. No model inference."""
import csv
from pathlib import Path
from statistics import fmean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from colab.storage import read, write_json
from scripts.export_p7_hf import ARCHIVE, OUT, verified_images
from scripts.p6_records import PINS, checked, require, test_scores, validate_history
from scripts.run_p7 import LOCK, RESULTS, audit_run, name, registration
from scripts.summarize_p4b import METRICS, POOLS, SCOPES, aggregate, holm, signed_rank
from src import ROOT
from src.utils.logger import load_config, sha256


def historical(plan):
    runs = {}
    supplement = verified_images()
    for rel, files in read(PINS)["runs"].items():
        if not rel.startswith("runs/"):
            continue
        path = ROOT / rel
        checked(path / "config.yaml", files["config.yaml"])
        cfg = load_config(path / "config.yaml")
        key = cfg["mode"], cfg["seed"]
        if key[0] not in plan["models"]:
            continue
        for filename, digest in files.items():
            checked(path / filename, digest)
        meta = read(path / "meta.json")
        val = validate_history(path, cfg, meta)
        if rel == ARCHIVE:
            images = supplement
            scores = aggregate(images)
        else:
            scores, images = test_scores(path, files)
        require(key not in runs and images.keys() == supplement.keys()
                and "4060" in meta["gpu"], rel)
        runs[key] = dict(scores={"Val": val, **scores}, images=images)
    require(len(runs) == 13, "Expected 13 historical local runs")
    return runs


def describe(plan, runs, terms):
    rows = []
    for label, weights in terms.items():
        for scope in SCOPES:
            for metric in METRICS:
                values = {}
                for seed in plan["seeds"]:
                    values[f"s{seed}"] = sum(w * runs[m, seed]["scores"][scope][metric]
                                             for m, w in weights.items())
                rows.append(dict(label=label, scope=scope, metric=metric, **values,
                                 mean=fmean(values.values()), sd=stdev(values.values())))
    return rows


def tables(plan, runs):
    require(set(runs) == {(m, s) for m in plan["models"] for s in plan["seeds"]}, "Incomplete matrix")
    keys = sorted(next(iter(runs.values()))["images"])
    require(all(r["images"].keys() == set(keys) for r in runs.values()), "Unpaired images")
    means = {m: np.mean([[runs[m, s]["images"][key] for key in keys]
                         for s in plan["seeds"]], axis=0) for m in plan["models"]}
    result = {"summary": describe(plan, runs, {m: {m: 1} for m in plan["models"]}),
              "interactions": describe(plan, runs, plan["interactions"])}
    for family, spec in plan["families"].items():
        rows = []
        for scope, subsets in POOLS.items():
            mask = np.array([s in subsets for s, _ in keys])
            require(mask.sum() == plan["pools"][scope], scope)
            for contrast, (left, right) in spec["contrasts"].items():
                for metric in plan["endpoints"]:
                    j = METRICS.index(metric)
                    delta = means[left][mask, j] - means[right][mask, j]
                    rows.append(dict(contrast=contrast, left=left, right=right, scope=scope,
                                     metric=metric, **signed_rank(delta)))
        require(len(rows) == spec["n"], family)
        for row, adj in zip(rows, holm([r["p"] for r in rows]), strict=True):
            row["p_holm"] = adj
        result[family] = rows
    return result


def main():
    plan, source = registration()
    runs = historical(plan)
    keys = set(next(iter(runs.values()))["images"])
    receipts = {}
    for job in plan["jobs"]:
        path = RESULTS / name(job)
        key = job["mode"], job["seed"]
        require(key not in runs, name(job))
        runs[key] = audit_run(path, job, source, keys)
        receipts[name(job)] = sha256(path / "audit.json")
    data = tables(plan, runs)
    directory = OUT / "tables"
    directory.mkdir(exist_ok=True)
    hashes = {}
    for label, rows in data.items():
        target = directory / (label + ".csv")
        with target.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        hashes[target.name] = sha256(target)
    write_json(directory / "manifest.json", dict(lock=sha256(LOCK), audits=receipts, tables=hashes))
    print("Verified 24 local model/seed combinations. Tables:", directory)


if __name__ == "__main__":
    main()
