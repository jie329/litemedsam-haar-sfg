"""Read-only provenance and statistics for the P6 exports. No model construction."""
import csv
import math
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from colab.pipeline import identity, verify
from colab.run_queue_colab import SPLITS, UPSTREAM, WEIGHT
from colab.storage import read, sha
from scripts.summarize_p4b import (METRICS, POOLS, SCOPES, SUBSETS, aggregate, holm,
                                   read_images, read_test_summary, signed_rank)
from scripts.summarize_p5 import validate_benchmark
from src import ROOT
from src.p5 import INITIAL, MOBILE_MODES, PRANET_SHA256, SEEDS, SOTA_MODES
from src.utils.logger import load_config
from src.utils.p2 import LOCKED_SPLITS, validation_groups

PAPER = ROOT / "paper"
OUT = ROOT / "outputs/p6"
PROFILE = ROOT / "outputs/p5/rtx4060.json"
PINS = PAPER / "P6_INPUTS.json"
B1, B2, B3 = "baseline1", "baseline2", "baseline3_dwt"
SFG, NG, LL = "p3_sfg", "p3_no_gate", "p3_with_ll"
LL_NG, LL_SP, LL_CH = "p3_ll_no_gate", "p3_ll_spatial", "p3_ll_channel"
CONTROLS = (LL_NG, LL_SP, LL_CH)
C, D = MOBILE_MODES
EVOLUTION = (B1, B2, B3, NG, LL_NG, SFG, LL_SP, LL_CH, LL)
CONTRASTS = ((NG, B2), (LL_NG, NG), (SFG, NG), (LL_SP, LL_NG), (LL_CH, LL_NG), (LL, LL_NG))
TRIO = (B2, SFG, LL)
BENCH = (LL, *SOTA_MODES)
NAMES = {B1: "B1", B2: "B2", B3: "B3", SFG: "HF + gates", NG: "HF only", LL: "Four + gates",
         LL_NG: "Four only", LL_SP: "Four + spatial", LL_CH: "Four + channel",
         C: "Mobile C", D: "Mobile D", SOTA_MODES[0]: "PraNet-R50", SOTA_MODES[1]: "Polyp-PVT-B2",
         SOTA_MODES[2]: "U-Net-R34"}
EXT, MACRO = SCOPES[-2:]
ETIS, COLON = list(SUBSETS)[-1], list(SUBSETS)[-2]
LABEL = dict(zip(SCOPES, ("Val", "Kvasir", "ClinicDB", "CVC-300", "ColonDB", "ETIS",
                          "In-domain", "External", "Macro"), strict=True))
LABEL["全五集"] = "All five"
GROUPS = ("All", "Small", "Low contrast", "B2 worst 20")


def require(ok, what):
    if not ok:
        raise ValueError(str(what))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def checked(path, digest):
    require(path.is_file() and path.resolve() == path and sha(path) == digest, f"SHA-256 mismatch: {path}")


def check_inputs(pins):
    register = ROOT / "EXPERIMENTS.md"
    checked(register, pins["register_lf"])
    reg = register.read_bytes().decode("utf-8")
    require("\r" not in reg and not reg.startswith("\ufeff"), "Expected UTF-8 and LF")
    checked(PROFILE, pins["profile"])
    for name, digest in SPLITS.items():
        checked(ROOT / "data/splits" / name, digest)
    audit = read(ROOT / "data/splits/md5_report.json")
    require((audit["seed"], audit["status"], audit["synthetic"]) == (42, "checked", False), "P0")
    for rel, files in pins["runs"].items():
        require(Path(rel).parts[0] in ("runs", "runs_colab") and len(Path(rel).parts) == 2, rel)
        for name, digest in files.items():
            checked(ROOT / rel / name, digest)
            if name in ("best_model.pth", "config.yaml", "test_per_image.csv"):
                require(digest in reg, f"Unregistered {rel}/{name}")
    return reg


def validate_history(path, cfg, meta):
    mode, seed = cfg["mode"], cfg["seed"]
    source = INITIAL[mode][2] if mode in INITIAL else WEIGHT
    fixed = dict(image_size=256, threshold=.5, nsd_tolerance_px=2, batch_size=8, grad_accum_steps=2,
                 epochs=50, patience=10, lr=.0001, weight_decay=.01, smoke=False, random_init=False)
    require(all(cfg[k] == v for k, v in fixed.items()) and cfg.get("split_seed", seed) == 42, path)
    expected = dict(status="complete", seed=seed, synthetic=False, random_init=False, p0_audit="checked",
                    train_count=1305, val_count=145, selection="max val_dice", train_augment=True,
                    val_augment=False, medsam_commit=UPSTREAM, weights_sha256=source, splits_sha256=LOCKED_SPLITS)
    require(all(meta[k] == v for k, v in expected.items()) and meta.get("split_seed", seed) == 42, path)
    rows = read_csv(path / "metrics.csv")
    best = None
    for i, row in enumerate(rows, 1):
        require(int(row["epoch"]) == i and all(math.isfinite(float(v)) for v in row.values()), path)
        if best is None or float(row["val_dice"]) > float(best["val_dice"]):
            best = row
        if i - int(best["epoch"]) >= cfg["patience"]:
            require(i == len(rows), "Continued past patience")
    require(len(rows) == meta["epochs_completed"] <= cfg["epochs"]
            and int(best["epoch"]) == meta["best_epoch"]
            and float(best["val_dice"]) == meta["best_val_dice"]
            and abs(meta["reloaded_val_dice"] - meta["best_val_dice"]) < 1e-6
            and (len(rows) == cfg["epochs"] or len(rows)-meta["best_epoch"] == cfg["patience"]), path)
    return {k: float(best["val_" + k]) for k in METRICS}


def test_scores(path, files):
    table = read_test_summary(path / "test_metrics.md")
    if "test_per_image.csv" not in files:
        return {s: {k: float(row[k]) for k in METRICS} for s, row in table.items()}, None
    images = read_images(path / "test_per_image.csv")
    for (s, name), row in images.items():
        require(name == f"TestDataset/{s}/images/{Path(name).name}" and "\\" not in name
                and row[2] <= math.hypot(256, 256), name)
    scores = aggregate(images)
    for s in SUBSETS:
        for k in METRICS:
            tol = .0005 if k == "hd95" else .000005
            require(abs(scores[s][k] - float(table[s][k])) <= tol + 1e-12, f"{path} {s} {k}")
    return scores, images


def strata(runs):
    names = {r["image"] for r in read_csv(ROOT / "data/splits/val.csv")}
    records = {}
    for mode in EVOLUTION[1:]:
        run = runs["local", mode, 42]
        rows = read_csv(run["path"] / "val_failure_features.csv")
        require(len(rows) == len(names) == 145 and {r["image"] for r in rows} == names, mode)
        members = {}
        for row in rows:
            values = {k: float(v) for k, v in row.items() if k not in ("image", "dominant")}
            require(all(math.isfinite(v) for v in values.values()), mode)
            members[row["image"]] = dict(values, dominant=row["dominant"])
        for k in METRICS:
            require(abs(fmean(r[k] for r in members.values()) - run["scores"]["Val"][k]) < 1e-6,
                    f"Validation mean differs for {mode} {k}")
        records[mode] = members
    for key in names:
        for feat in ("area", "contrast"):
            require(len({rows[key][feat] for rows in records.values()}) == 1, key)
    groups = dict(zip(GROUPS, validation_groups(records[B2]).values(), strict=True))
    require([len(g) for g in groups.values()] == [145, 54, 44, 20], "Unexpected strata")
    return records, groups


def load():
    pins = read(PINS)
    reg = check_inputs(pins)
    profile = read(PROFILE)
    validate_benchmark(profile)
    data, keys = {}, None
    for rel, files in pins["runs"].items():
        path = ROOT / rel
        cfg = load_config(path / "config.yaml")
        meta = read(path / "meta.json")
        mode, seed = cfg["mode"], cfg["seed"]
        cloud = rel.startswith("runs_colab/")
        key = ("cloud" if cloud else "local", mode, seed)
        require(key not in data and seed in SEEDS, key)
        require(("L4" if cloud else "4060") in meta["gpu"], path)
        run_id = path.name
        if cloud:
            commit = profile["commit"] if mode in INITIAL else next(
                h.split()[0] for h in pins["history"] if h.startswith("bf14446"))
            expected = identity(path.name, dict(project_commit=commit, medsam_commit=UPSTREAM,
                                                data_sha256=PRANET_SHA256, weights_sha256=WEIGHT))
            run_id = verify(path, "DONE.json", expected)["run_id"]
            require(meta["git_commit"] == commit and cfg["exp_name"] == path.name, path)
        if mode in profile["models"]:
            for k in ("total_params", "trainable_params"):
                require(profile["models"][mode][k] == meta[k], f"{path} {k}")
        val = validate_history(path, cfg, meta)
        scores, images = test_scores(path, files)
        require((images is None) == (mode in (B1, B3, NG)), f"Missing per-image file {path}")
        if images is not None:
            keys = images.keys() if keys is None else keys
            require(images.keys() == keys, f"Unpaired {path}")
        data[key] = dict(path=path, meta=meta, cfg=cfg, hashes=files, run_id=run_id,
                         scores={"Val": val, **scores}, images=images)
    require(len(data) == 30 and len(keys) == 798, "Expected all 30 runs")
    source_ids = set()
    for mode, extra in zip(CONTROLS, (29120, 37665, 45568), strict=True):
        run = data["local", mode, 42]
        meta = run["meta"]
        require(run["cfg"] == dict(data["local", LL, 42]["cfg"], exp_name=mode, mode=mode), mode)
        require((meta["include_ll"], meta["use_gate"], meta["use_spatial"], meta["use_channel"])
                == (True, mode != LL_NG, mode == LL_SP, mode == LL_CH), mode)
        require(meta["sfg_params"] == extra and meta["amp_skips"] == 0, mode)
        audit = read(run["path"] / "audit.json")
        require((audit["frozen_tensors"], audit["max_abs_diff"], audit["amp_skips"],
                 audit["test_images"], audit["source_sha256"]) == (315, 0, 0, 798, meta["source_sha256"]), mode)
        require(all(run["hashes"][k] == v for k, v in audit["sha256"].items()), mode)
        for k in ("total_params", "trainable_params"):
            require(meta[k] == data["local", B2, 42]["meta"][k] + extra, mode)
        lock = (run["path"] / "selection.sha256").read_text(encoding="utf-8").splitlines()
        require(lock == [run["hashes"][k] + "  " + k for k in ("best_model.pth", "config.yaml")], mode)
        source_ids.add(meta["source_sha256"])
    require(len(source_ids) == 1, "Control runs used different source revisions")
    records, groups = strata(data)
    b0 = next(line for line in reg.splitlines() if line.startswith("| B0 |"))
    return dict(runs=data, records=records, groups=groups, profile=profile, pins=pins,
                b0=int(b0.split("|")[3].strip().replace(",", "")))


def series(db, mode, *, mixed=False):
    return [db["runs"]["cloud" if mode in INITIAL or (mixed and s != 42) else "local", mode, s]
            for s in SEEDS]


def single(db, mode):
    return db["runs"]["cloud" if mode in INITIAL else "local", mode, 42]


def summary(runs, scope, metric):
    x = [run["scores"][scope][metric] for run in runs]
    return fmean(x), stdev(x)


def paired(family):
    """One Holm family. Average seeds by keyed image before the two-sided test."""
    first = next(iter(family.values()))[0]["images"]
    keys = sorted(first)
    require(all(run["images"].keys() == first.keys() for seq in family.values() for run in seq),
            "Unpaired keys")
    means = {m: np.mean([[r["images"][k] for k in keys] for r in seq], axis=0)
             for m, seq in family.items()}
    if set(family) == set(TRIO):
        pairs = [(SFG, B2), (LL, B2), (LL, SFG)]
    elif set(family) == {C, D}:
        pairs = [(D, C)]
    else:
        require(set(family) == set(BENCH), "Unknown test family")
        pairs = [(LL, m) for m in SOTA_MODES]
    stats = {}
    for scope, subsets in POOLS.items():
        take = np.array([s in subsets for s, _ in keys])
        for a, b in pairs:
            for metric in ("dice", "hd95"):
                j = METRICS.index(metric)
                stats[a, b, scope, metric] = signed_rank(means[a][take, j] - means[b][take, j])
    for v, p in zip(stats.values(), holm([r["p"] for r in stats.values()]), strict=True):
        v["p_holm"] = p
    return stats


def families(db):
    return {"local": paired({m: series(db, m) for m in TRIO}),
            "mixed": paired({m: series(db, m, mixed=True) for m in TRIO}),
            "mobile": paired({m: series(db, m) for m in MOBILE_MODES}),
            "sota": paired({m: [single(db, m)] for m in BENCH})}
