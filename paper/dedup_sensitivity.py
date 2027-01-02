"""Audit PraNet frames and replay the post-hoc P7 sensitivity analyses offline."""
import argparse
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.summarize_p4b import METRICS, POOLS, SUBSETS, holm, read_images, signed_rank
from src import ROOT
from src.datasets.polyp_dataset import _index
from src.utils.logger import load_config, sha256


P7 = ROOT / "outputs/p7"
TABLES = P7 / "tables"
TABLE_MANIFEST = "3bc7b963689e81eb9544f5e72924bc6f5ca817a70d75181603344fe7f86b47d8"
FIELDS = ("image_raw", "rgb", "mask_raw", "binary", "rgb_binary")
POLICIES = ("original", "rgb_global", "pair_global", "rgb_pool", "pair_pool", "rgb_maskmean_pool")
STATS = ("n", "nonzero", "median", "w", "p", "p_holm")
ALPHA = 0.05


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, digest):
    check(sha256(path) == digest, f"SHA-256 mismatch: {path}")
    return path


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raster(payload, mask):
    """Include the native width and height. No resizing or training transforms."""
    with Image.open(BytesIO(payload)) as im:
        if mask:
            gray = np.asarray(im.convert("L"))
            pixels = (gray > (0 if gray.max() <= 1 else 127)).tobytes()
        else:
            pixels = im.convert("RGB").tobytes()
        return im.size, str(im.size).encode("ascii") + pixels


def image_record(data, split, subset, image, mask, pin=None):
    source, label = (data / image).read_bytes(), (data / mask).read_bytes()
    size, rgb = raster(source, False)
    dimensions, binary = raster(label, True)
    check(size == dimensions, f"Image/mask dimensions differ: {image}")
    if pin is not None:
        for field, payload in (("md5", source), ("mask_md5", label), ("rgb_md5", rgb)):
            check(hashlib.md5(payload, usedforsecurity=False).hexdigest() == pin[field],
                  f"Split fingerprint changed: {image} ({field})")
    x, y = digest(rgb), digest(binary)
    return dict(split=split, subset=subset, image=image, mask=mask, size=str(size),
                image_raw=digest(source), mask_raw=digest(label), rgb=x, binary=y,
                rgb_binary=digest(bytes.fromhex(x + y)))


def paths(data, folder):
    images = _index(data / folder / "images", data)
    masks = _index(data / folder / "masks", data)
    check(images.keys() == masks.keys(), f"Unmatched image and mask names in {folder}")
    return {images[k].relative_to(data).as_posix(): masks[k].relative_to(data).as_posix()
            for k in sorted(images)}


def inventory(data, splits, lock, expected):
    for name, value in lock["splits"].items():
        verified(splits / name, value)
    train = paths(data, "TrainDataset")
    records = []
    for split in ("train", "val"):
        for pin in read_rows(splits / f"{split}.csv"):
            image, mask = pin["image"], pin["mask"]
            check(train.pop(image, None) == mask, f"Split membership mismatch: {image}")
            records.append(image_record(data, split, "TrainDataset", image, mask, pin))
    check(not train, "Unassigned development images")
    for subset, size in SUBSETS.items():
        pairs = paths(data, "TestDataset/" + subset)
        check(len(pairs) == size, f"Incorrect record count for {subset}")
        records.extend(image_record(data, "test", subset, p, m) for p, m in pairs.items())
    files = {"data/" + r[k]: r[k + "_raw"] for r in records for k in ("image", "mask")}
    check(len(files) == 2 * len(records) and digest(json.dumps(files, sort_keys=True).encode()) == expected,
          "File inventory differs from the original P6 benchmark")
    verify_matches(data, records)
    return records


def groups(items, key):
    result = defaultdict(list)
    for item in items:
        result[key(item)].append(item)
    return result


def verify_matches(data, records):
    """Confirm hash matches directly, keeping only one group in memory at a time."""
    def content(row, field):
        if field == "rgb_binary":
            return row["rgb"], row["binary"]
        mask = field in ("mask_raw", "binary")
        payload = (data / row["mask" if mask else "image"]).read_bytes()
        return payload if field.endswith("_raw") else raster(payload, mask)[1]

    for field in FIELDS:
        for batch in groups(records, lambda r: r[field]).values():
            if len(batch) > 1:
                first = content(batch[0], field)
                check(all(content(row, field) == first for row in batch[1:]),
                      f"Inconsistent bytes in {field} group for {batch[0]['image']}")


def duplicates(records, subsets):
    counts, members = [], []
    test = [r for r in records if r["split"] == "test"]
    dev = [r for r in records if r["split"] != "test"]

    def report(scope, rows, partition=None):
        for field in FIELDS:
            n_groups = n_members = 0
            for key, batch in sorted(groups(rows, lambda r: r[field]).items()):
                if len(batch) < 2 or (partition and len(set(map(partition, batch))) < 2):
                    continue
                n_groups += 1
                n_members += len(batch)
                for r in sorted(batch, key=lambda item: item["image"]):
                    members.append(dict(scope=scope, key=field, sha256=key, n=len(batch),
                                        split=r["split"], subset=r["subset"], image=r["image"], mask=r["mask"]))
            counts.append(dict(scope=scope, key=field, groups=n_groups, members=n_members,
                               excess_within_scope=n_members - n_groups))

    for s in subsets:
        report(s, [r for r in test if r["subset"] == s])
    report("across_test", test, lambda r: r["subset"])
    report("test_vs_dev", records, lambda r: r["split"] == "test")
    report("all_test", test)
    for split in ("train", "val"):
        report("test_vs_" + split, test + [r for r in dev if r["split"] == split], lambda r: r["split"])
    report("dev_internal", dev)
    report("train_vs_val", dev, lambda r: r["split"])
    for a, b in combinations(subsets, 2):
        report(f"{a} vs {b}", [r for r in test if r["subset"] in (a, b)], lambda r: r["subset"])
    return counts, members


def representatives(test):
    """Input order is lexicographic by (subset, relative image path)."""
    labels = defaultdict(set)
    for r in test:
        labels[r["rgb"]].add(r["binary"])
    rgb, pair = {}, {}
    result = []
    for r in test:
        image = r["image"]
        a = rgb.setdefault(r["rgb"], image)
        b = pair.setdefault(r["rgb_binary"], image)
        result.append(dict(subset=r["subset"], image=image, mask=r["mask"], rgb_sha256=r["rgb"],
                           binary_sha256=r["binary"], duplicate_rgb_different_masks=int(len(labels[r["rgb"]]) > 1),
                           keep_rgb=int(a == image), rgb_representative=a, keep_pair=int(b == image),
                           pair_representative=b))
    return result


def select(test, reps, policy, subsets):
    """Each returned list contributes one equally weighted observation to its pool."""
    indices = [i for i, r in enumerate(test) if r["subset"] in subsets]
    if policy == "original":
        return [[i] for i in indices]
    if policy in ("rgb_global", "pair_global"):
        flag = "keep_" + policy.split("_")[0]
        return [[i] for i in indices if reps[i][flag]]
    if policy in ("rgb_pool", "pair_pool"):
        field = "rgb" if policy == "rgb_pool" else "rgb_binary"
        return [[g[0]] for g in groups(indices, lambda i: test[i][field]).values()]
    check(policy == "rgb_maskmean_pool", f"Unknown policy: {policy}")
    # Collapse identical masks before averaging. A frequently duplicated annotation
    # must not receive more weight than a different mask of the same frame.
    return [[g[0] for g in groups(frame, lambda i: test[i]["binary"]).values()]
            for frame in groups(indices, lambda i: test[i]["rgb"]).values()]


def selections(test, reps, pools):
    return {policy: {scope: select(test, reps, policy, subsets) for scope, subsets in pools.items()}
            for policy in POLICIES}


def score_paths(plan, lock, ledger, manifest):
    """Resolve the historic local scores and the extension without loading any checkpoint."""
    paths_by_run = {}
    name = "test_per_image.csv"
    for rel, files in ledger["runs"].items():
        if not rel.startswith("runs/"):
            continue
        path = ROOT / rel
        cfg = load_config(verified(path / "config.yaml", files["config.yaml"]))
        key = cfg["mode"], cfg["seed"]
        if key[0] not in plan["models"]:
            continue
        check(key not in paths_by_run, f"Duplicate historical run: {key}")
        if key == ("p3_no_gate", 42):
            separate = f"outputs/p7/hf_only_s42/{name}"
            paths_by_run[key] = verified(ROOT / separate, lock["sha256"][separate])
        else:
            paths_by_run[key] = verified(path / name, files[name])
    for job in plan["jobs"]:
        key = job["mode"], job["seed"]
        directory = P7 / "runs" / f"{key[0]}_s{key[1]}"
        receipt = json.loads(verified(directory / "audit.json", manifest["audits"][directory.name]).read_bytes())
        check(key not in paths_by_run and receipt["exp_name"] == directory.name
              and receipt["registration_sha256"] == manifest["lock"], f"Invalid P7 receipt: {key}")
        paths_by_run[key] = verified(directory / name, receipt["sha256"][name])
    check(set(paths_by_run) == set(product(plan["models"], plan["seeds"])), "Incomplete score matrix")
    return paths_by_run


def seed_means(plan, test, reps, scores):
    keys = [(r["subset"], r["image"]) for r in test]
    check(keys == sorted(set(keys)), "Expected unique sorted test keys")
    expected = set(keys)
    by_path = {key[1]: key for key in keys}
    check(len(by_path) == len(keys), "Ambiguous image paths")
    for run, values in scores.items():
        check(values.keys() == expected, f"Unpaired scores: {run}")
        for key, rep in zip(keys, reps, strict=True):
            if not rep["keep_pair"]:
                reference = rep["pair_representative"]
                check(np.array_equal(values[key], values[by_path[reference]]),
                      f"Conflicting scores for identical image and mask: {run}, {key}")
    return {m: np.mean([[scores[m, s][key] for key in keys] for s in plan["seeds"]], axis=0)
            for m in plan["models"]}


def pool_means(means, selected):
    return {scope: {model: np.array([x[g[0]] if len(g) == 1 else np.mean(x[g], axis=0)
                                     for g in units])
                    for model, x in means.items()}
            for scope, units in selected.items()}


def family_tests(inputs, spec, endpoints):
    rows = []
    for scope, scores in inputs.items():
        for contrast, (left, right) in spec["contrasts"].items():
            for metric in endpoints:
                j = METRICS.index(metric)
                delta = scores[left][:, j] - scores[right][:, j]
                rows.append(dict(contrast=contrast, left=left, right=right, scope=scope, metric=metric,
                                 **signed_rank(delta)))
    check(len(rows) == spec["n"], "Unexpected family size")
    for row, adjusted in zip(rows, holm([r["p"] for r in rows]), strict=True):
        row["p_holm"] = adjusted
    return rows


def compare(family, policy, rows, official):
    def change(old, new):
        if (old < ALPHA) == (new < ALPHA):
            return "same"
        return "gain" if new < ALPHA else "loss"

    for row, ref in zip(rows, official, strict=True):
        check(all(row[k] == ref[k] for k in ("contrast", "left", "right", "scope", "metric")),
              f"Unexpected formal comparison order: {family}, {row}")
        if policy == "original":
            for k in STATS:
                check(row[k] == float(ref[k]), f"Formal replay failed at {family}, {k}: {row} vs {ref}")
        yield dict(family=family, policy=policy, **row,
                   **{"official_" + k: ref[k] for k in STATS},
                   raw_change=change(float(ref["p"]), row["p"]),
                   holm_change=change(float(ref["p_holm"]), row["p_holm"]),
                   analysis="official replay" if policy == "original" else "post-hoc sensitivity analysis")


def counts(policy, family, contrasts, rows):
    for label in ("all", *contrasts):
        part = [r for r in rows if label == "all" or r["contrast"] == label]
        yield dict(policy=policy, family=family, contrast=label, tests=len(part),
                   raw_lt_05=sum(r["p"] < ALPHA for r in part),
                   holm_lt_05=sum(r["p_holm"] < ALPHA for r in part),
                   min_holm=min(r["p_holm"] for r in part),
                   **{f"{kind}_{action}": sum(r[kind + "_change"] == action for r in part)
                      for kind in ("raw", "holm") for action in ("gain", "loss")})


def sensitivity(plan, means, selected, official):
    results, analyses, summary = {}, [], []
    for policy, pools in selected.items():
        inputs = pool_means(means, pools)
        for family, spec in plan["families"].items():
            tests = family_tests(inputs, spec, plan["endpoints"])
            rows = list(compare(family, policy, tests, official[family]))
            analyses.extend(rows)
            summary.extend(counts(policy, family, spec["contrasts"], rows))
            if policy in ("rgb_global", "pair_global"):
                suffix = "" if policy == "rgb_global" else "_pair"
                results[family + suffix] = rows
    results["all_analyses"] = analyses
    results["significance_counts"] = summary
    results["decision_changes"] = [r for r in analyses
                                   if r["raw_change"] != "same" or r["holm_change"] != "same"]
    return results


def median_windows(test, means, pools, left, right):
    """One-based positions of ordered signed Dice differences, including zeros."""
    j = METRICS.index("dice")
    d = np.round(means[left][:, j] - means[right][:, j], 12)
    centers, windows = [], []
    for scope, subsets in pools.items():
        order = sorted((i for i, r in enumerate(test) if r["subset"] in subsets), key=d.__getitem__)
        n = len(order)
        a, b = (n + 1) // 2, n // 2 + 1
        value = float(median(d[order]))
        ties = [rank for rank, i in enumerate(order, 1) if d[i] == value]
        centers.append(dict(scope=scope, n=n, left=a, right=b, median=f"{value:.12f}",
                            tie_first=min(ties, default=None), tie_last=max(ties, default=None),
                            tie_count=len(ties), covers_both=a in ties and b in ties))
        for rank, i in enumerate(order, 1):
            if a - 10 <= rank <= b + 10 or rank in ties:
                windows.append(dict(scope=scope, rank=rank, image=test[i]["image"],
                                    **{m: repr(float(means[m][i, j])) for m in (left, right)},
                                    delta_12dp=f"{d[i]:+.12f}", at_median=rank in (a, b), tied=rank in ties))
    return centers, windows


def output_directory(out, root=ROOT):
    target = out.resolve()
    for rel in ("outputs/p6", "outputs/p7", "runs", "runs_colab", "data", "configs", "splits", "paper", ".git"):
        check(not target.is_relative_to((root / rel).resolve()), f"Protected output path: {target}")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Use a new or empty output directory: {target}")
    return target


def write_tables(out, tables):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if name == "decision_changes":
            columns = list(tables["all_analyses"][0])
        elif name == "mask_variants":
            columns = list(tables["representatives"][0])
        elif name == "duplicate_members":
            columns = ["scope", "key", "sha256", "n", "split", "subset", "image", "mask"]
        else:
            columns = list(rows[0])
        with (out / f"{name}.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def run(out, inventory_only=False):
    out = output_directory(out)
    lock = json.loads((ROOT / "configs/p7_lock.json").read_bytes())

    def pinned(name):
        return json.loads(verified(ROOT / name, lock["sha256"][name]).read_bytes())

    plan = pinned("configs/p7_plan.json")
    ledger = pinned("paper/P6_INPUTS.json")
    records = inventory(ROOT / "data", ROOT / "splits", lock, ledger["inventory"])
    test = sorted((r for r in records if r["split"] == "test"), key=lambda r: (r["subset"], r["image"]))
    reps = representatives(test)
    counts_table, members = duplicates(records, SUBSETS)
    selected = selections(test, reps, POOLS)
    sizes = [dict(policy=policy, **{s: len(g) for s, g in pools.items()}) for policy, pools in selected.items()]
    check(sizes[0] == dict(policy="original", **plan["pools"]), "Incorrect formal pool sizes")
    tables = dict(inventory=records, duplicate_counts=counts_table, duplicate_members=members,
                  representatives=reps, mask_variants=[r for r in reps if r["duplicate_rgb_different_masks"]],
                  pool_sizes=sizes)
    print(f"{len(records)} pairs, {len(test)} test records, {sum(r['keep_rgb'] for r in reps)} unique RGB frames")
    if not inventory_only:
        manifest = json.loads(verified(TABLES / "manifest.json", TABLE_MANIFEST).read_bytes())
        verified(ROOT / "configs/p7_lock.json", manifest["lock"])
        paths_by_run = score_paths(plan, lock, ledger, manifest)
        scores = {k: read_images(p) for k, p in paths_by_run.items()}
        means = seed_means(plan, test, reps, scores)
        official = {f: read_rows(verified(TABLES / f"{f}.csv", manifest["tables"][f"{f}.csv"]))
                    for f in plan["families"]}
        tables.update(sensitivity(plan, means, selected, official))
        scopes = {s: v for s, v in POOLS.items() if s == "CVC-ColonDB" or len(v) > 1}
        b5 = plan["families"]["P7-B"]["contrasts"]["B5"]
        tables["B5_medians"], tables["B5_windows"] = median_windows(test, means, scopes, *b5)
        tables["input_digests"] = [dict(model=m, seed=s, path=p.relative_to(ROOT).as_posix(), sha256=sha256(p))
                                   for (m, s), p in sorted(paths_by_run.items())]
        print(f"Replayed {len(scores)} score files and {len(tables['all_analyses'])} paired tests")
    write_tables(out, tables)
    print(f"Wrote {len(tables)} CSV files to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New or empty directory outside the archives")
    parser.add_argument("--inventory-only", action="store_true", help="Audit images and masks without run records")
    args = parser.parse_args()
    run(args.out, args.inventory_only)
