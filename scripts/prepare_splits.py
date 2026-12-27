"""Build the fixed holdout and audit raw bytes and decoded RGB across datasets."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ROOT
from src.datasets.polyp_dataset import (TEST_SUBSETS, collect_pairs, split_pool, write_pairs)


def duplicates(left, right):
    by_file = defaultdict(set)
    by_pixels = defaultdict(list)
    for row in left:
        by_file[row.md5].add(row)
        by_pixels[row.rgb_md5].append(row)
    matches = []
    for b in right:
        candidates = by_file.get(b.md5, set()).union(by_pixels.get(b.rgb_md5, []))
        for a in sorted(candidates, key=lambda p: p.image):
            matches.append({"first": a.image, "second": b.image,
                            "rgb_md5": a.rgb_md5 if a.rgb_md5 == b.rgb_md5 else None,
                            "file_md5": a.md5 if a.md5 == b.md5 else None})
    return matches


def prepare(root, seed=42, smoke=False):
    root = Path(root).resolve()
    if smoke and not (root / ".synthetic").is_file():
        raise ValueError("--smoke is reserved for generated fixtures")
    pool = collect_pairs(root)
    train, val = split_pool(pool, seed, smoke)
    report = {
        "seed": seed, "synthetic": smoke, "train_pool": len(pool), "train": len(train),
        "val": len(val), "train_val_duplicates": duplicates(train, val),
        "test_subsets": {}, "train_test_duplicates": [],
    }
    for name in TEST_SUBSETS:
        subset = Path("TestDataset") / name
        if not (root / subset).is_dir():
            report["test_subsets"][name] = {"status": "missing"}
            continue
        tests = collect_pairs(root, subset)
        matches = duplicates(pool, tests)
        report["test_subsets"][name] = {
            "status": "checked", "count": len(tests),
            "rgb_matches": sum(x["rgb_md5"] is not None for x in matches),
            "file_matches": sum(x["file_md5"] is not None for x in matches),
        }
        report["train_test_duplicates"].extend(matches)
    missing = [n for n, r in report["test_subsets"].items() if r["status"] == "missing"]
    blocked = bool(report["train_val_duplicates"] or report["train_test_duplicates"])
    report["status"] = "overlap" if blocked else ("incomplete" if missing else "checked")
    out = root / "splits"
    out.mkdir(parents=True, exist_ok=True)
    audit = out / "md5_report.json"
    audit.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TrainDataset: {len(pool)} | train={len(train)} val={len(val)} | seed={seed}")
    for name, details in report["test_subsets"].items():
        print(f"{name}: {details}")
    print(f"MD5 audit: {report['status']} | {audit}")
    if blocked:
        raise ValueError("Exact overlap found. Review md5_report.json. No new CSVs written.")
    if missing:
        print("WARNING: missing subsets remain unaudited. Re-run before formal experiments.")
    write_pairs(out / "train.csv", train)
    write_pairs(out / "val.csv", val)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", type=Path, default=ROOT / "data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Only for generated synthetic fixtures")
    args = p.parse_args()
    prepare(args.data_root, args.seed, args.smoke)


if __name__ == "__main__":
    main()
