"""Import official PraNet ZIPs without rewriting images and verify the six directories."""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from src import ROOT, IMAGE_SIZE
from src.datasets.polyp_dataset import EXTENSIONS, collect_pairs

EXPECTED = {
    "TrainDataset": 1450,
    "TestDataset/Kvasir": 100,
    "TestDataset/CVC-ClinicDB": 62,
    "TestDataset/CVC-300": 60,
    "TestDataset/CVC-ColonDB": 380,
    "TestDataset/ETIS-LaribPolypDB": 196,
}
SOURCES = {
    "TrainDataset": "1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb",
    "TestDataset": "1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao",
}


def import_archive(path: Path, root: Path, name: str):
    with path.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    planned, counts = {}, Counter()
    with ZipFile(path) as z:
        for entry in z.infolist():
            src = PurePosixPath(entry.filename)
            if entry.is_dir() or src.parts[0] == "__MACOSX" or src.name in (".DS_Store", "Thumbs.db"):
                continue
            subset, kind = src.parent.parent.as_posix(), src.parent.name
            if subset == "TrainDataset" and kind == "image":
                kind = "images"  # The official training package uses the singular.
            if (src.parts[0] != name or subset not in EXPECTED or kind not in ("images", "masks")
                    or src.suffix.lower() not in EXTENSIONS
                    or not re.fullmatch(r"[A-Za-z0-9_.-]+", src.name)):
                raise ValueError(f"Unexpected archive member: {entry.filename}")
            dest = root / subset / kind / src.name
            if dest in planned or dest.resolve() != dest or entry.file_size > 32 * 1024**2:
                raise ValueError(f"Unsafe or ambiguous destination: {dest}")
            planned[dest] = entry
            counts[subset, kind] += 1
        for subset, n in EXPECTED.items():
            if subset.split("/")[0] == name:
                if counts[subset, "images"] != n or counts[subset, "masks"] != n:
                    raise ValueError(f"Unexpected archive counts: {counts}")
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f"Failed ZIP CRC check: {bad}")
        for dest, entry in planned.items():
            payload = z.read(entry)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if dest.read_bytes() != payload:
                    raise FileExistsError(f"Existing file differs. Refusing to replace {dest}")
            else:
                with dest.open("xb") as f:
                    f.write(payload)
    return {"source": f"https://drive.google.com/file/d/{SOURCES[name]}/view",
            "sha256": digest, "bytes": path.stat().st_size, "zip_crc_ok": True,
            "images_and_masks": len(planned)}


def validate(root: Path):
    report = {}
    for subset, n in EXPECTED.items():
        pairs = collect_pairs(root, subset)  # verifies stems, readable files and equal sizes
        if len(pairs) != n:
            raise ValueError(f"{subset} expected {n} pairs, got {len(pairs)}")
        invalid = []
        for row in pairs:
            with Image.open(root / row.mask) as mask:
                gray = mask.convert("L")
                scaled = gray.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
                for grid in (gray, scaled):
                    max_val = grid.getextrema()[1]
                    if max_val == 0 or 1 < max_val <= 127:
                        invalid.append(row.mask)
                        break
        report[subset] = dict(pairs=len(pairs), stems_match=True, sizes_match=True,
                              empty_foreground=invalid)
        print(subset, report[subset], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, help="Optional directory of original TrainDataset.zip and TestDataset.zip")
    p.add_argument("--data_root", type=Path, default=ROOT / "data")
    args = p.parse_args()
    root = args.data_root.resolve()
    report = {}
    if args.archives:
        report["archives"] = {
            key: import_archive(args.archives / f"{key}.zip", root, key) for key in SOURCES
        }
    report["inventory"] = validate(root)
    report["passed"] = not any(d["empty_foreground"] for d in report["inventory"].values())
    out = root / "splits" / "pranet_inventory.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if not report["passed"]:
        raise ValueError(f"Empty masks detected, see {out}")
    print(f"Verified {sum(EXPECTED.values())} image/mask pairs. Inventory: {out}")


if __name__ == "__main__":
    main()
