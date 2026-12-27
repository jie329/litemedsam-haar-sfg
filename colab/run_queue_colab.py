"""Bootstrap from Drive using only the standard library until dependencies are ready."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
from zipfile import ZipFile

DRIVE = Path("/content/drive/MyDrive/LiteMedSAM_Polyp")
WORK = Path("/content/work")
UPSTREAM = "b0fab476e54e631dd412b25e0db9fdf2a2b0f54c"
WEIGHT = "79d8c9dca6db4d69d3f905579e5250af05e859fff9c1f543e89a513c3028ce76"
SPLITS = {
    "train.csv": "47f0a7f3d4fb48149122bbfab8e1b374dfd5f51465e0645245ab27255f547a8d",
    "val.csv": "cb3d8d7e4dfafd7ea91688da788d017e14578b0b0dd6150bf92b913ce871517b",
    "md5_report.json": "fb4a286079cbf31941664ced840a4481ef6a0e76650dcc93d334cd1a51956fde",
}
COUNTS = {"TrainDataset": 1450, "TestDataset/Kvasir": 100, "TestDataset/CVC-ClinicDB": 62,
          "TestDataset/CVC-300": 60, "TestDataset/CVC-ColonDB": 380,
          "TestDataset/ETIS-LaribPolypDB": 196}
MANIFEST = "colab/PACKAGE.json"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_local(src, dst, digest=None):
    if digest and dst.is_file() and sha(dst) == digest:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    shutil.copyfile(src, tmp)
    if digest and sha(tmp) != digest:
        raise ValueError(f"Hash mismatch for {src.name}. Check that the upload finished.")
    tmp.replace(dst)
    return dst


def extract(archive, root, expected):
    """Only unpack manifest-listed regular files into a dedicated local directory."""
    with ZipFile(archive) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or set(names) != expected.keys():
            raise ValueError(f"Archive inventory mismatch in {archive}")
        for info in z.infolist():
            name = info.filename
            rel = PurePosixPath(name)
            dst = root / name
            if (rel.is_absolute() or rel.as_posix() != name or ".." in rel.parts or "\\" in name
                    or ":" in name or info.is_dir() or stat.S_ISLNK(info.external_attr >> 16)
                    or info.file_size > 64 * 1024**2 or not dst.resolve().is_relative_to(root.resolve())):
                raise ValueError(f"Unsafe archive member {name}")
            if dst.is_file() and sha(dst) == expected[name]:
                continue
            if dst.exists():
                raise ValueError(f"Local file changed, refusing to overwrite {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            payload = z.read(info)
            if hashlib.sha256(payload).hexdigest() != expected[name]:
                raise ValueError(f"Unverified package member {name}")
            tmp = dst.with_name(dst.name + ".extracting")
            tmp.write_bytes(payload)
            tmp.replace(dst)


def check_splits(root):
    for name, expected in SPLITS.items():
        path = root / "data/splits" / name
        if sha(path) != expected:
            raise ValueError(f"Locked split or P0 audit changed: {name}")
        if name.endswith(".csv"):
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != (1305 if name == "train.csv" else 145):
                raise ValueError(f"Incorrect split count in {name}")
            for row in rows:
                for k in ("image", "mask"):
                    value = row[k]
                    if ("\\" in value or ":" in value or
                            value != f"TrainDataset/{k}s/{PurePosixPath(value).name}"):
                        raise ValueError(f"Invalid POSIX path in {name}")
    print("Verified locked train=1305, val=145, split_seed=42 and P0 report.", flush=True)


def unpack_code(archive, work):
    key = sha(archive)
    root = work / ("p4b_" + key[:16])
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        raw = z.read(MANIFEST)
    package = json.loads(raw)
    if (package["medsam_commit"] != UPSTREAM or package["weights_sha256"] != WEIGHT
            or package["pairs"] != COUNTS or len(package["data_files"]) != 2 * sum(COUNTS.values())):
        raise ValueError("Unexpected upstream, weights or dataset version")
    extract(archive, root, {**package["files"], MANIFEST: hashlib.sha256(raw).hexdigest()})
    check_splits(root)
    if not (root / "external/MedSAM/tiny_vit_sam.py").is_file():
        raise FileNotFoundError("Missing pinned MedSAM sources")
    print("Project", package["project_commit"], "| MedSAM", UPSTREAM, "| local", root, flush=True)
    return root, package


def stage_data(root, drive, package):
    archive = copy_local(drive / "data_pranet.zip", root / "data_pranet.zip", package["data_sha256"])
    extract(archive, root, package["data_files"])
    for folder, count in COUNTS.items():
        for kind in ("images", "masks"):
            if len(list((root / "data" / folder / kind).iterdir())) != count:
                raise ValueError(f"Unexpected inventory at {folder}/{kind}")
    print("PraNet 2,248 pairs verified on the local disk.", flush=True)


def stage_inputs(root, drive, package):
    copy_local(drive / "lite_medsam.pth", root / "checkpoints/lite_medsam.pth", WEIGHT)
    stage_data(root, drive, package)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("p4b", "p5_mobilesam", "p5_sota"), default="p4b")
    parser.add_argument("--drive-dir", type=Path, default=DRIVE)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--local-code", type=Path, help="Already copied by the notebook")
    parser.add_argument("--prepare-only", action="store_true", help="Offline package check, no GPU jobs")
    args = parser.parse_args()
    drive, work = args.drive_dir.resolve(), args.work_dir.resolve()
    if drive == work or work.is_relative_to(drive):
        parser.error("Use separate local and Drive roots")
    archive = args.local_code or copy_local(drive / "code_repo.zip", work / "code_repo.zip")
    root, package = unpack_code(archive, work)
    sys.path.insert(0, str(root))
    if args.stage != "p4b":
        from colab.p5_pipeline import launch
        launch(args.stage, root, drive, package, args.prepare_only)
        return
    if args.prepare_only:
        stage_inputs(root, drive, package)
        return
    if sys.platform != "linux":
        parser.error("The training queue is for Colab Linux. For offline verification use --prepare-only.")
    import fcntl
    from colab.pipeline import pending, process
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = pending(drive, package)
        if not jobs:
            print("All six Drive jobs are verified. No training or inference needed.")
            return
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--quiet", "-r", "requirements.txt"], cwd=root, check=True)
        stage_inputs(root, drive, package)
        subprocess.run([sys.executable, "scripts/check_env.py"], cwd=root, check=True)
        for name in jobs:
            check_splits(root)
            process(name, root, drive, package)
        if pending(drive, package):
            raise RuntimeError("Incomplete results after synchronization")
        print("All six P4-B experiments are verified in", drive / "runs_colab")


if __name__ == "__main__":
    main()
