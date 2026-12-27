"""Build the private upload kit from committed code and the original audited PraNet files."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from colab.run_queue_colab import COUNTS, MANIFEST, SPLITS, UPSTREAM, WEIGHT, check_splits, sha
from src.p5 import PRANET_SHA256, STAGES, weight_manifest

DEST = ROOT / "colab_upload_pack"


def git(path, *args):
    return subprocess.check_output(["git", "-c", "safe.directory=" + path.as_posix(),
                                    "-c", "core.autocrlf=false", "-C", str(path), *args])


def archive(path, commit):
    raw = git(path, "archive", "--format=zip", commit)
    with ZipFile(io.BytesIO(raw)) as z:
        return {info.filename: z.read(info) for info in z.infolist() if not info.is_dir()}


def write_archive(target, files):
    hashes = {}
    tmp = target.with_suffix(".zip.part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, source in sorted(files.items()):
            value = source.read_bytes() if isinstance(source, Path) else source
            hashes[name] = hashlib.sha256(value).hexdigest()
            # Fixed ZIP timestamps keep identical inputs reproducible.
            z.writestr(ZipInfo(name), value, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(tmp) as z:
        if z.namelist() != sorted(hashes):
            raise ValueError("ZIP inventory mismatch")
        for name, digest in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f"ZIP round-trip mismatch in {name}")
    tmp.replace(target)
    return hashes


def data_inventory():
    from scripts.verify_pranet import validate
    from src.datasets.polyp_dataset import load_holdout

    data = ROOT / "data"
    audit = validate(data)
    if any(audit[k]["pairs"] != n or audit[k]["empty_foreground"] for k, n in COUNTS.items()):
        raise ValueError("Input validation failed")
    load_holdout(data, 42)
    files = {}
    for subset, n in COUNTS.items():
        for kind in ("images", "masks"):
            paths = list((data / subset / kind).iterdir())
            if len(paths) != n or any(not p.is_file() or p.resolve() != p for p in paths):
                raise ValueError(f"Unexpected files in {subset}/{kind}")
            files.update({p.relative_to(ROOT).as_posix(): p for p in paths})
    return files


def existing_data_hashes(data_zip):
    """Hash archive members without unpacking, changing or re-splitting the dataset."""
    if sha(data_zip) != PRANET_SHA256:
        raise ValueError("Expected the exact audited data_pranet.zip")
    with ZipFile(data_zip) as z:
        if len(z.namelist()) != 2 * sum(COUNTS.values()):
            raise ValueError("Incomplete PraNet archive")
        return {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}


def check_code_files(files):
    for key in files:
        top = key.split("/")[0].lower()
        if (top in {"outputs", "work", "checkpoints", ".venv", "colab_upload_pack", ".git"}
                or top.startswith("runs") or key.lower().endswith((".pt", ".pth", ".zip", ".bin", ".safetensors"))
                or (top == "data" and key not in {"data/splits/" + name for name in SPLITS})):
            raise ValueError(f"Unexpected file in code archive: {key}")
    required = {"configs/" + name + ".yaml" for jobs in STAGES.values() for name in jobs}
    required.update("data/splits/" + name for name in SPLITS)
    required.update(("external/MedSAM/tiny_vit_sam.py", "src/models/mobilesam.py", "src/models/sota.py",
                     "colab/p5_pipeline.py", "scripts/summarize_p5.py", "scripts/benchmark_p5.py"))
    if not required.issubset(files):
        raise ValueError(f"Missing P5 code members: {sorted(required - files.keys())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-only", action="store_true", help="Reuse the byte-locked PraNet ZIP")
    args = parser.parse_args()
    check_splits(ROOT)
    if sha(ROOT / "checkpoints/lite_medsam.pth") != WEIGHT:
        raise ValueError("Official checkpoint hash mismatch")
    if git(ROOT, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Build from a clean, committed checkout")
    commit = git(ROOT, "rev-parse", "HEAD").decode().strip()
    files = archive(ROOT, commit)
    if any(k.split("/")[0] in {"outputs", "runs", "data", "external", "work", "checkpoints",
                              ".venv", "colab_upload_pack", ".git"} for k in files):
        raise ValueError("Unexpected project files in Git")
    upstream = archive(ROOT / "external/MedSAM", UPSTREAM)
    files.update({"external/MedSAM/" + k: v for k, v in upstream.items()})
    for name in SPLITS:
        key = "data/splits/" + name
        files[key] = (ROOT / key).read_bytes()
    check_code_files(files)
    DEST.mkdir(exist_ok=True)
    data_zip = DEST / "data_pranet.zip"
    data_hashes = (existing_data_hashes(data_zip) if args.code_only
                   else write_archive(data_zip, data_inventory()))
    manifest = dict(project_commit=commit, medsam_commit=UPSTREAM, weights_sha256=WEIGHT,
                    p5_weights=weight_manifest(),
                    files={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                    data_sha256=sha(data_zip), data_files=data_hashes, pairs=COUNTS)
    files[MANIFEST] = json.dumps(manifest, sort_keys=True, indent=2).encode()
    write_archive(DEST / "code_repo.zip", files)
    if not args.code_only:
        for name in ("colab_p4b_runner.ipynb", "COLAB_QUICKSTART.md"):
            (DEST / name).write_bytes(files["colab/" + name])
    check_splits(ROOT)
    print("Source", commit, "upstream", UPSTREAM, "members", len(files), len(data_hashes))
    for path in sorted(DEST.iterdir()):
        print(path.name, path.stat().st_size, sha(path))


if __name__ == "__main__":
    main()
