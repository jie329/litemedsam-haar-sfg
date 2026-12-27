"""P5 stages called by the standalone run_queue_colab.py bootstrap."""
import shutil
import subprocess
import sys
from urllib.request import urlopen

from colab.pipeline import pending, process
from colab.run_queue_colab import check_splits, copy_local, stage_data
from colab.storage import sha
from src.p5 import INITIAL, PRANET_SHA256, STAGES, check_weights, weight_manifest


def prepare_weight(mode, drive, root, *, offline=False):
    """Prefer an uploaded file. Only publish downloaded bytes after verification."""
    filename, url, expected = INITIAL[mode]
    dest = root / "checkpoints" / filename
    if not dest.exists():
        source = next((p for p in (drive / filename, drive / "checkpoints" / filename)
                       if p.is_file()), None)
        if source is not None:
            copy_local(source, dest, expected)
        elif not offline:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".download")
            with urlopen(url, timeout=180) as response, tmp.open("wb") as target:
                shutil.copyfileobj(response, target)
            check_weights(mode, tmp)
            tmp.replace(dest)
    check_weights(mode, dest)
    print(f"Verified {filename} | SHA-256 {expected}", flush=True)
    return dest


def check_package(root, package, stage):
    if package["data_sha256"] != PRANET_SHA256:
        raise ValueError("Unexpected PraNet archive SHA-256 for P5")
    if package.get("p5_weights") != weight_manifest():
        raise ValueError("Unrecognized P5 initialization manifest")
    check_splits(root)
    for name in STAGES[stage]:
        rel = f"configs/{name}.yaml"
        if sha(root / rel) != package["files"][rel]:
            raise ValueError(f"Changed P5 config {rel}")


def launch(stage, root, drive, package, prepare_only):
    names = STAGES[stage]
    check_package(root, package, stage)
    if prepare_only:
        stage_data(root, drive, package)
        for mode in dict.fromkeys(n.rsplit("_s", 1)[0] for n in names):
            prepare_weight(mode, drive, root, offline=True)
        return
    if sys.platform != "linux":
        raise RuntimeError("P5 queue is for Linux only. Use --prepare-only for offline checks.")
    import fcntl

    with (root / "queue.lock").open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = pending(drive, package, names)
        if not jobs:
            print(f"All {stage} results already verified.")
            return
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--quiet", "-r", "requirements.txt"], cwd=root, check=True)
        subprocess.run([sys.executable, "scripts/check_env.py"], cwd=root, check=True)
        stage_data(root, drive, package)
        for name in jobs:
            check_package(root, package, stage)
            prepare_weight(name.rsplit("_s", 1)[0], drive, root)
            process(name, root, drive, package)
        if pending(drive, package, names):
            raise RuntimeError("Incomplete P5 results")
        print(f"Verified {stage} in {drive / 'runs_colab'}")
