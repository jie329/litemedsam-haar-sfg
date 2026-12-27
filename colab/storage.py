"""Small files are published last. Never treat a partial Drive copy as complete."""
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish(src, dst, expected=None):
    expected = expected or sha(src)
    if dst.is_file() and sha(dst) == expected:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    if sha(tmp) != expected:
        raise IOError(f"Copy verification failed for {dst}")
    tmp.replace(dst)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    if read(path) != obj:
        raise IOError(f"JSON verification failed for {path}")
