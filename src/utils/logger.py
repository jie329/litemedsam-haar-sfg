"""Local record of provenance, best-by-validation model, and epoch curves."""
import csv
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import yaml

from src import OFFICIAL, ROOT
from src.utils.runtime import parameter_counts

COLUMNS = ("epoch", "train_loss", "val_dice", "val_iou", "val_hd95", "val_nsd",
           "peak_vram_gb", "epoch_sec")


def sha256(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revision(path):
    if not (path / ".git").exists():
        manifest = ROOT / "colab" / "PACKAGE.json"
        if manifest.is_file() and path in (ROOT, OFFICIAL):
            key = "project_commit" if path == ROOT else "medsam_commit"
            return json.loads(manifest.read_text(encoding="utf-8"))[key]
        return None
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={path.resolve().as_posix()}", "-C", str(path),
             "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hash():
    digest = hashlib.sha256()
    files = list(ROOT.glob("*.py"))
    for name in ("src", "scripts", "colab"):
        files.extend((ROOT / name).rglob("*.py"))
    for file in sorted(files):
        digest.update(file.relative_to(ROOT).as_posix().encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def load_config(path):
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


class RunLogger:
    def __init__(self, config, model, root, train, val, *, runs_root=None):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        parent = ROOT / "runs" if runs_root is None else runs_root
        self.path = parent / f"{config['exp_name']}_{stamp}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.best = self.path / "best_model.pth"
        self.history = []
        (self.path / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        gpu_name = torch.cuda.get_device_name()
        self.meta = dict(
            seed=config["seed"], split_seed=config.get("split_seed", config["seed"]),
            git_commit=revision(ROOT), medsam_commit=revision(OFFICIAL),
            source_sha256=source_hash(), python=platform.python_version(),
            gpu=gpu_name, gpu_name=gpu_name, platform=platform.system(), num_workers=config["num_workers"],
            pytorch=str(torch.__version__), cuda=torch.version.cuda,
            vram_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
            vram_statistic="torch.cuda.max_memory_allocated / 2**30",
            train_count=len(train), val_count=len(val), lora_targets=model.lora_targets,
            random_init=config["random_init"], synthetic=config["smoke"],
            selection="max val_dice", **parameter_counts(model),
            splits_sha256={n: sha256(root / "splits" / n) for n in ("train.csv", "val.csv")},
            weights_sha256=None if config["random_init"] else sha256(ROOT / config["checkpoint"]),
        )
        self.update(status="running")
        with (self.path / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNS)

    def update(self, **values):
        self.meta.update(values)
        (self.path / "meta.json").write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    def log_epoch(self, row):
        self.history.append(row)
        with (self.path / "metrics.csv").open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)

    def save_best(self, model, row, config):
        tmp = self.best.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "epoch": row["epoch"], "val_dice": row["val_dice"],
                    "config": config}, tmp)
        tmp.replace(self.best)
        self.update(best_epoch=row["epoch"], best_val_dice=row["val_dice"])

    def plot(self):
        os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "mpl"))
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator

        fig = Figure(figsize=(10, 6.2), layout="constrained")
        x = [r["epoch"] for r in self.history]
        axes = fig.subplots(2, 2).ravel()
        groups = [("Training loss", ("train_loss",)), ("Validation overlap", ("val_dice", "val_iou")),
                  ("Validation HD95 (px)", ("val_hd95",)), ("Validation NSD @ 2 px", ("val_nsd",))]
        for ax, (title, fields) in zip(axes, groups):
            for i, field in enumerate(fields):
                values = [r[field] for r in self.history]
                label = f"{field}  {values[-1]:.5f}" if len(x) == 1 else field
                ax.plot(x, values, marker=("o", "x")[i], markersize=5,
                        color=("#006b76", "#c25b1a")[i], label=label)
            if len(fields) > 1 or len(x) == 1:
                ax.legend(frameon=False)
            if fields[0] in ("val_dice", "val_nsd"):
                ax.set_ylim(-0.03, 1.03)
            ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
            ax.set_xlabel("Epoch")
            if len(x) == 1:
                ax.set_xticks(x)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        suffix = "  /  synthetic smoke test" if self.meta["synthetic"] else ""
        fig.suptitle(f"{self.path.name.rsplit('_', 3)[0]}{suffix}", fontsize=14, fontweight="bold")
        fig.savefig(self.path / "curves.png", dpi=150)
