"""Opt-in P4-B epoch recovery. The default training path does not write snapshots."""
from pathlib import Path
import random

import numpy as np
import torch

from colab.storage import publish, read, sha, write_json


def rng_state(generator):
    algorithm, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(algorithm, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(), generator=generator.get_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["generator"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


class EpochRecovery:
    """Rotate two checked snapshots. Frozen tensors come from the pinned initial weights."""

    def __init__(self, directory, cfg, log, model, optimizer, scheduler, scaler, generator):
        self.directory = Path(directory)
        self.cfg, self.log, self.model = cfg, log, model
        self.optimizer, self.scheduler, self.scaler = optimizer, scheduler, scaler
        self.generator = generator
        self.names = [k for k, v in model.named_parameters() if v.requires_grad]
        # P5 comparators fine-tune BN statistics. Preserve their running means,
        # variances and counters for both the current and best epochs. Exclude
        # non-persistent TinyViT caches and keep existing SAM snapshots compatible.
        from src.p5 import SOTA_MODES
        if cfg.get("mode") in SOTA_MODES:
            self.names = list(model.state_dict())
        self.identity = {k: log.meta[k] for k in
                         ("source_sha256", "weights_sha256", "splits_sha256", "medsam_commit")}
        self.best = None
        self.sessions = []

    def restore(self):
        slots = []
        found = False
        for slot in (0, 1):
            record = self.directory / f"epoch{slot}.json"
            if record.is_file():
                found = True
                try:
                    index = read(record)
                except ValueError:
                    continue
                if (isinstance(index, dict) and type(index.get("epoch")) is int
                        and index["epoch"] % 2 == slot and isinstance(index.get("sha256"), str)):
                    slots.append((index, record.with_suffix(".pt")))
        if not found:
            return None
        for index, path in sorted(slots, key=lambda x: -x[0]["epoch"]):
            if not path.is_file() or sha(path) != index["sha256"]:
                continue  # an interrupted copy may have overwritten the older slot
            obj = torch.load(path, map_location="cpu", weights_only=True)
            if (obj["cfg"] != self.cfg or obj["identity"] != self.identity
                    or set(obj["current"]) != set(self.names) or set(obj["best"]) != set(self.names)
                    or index["epoch"] != len(obj["history"])):
                raise ValueError("Incompatible epoch snapshot or changed inputs")
            self.sessions = obj["sessions"]
            self.best = obj["best"]
            best_row = max(obj["history"], key=lambda r: r["val_dice"])
            if (best_row["val_dice"] != obj["progress"]["best_dice"]
                    or index["epoch"] - best_row["epoch"] != obj["progress"]["stale"]):
                raise ValueError("Inconsistent validation history")
            for row in obj["history"]:
                self.log.log_epoch(row)
            self._load_parameters(self.best)
            self.log.save_best(self.model, best_row, self.cfg)
            self._load_parameters(obj["current"])
            self.optimizer.load_state_dict(obj["optimizer"])
            self.scheduler.load_state_dict(obj["scheduler"])
            self.scaler.load_state_dict(obj["scaler"])
            self.log.update(resumed_epoch=index["epoch"], previous_sessions=self.sessions)
            restore_rng(obj["rng"], self.generator)
            print(f"Resumed through epoch {index['epoch']}", flush=True)
            return obj["progress"]
        raise IOError("No intact epoch snapshot. Previous state retained.")

    @torch.no_grad()
    def _load_parameters(self, values):
        state = self.model.state_dict()
        for name in self.names:
            state[name].copy_(values[name])

    def save(self, **progress):
        epoch = len(self.log.history)
        params = self.model.state_dict()
        current = {k: params[k].detach().to("cpu", copy=True) for k in self.names}
        if progress["stale"] == 0:
            self.best = current
        if self.best is None:
            raise RuntimeError("Missing validation-selected state")
        session = dict(through_epoch=epoch, gpu=self.log.meta["gpu_name"], torch=self.log.meta["pytorch"])
        snapshot = dict(cfg=self.cfg, identity=self.identity, history=self.log.history,
                        current=current, best=self.best, progress=progress, rng=rng_state(self.generator),
                        optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                        scaler=self.scaler.state_dict(), sessions=[*self.sessions, session])
        local = self.log.path / "epoch.tmp"
        torch.save(snapshot, local)
        target = self.directory / f"epoch{epoch % 2}.pt"
        digest = sha(local)
        publish(local, target, digest)
        write_json(target.with_suffix(".json"), dict(epoch=epoch, sha256=digest))
        local.unlink()
