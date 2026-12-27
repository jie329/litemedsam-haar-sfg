"""Offline protocol checks only. No training subprocess or test dataset is used."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import random
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

import eval_test
import train_baseline
from colab import pipeline
from colab.recovery import EpochRecovery
from colab.run_queue_colab import COUNTS, UPSTREAM, WEIGHT, extract
from colab.storage import read, sha, write_json
from src import ROOT
from src.utils import logger
from src.utils.p2 import LOCKED_SPLITS


class ColabProtocol(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.drive = self.root / "drive"
        self.package = dict(weights_sha256=WEIGHT, medsam_commit=UPSTREAM, project_commit="fixture",
                            data_sha256="unit-test")
        self.name = pipeline.JOBS[0]
        self.args = ["--config", str(ROOT / "configs" / (self.name + ".yaml"))]

    def test_workers_override_and_legacy_config(self):
        before = train_baseline.configuration(self.args)
        self.assertEqual(before["num_workers"], 0)
        self.assertEqual(train_baseline.configuration([*self.args, "--num_workers", "2"]),
                         dict(before, num_workers=2))
        for bad in ("-1", "1.5"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                train_baseline.configuration([*self.args, "--num_workers", bad])
        legacy = train_baseline.configuration(["--config", str(ROOT / "configs/baseline2_lora.yaml")])
        self.assertNotIn("split_seed", legacy)
        self.assertEqual(legacy["seed"], 42)

    def test_logger_with_packaged_revisions_and_platform(self):
        path = self.root
        write_json(path / "colab/PACKAGE.json", self.package)
        (path / "splits").mkdir()
        for n in LOCKED_SPLITS:
            (path / "splits" / n).write_bytes(b"unit test")
        cfg = train_baseline.configuration([*self.args, "--num_workers", "2"])
        (path / "checkpoints").mkdir()
        (path / cfg["checkpoint"]).write_bytes(b"unit test")
        model = torch.nn.Linear(1, 1)
        model.lora_targets = []
        with (patch.object(logger, "ROOT", path), patch.object(logger, "OFFICIAL", path / "external"),
              patch("torch.cuda.get_device_name", return_value="Fixture GPU"),
              patch("torch.cuda.get_device_properties") as properties):
            properties.return_value.total_memory = 8 * 2**30
            log = logger.RunLogger(cfg, model, path, [], [])
            meta = read(log.path / "meta.json")
        self.assertEqual([meta[k] for k in ("seed", "split_seed", "num_workers")], [123, 42, 2])
        self.assertEqual(meta["platform"], platform.system())
        self.assertEqual(meta["gpu_name"], meta["gpu"])
        self.assertEqual(meta["git_commit"], "fixture")
        self.assertEqual(meta["medsam_commit"], UPSTREAM)

    def test_no_backslashes_or_unsafe_zip_members(self):
        with self.assertRaises(ValueError):
            eval_test.write_per_image(self.root / "bad.csv",
                                      [dict(subset="Kvasir", image=r"TestDataset\Kvasir\images\x.png")])
        path = self.root / "bad.zip"
        with ZipFile(path, "w") as z:
            z.writestr("../escape", b"invalid")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            extract(path, self.root / "local", {"../escape": hashlib.sha256(b"invalid").hexdigest()})
        self.assertFalse((self.root / "escape").exists())

    def recovery(self, name):
        # Tiny CPU tensors check the serialization path independently of LiteMedSAM.
        log = logger.RunLogger.__new__(logger.RunLogger)
        log.path = self.root / name
        log.path.mkdir()
        log.best = log.path / "best_model.pth"
        log.history = []
        log.meta = dict(source_sha256="test", splits_sha256=LOCKED_SPLITS, medsam_commit=UPSTREAM,
                        weights_sha256=WEIGHT, gpu_name="Fixture", pytorch=str(torch.__version__))
        model = torch.nn.Linear(2, 1)
        model.bias.requires_grad_(False)
        model.bias.data.zero_()
        opt = torch.optim.AdamW([model.weight], lr=1e-4)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50)
        return EpochRecovery(self.drive, {"seed": 123}, log, model, opt, lr,
                             torch.amp.GradScaler("cuda", enabled=False), torch.Generator().manual_seed(123))

    def test_epoch_restore_rng_optimizer_best_and_corrupt_latest_fallback(self):
        def draws(gen):
            return (random.random(), np.random.rand(), torch.rand(1).item(),
                    torch.rand(1, generator=gen).item())

        initial = self.recovery("first")
        weights = []
        for epoch, score in enumerate((.8, .7), start=1):
            initial.optimizer.zero_grad()
            initial.model.weight.sum().backward()
            initial.optimizer.step()
            initial.scheduler.step()
            weights.append(initial.model.weight.detach().clone())
            initial.log.log_epoch(dict(epoch=epoch, val_dice=score))
            initial.save(best_dice=.8, stale=epoch - 1, skipped=0, updates=epoch, elapsed=epoch,
                         max_reserved=0.)
        expected = draws(initial.generator)
        resumed = self.recovery("next")
        self.assertEqual(resumed.restore()["stale"], 1)
        self.assertEqual(draws(resumed.generator), expected)
        self.assertTrue(torch.equal(weights[1], resumed.model.weight))
        self.assertEqual(resumed.scheduler.last_epoch, 2)
        self.assertEqual(resumed.optimizer.state[resumed.model.weight]["step"].item(), 2)
        best = torch.load(resumed.log.best, map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(weights[0], best["model"]["weight"]))
        self.assertEqual(best["epoch"], 1)
        (self.drive / "epoch0.pt").write_bytes(b"incomplete")
        fallback = self.recovery("fallback")
        self.assertEqual(fallback.restore()["updates"], 1)
        self.assertTrue(torch.equal(weights[0], fallback.model.weight))
        mismatch = self.recovery("other")
        mismatch.cfg["seed"] = 2026
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            mismatch.restore()
        (self.drive / "epoch1.json").write_text("{")
        with self.assertRaisesRegex(IOError, "No intact"):
            self.recovery("damaged").restore()

    def test_evaluation_journal_is_bound_to_locked_inputs(self):
        journal = self.drive / "Kvasir.json"
        def scorer(*args, per_image, **kwargs):
            per_image.append(dict(image="sample.png", dice=.5))
            return {"dice": .5}
        with patch.object(eval_test, "evaluate", side_effect=scorer) as evaluate:
            for _ in range(2):
                rows = []
                answer = eval_test.subset_scores(None, "cpu", {}, None, rows, journal, {"weights": "a"})
                self.assertEqual(rows, [dict(image="sample.png", dice=.5)])
                self.assertEqual(answer["dice"], .5)
            with self.assertRaises(ValueError):
                eval_test.subset_scores(None, "cpu", {}, None, [], journal, {"weights": "b"})
            self.assertEqual(evaluate.call_count, 1)

    def fake_training_output(self, name):
        run = self.root / "runs" / (name + "_unit_test")
        cfg = train_baseline.configuration(["--config", str(ROOT / "configs" / (name + ".yaml")),
                                            "--num_workers", "2"])
        write_json(run / "config.yaml", cfg)
        write_json(run / "meta.json", dict(status="complete", selection="max val_dice",
                   train_count=1305, val_count=145, train_augment=True, val_augment=False,
                   seed=cfg["seed"], split_seed=42, num_workers=2, platform="Linux",
                   p0_audit="checked", failure_cases=20, splits_sha256=LOCKED_SPLITS,
                   git_commit="fixture", medsam_commit=UPSTREAM, weights_sha256=WEIGHT,
                   epochs_completed=11, best_epoch=1, best_val_dice=.5, reloaded_val_dice=.5))
        (run / "metrics.csv").write_text("epoch,val_dice\n" + "".join(f"{i},0.5\n" for i in range(1, 12)))
        for file in ("curves.png", "best_model.pth", "failure_cases/index.csv",
                     *(f"failure_cases/{i}.png" for i in range(20))):
            (run / file).parent.mkdir(exist_ok=True)
            (run / file).write_bytes(b"unit test only")

    def test_all_six_jobs_lock_first_resume_and_skip_verified_only(self):
        shutil.copytree(ROOT / "configs", self.root / "configs")
        calls = []
        def child(args, cwd, check, stdout=None):
            self.assertTrue(check)
            self.assertEqual(cwd, self.root)
            calls.append(args[2])
            if args[2] == "train_baseline.py":
                self.assertEqual(args[args.index("--num_workers") + 1], "2")
                self.fake_training_output(Path(args[args.index("--config") + 1]).stem)
                return
            self.assertEqual(args[2], "eval_test.py")
            state = Path(args[args.index("--eval_state_dir") + 1]).parent
            lock = read(self.drive / "runs_colab" / state.name / "TRAIN_LOCK.json")
            for key in ("--checkpoint", "--config"):
                p = Path(args[args.index(key) + 1])
                self.assertEqual(lock["sha256"][p.name], sha(p))
            if len(calls) == 2:
                raise InterruptedError("simulated interruption")
            with Path(args[args.index("--save_per_image_csv") + 1]).open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["subset", "image", "dice", "iou", "hd95", "nsd"])
                stdout.write("header\nalignment\n")
                for path, n in COUNTS.items():
                    if path == "TrainDataset":
                        continue
                    subset = path.split("/")[1]
                    for i in range(n):
                        writer.writerow([subset, f"{path}/images/{i}.png", .5, .4, 2., .5])
                    stdout.write(f"| {subset} | {n} | .5 | .4 | 2 | .5 | 10 | 1 |\n")

        with (patch.object(pipeline.subprocess, "run", side_effect=child),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(InterruptedError):
                pipeline.process(self.name, self.root, self.drive, self.package)
            self.assertEqual(pipeline.pending(self.drive, self.package), list(pipeline.JOBS))
            for name in pipeline.JOBS:
                pipeline.process(name, self.root, self.drive, self.package)
            self.assertEqual(pipeline.pending(self.drive, self.package), [])
            first = self.drive / "runs_colab" / self.name
            # Simulate the loss of the final marker after all files reached Drive.
            (first / "DONE.json").unlink()
            pipeline.process(self.name, self.root, self.drive, self.package)
            self.assertEqual(pipeline.pending(self.drive, self.package), [])
            self.assertEqual(calls.count("train_baseline.py"), 6)
            self.assertEqual(calls.count("eval_test.py"), 7)
            (first / "test_per_image.csv").write_text("damaged")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pipeline.pending(self.drive, self.package)
