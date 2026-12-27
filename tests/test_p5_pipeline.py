"""Synthetic receipts only. No network, subprocess training or test dataset."""
import contextlib
import csv
import hashlib
import io
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import eval_test
from colab import build_pack, pipeline
from colab.p5_pipeline import check_package, prepare_weight
from colab.recovery import EpochRecovery
from colab.run_queue_colab import SPLITS, UPSTREAM, check_splits, extract
from colab.storage import read, sha, write_json
from scripts import summarize_p5 as summary
from scripts.summarize_p4b import SUBSETS
from src import ROOT
from src.p5 import (INITIAL, MOBILE_MODES, PRANET_SHA256, SEEDS, STAGES, formal_config,
                    weight_manifest)
from src.utils.logger import RunLogger
from src.utils.p2 import LOCKED_SPLITS

C, D = MOBILE_MODES


class Package(unittest.TestCase):
    def test_code_allowlist_locked_inputs_and_round_trip(self):
        check_splits(ROOT)
        keys = ["src/models/mobilesam.py", "src/models/sota.py", "colab/p5_pipeline.py",
                "scripts/summarize_p5.py", "scripts/benchmark_p5.py", "external/MedSAM/tiny_vit_sam.py"]
        keys += ["data/splits/" + k for k in SPLITS]
        keys += ["configs/" + n + ".yaml" for jobs in STAGES.values() for n in jobs]
        files = {key: (ROOT / key).read_bytes() for key in keys}
        build_pack.check_code_files(files)
        for forbidden in ("checkpoints/a", "weights.pt", "x/y.pth", "old.zip", "runs_colab/job/x",
                          "work/cache", "data/TestDataset/unwanted.png"):
            with self.assertRaises(ValueError):
                build_pack.check_code_files({**files, forbidden: b"x"})
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            target = base / "fixture.zip"
            hashes = build_pack.write_archive(target, files)
            self.assertEqual(set(hashes), set(keys))
            extract(target, base / "repo", hashes)
            manifest = dict(data_sha256=PRANET_SHA256, files=hashes, p5_weights=weight_manifest())
            for stage in STAGES:
                check_package(base / "repo", manifest, stage)
            with self.assertRaisesRegex(ValueError, "PraNet"):
                check_package(base / "repo", dict(manifest, data_sha256="bad"), "p5_sota")
            with self.assertRaisesRegex(ValueError, "initialization"):
                check_package(base / "repo", dict(manifest, p5_weights={}), "p5_mobilesam")
            with self.assertRaisesRegex(ValueError, "audited"):
                build_pack.existing_data_hashes(target)
            (base / "repo/data/splits/val.csv").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "Locked split"):
                check_package(base / "repo", manifest, "p5_sota")

    def test_offline_weight_staging_hash_and_cache(self):
        raw = b"synthetic weight file"
        test = ("mock.pt", "https://example.invalid", hashlib.sha256(raw).hexdigest())
        with TemporaryDirectory() as tmp, patch.dict(INITIAL, {C: test}), patch(
                "colab.p5_pipeline.urlopen", side_effect=AssertionError("offline only")):
            root, drive = Path(tmp) / "local", Path(tmp) / "drive"
            drive.mkdir()
            (drive / test[0]).write_bytes(raw)
            saved = prepare_weight(C, drive, root, offline=True)
            self.assertEqual(saved.read_bytes(), raw)
            saved.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_weight(C, drive, root, offline=True)

    def test_sota_epoch_snapshot_includes_current_and_best_bn_buffers(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)

            def recovery(label):
                log = RunLogger.__new__(RunLogger)
                log.path = base / label
                log.path.mkdir()
                log.best, log.history = log.path / "best_model.pth", []
                log.meta = dict(source_sha256="fixture", weights_sha256="fixture",
                                splits_sha256=LOCKED_SPLITS, medsam_commit=UPSTREAM,
                                gpu_name="synthetic", pytorch=str(torch.__version__))
                model = torch.nn.BatchNorm2d(2)
                opt = torch.optim.AdamW(model.parameters())
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50)
                return EpochRecovery(base / "state", dict(mode="unet_r34"), log, model, opt,
                                     scheduler, torch.amp.GradScaler("cuda", enabled=False),
                                     torch.Generator())

            original = recovery("first")
            for epoch in (1, 2):
                original.model(torch.ones(2, 2, 8, 8) * epoch)
                original.log.log_epoch(dict(epoch=epoch, val_dice=1 / epoch))
                original.save(best_dice=1., stale=epoch-1)
                if epoch == 1:
                    first = original.model.running_mean.clone()
            restored = recovery("second")
            self.assertEqual(restored.restore()["stale"], 1)
            best = torch.load(restored.log.best, map_location="cpu", weights_only=True)
            self.assertTrue(torch.equal(best["model"]["running_mean"], first))
            self.assertEqual(int(best["model"]["num_batches_tracked"]), 1)
            self.assertEqual(int(restored.model.num_batches_tracked), 2)
            self.assertTrue(torch.equal(restored.model.running_mean, original.model.running_mean))


class QueueAndReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.drive = self.base / "drive"
        self.jobs = self.drive / "runs_colab"
        self.package = dict(project_commit="fixture", medsam_commit=UPSTREAM, data_sha256=PRANET_SHA256)
        self.calls = []
        self.fail_once = True
        (self.base / "configs").mkdir()
        (self.base / "configs/p3_with_ll.yaml").write_bytes((ROOT / "configs/p3_with_ll.yaml").read_bytes())

    def fixture_training(self, name):
        cfg = formal_config(ROOT, name, 2)
        run = self.base / "runs" / (name + "_fixture")
        weight = INITIAL[cfg["mode"]]
        write_json(run / "config.yaml", cfg)
        write_json(run / "meta.json", dict(status="complete", selection="max val_dice",
                   train_count=1305, val_count=145, train_augment=True, val_augment=False,
                   seed=cfg["seed"], split_seed=42, num_workers=2, platform="Linux",
                   p0_audit="checked", p0_sha256=SPLITS["md5_report.json"], failure_cases=20,
                   splits_sha256=LOCKED_SPLITS, git_commit="fixture", medsam_commit=UPSTREAM,
                   weights_sha256=weight[2], initialization_url=weight[1], synthetic=False,
                   random_init=False, epochs_completed=11, best_epoch=1, best_val_dice=.5,
                   reloaded_val_dice=.5, total_params=10, trainable_params=5))
        (run / "metrics.csv").write_text("epoch,val_dice,val_iou,val_hd95,val_nsd\n" +
                                         "".join(f"{i},.5,.4,2.,.5\n" for i in range(1, 12)))
        for key in ("best_model.pth", "failure_cases/index.csv", "curves.png",
                    *(f"failure_cases/{i}.png" for i in range(20))):
            (run / key).parent.mkdir(exist_ok=True)
            (run / key).write_bytes(b"unit test only")

    def fake_child(self, args, cwd, check, stdout=None):
        def arg(key):
            return Path(args[args.index(key)+1])

        self.assertEqual(cwd, self.base)
        self.assertTrue(check)
        self.calls.append(args[2])
        if args[2] == "train_baseline.py":
            self.assertEqual(args[args.index("--num_workers")+1], "2")
            self.assertEqual(arg("--resume_dir").name, "training")
            self.fixture_training(arg("--config").stem)
            return
        self.assertEqual(args[2], "eval_test.py")
        ckpt, config = arg("--checkpoint"), arg("--config")
        cfg = read(config)
        lock = dict(weights=sha(ckpt), config=sha(config))
        eval_test.check_p5_lock(cfg, ckpt, config, ROOT / "data", lock)
        self.assertEqual(arg("--eval_state_dir").parent.name, cfg["exp_name"])
        if self.fail_once:
            self.fail_once = False
            raise InterruptedError("simulated disconnect after lock")
        stdout.write("header\nalignment\n")
        rows = []
        for subset, n in SUBSETS.items():
            stdout.write(f"| {subset} | {n} | .5 | .4 | 2 | .5 | 10 | 1 |\n")
            rows += [dict(subset=subset, image=f"TestDataset/{subset}/images/fixture{i}.png",
                          dice=.5, iou=.4, hd95=2., nsd=.5) for i in range(n)]
        eval_test.write_per_image(arg("--save_per_image_csv"), rows)

    def test_p5_all_jobs_recovery_receipts_and_offline_summary(self):
        with patch.object(pipeline.subprocess, "run", side_effect=self.fake_child), \
                contextlib.redirect_stdout(io.StringIO()):
            first = STAGES["p5_mobilesam"][0]
            with self.assertRaises(InterruptedError):
                pipeline.process(first, self.base, self.drive, self.package)
            for names in STAGES.values():
                self.assertEqual(pipeline.pending(self.drive, self.package, names), list(names))
                for name in names:
                    pipeline.process(name, self.base, self.drive, self.package)
                    pipeline.process(name, self.base, self.drive, self.package)
                self.assertEqual(pipeline.pending(self.drive, self.package, names), [])
            self.assertEqual(self.calls.count("train_baseline.py"), 9)
            self.assertEqual(self.calls.count("eval_test.py"), 10)
            profile = dict(gpu="RTX 4060", commit="fixture", torch="fixture", cuda="fixture",
                           protocol=summary.PROTOCOL,
                           models={m: dict(total_params=10, trainable_params=5, gflops=1.,
                                           peak_allocated_gib=.1, samples=[5.,6.,7.], fps=6.)
                                   for m in summary.MODES})
            ref = self.jobs / "reference"
            shutil.copytree(self.jobs / first, ref)
            write_json(ref / "config.yaml", dict(mode="p3_with_ll", seed=42))
            with patch.object(summary, "validate_reference",
                              return_value=dict(val_dice=.5, val_iou=.4, val_hd95=2., val_nsd=.5)):
                runs = summary.load_runs(self.jobs, ref, profile)
            self.assertEqual(len(runs), 10)
            summary.report(self.base / "out", runs, profile)
            with (self.base / "out/mobile_paired.csv").open(encoding="utf-8-sig", newline="") as f:
                tests = list(csv.DictReader(f))
            self.assertEqual(len(tests), 14)
            self.assertEqual(int(tests[-1]["n"]), 798)
            self.assertTrue(all(float(r["p_holm"]) == 1 for r in tests))
            self.assertIn("p3_with_ll", (self.base / "out/P5_RESULTS.md").read_text(encoding="utf-8"))
            with self.assertRaises(ValueError):
                summary.validate_benchmark(dict(profile, gpu="NVIDIA L4"))
            (self.jobs / first / "test_per_image.csv").write_text("bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                pipeline.pending(self.drive, self.package, STAGES["p5_mobilesam"])

    def test_existing_output_without_receipt_never_relaunches_test(self):
        lock = dict(identity={"stage": "p5_sota"}, sha256={})
        write_json(self.base / "TRAIN_LOCK.json", lock)
        (self.base / "test_metrics.md").write_text("interrupted")
        with patch.object(pipeline.subprocess, "run", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Missing P5 evaluation receipt"):
                pipeline.evaluate_locked(self.base, self.base / "state", self.base, lock)

    def test_reject_invalid_test_lock_before_evaluation(self):
        name = STAGES["p5_sota"][0]
        cfg = formal_config(ROOT, name, 2)
        ckpt, config = self.base / "best_model.pth", self.base / "config.yaml"
        write_json(self.base / "TRAIN_LOCK.json", dict(identity={"exp_name": name},
                   sha256={"best_model.pth": "original", "config.yaml": "original"}))
        with self.assertRaisesRegex(ValueError, "lock mismatch"):
            eval_test.check_p5_lock(cfg, ckpt, config, ROOT / "data",
                                    dict(weights="changed", config="original"))

    def test_average_seeds_then_pair_by_key_and_holm(self):
        runs = {}
        for mode in MOBILE_MODES:
            for i, seed in enumerate(SEEDS):
                values = {}
                order = list(SUBSETS) if mode == C else list(reversed(SUBSETS))
                for s in order:
                    x = (i+1)*.1 if mode == D else 0
                    values[s, s] = np.array([.5+x, .4, 2-x, .5])
                scores = {k: dict(dice=.5+x, iou=.4, hd95=2-x, nsd=.5) for k in summary.SCOPES}
                runs[mode, seed] = dict(images=values, scores=scores)
        stats = summary.mobile_summary(runs)
        row = next(r for r in stats if r["mode"] == D and r["metric"] == "dice")
        self.assertAlmostEqual(row["mean"], .7)
        self.assertAlmostEqual(row["std"], .1)
        tests = summary.paired_tests(runs)
        self.assertEqual(tests[-1]["n"], 5)
        self.assertAlmostEqual(tests[-1]["median"], -.2)
        self.assertAlmostEqual(tests[-2]["median"], .2)
        self.assertTrue(all(0 <= r["p"] <= r["p_holm"] <= 1 for r in tests))
        runs[D, 123]["images"].popitem()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            summary.paired_tests(runs)
