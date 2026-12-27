"""P4-B protocol checks. Only temporary fixture data are used here."""
import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import eval_test
import train_baseline
from scripts.prepare_splits import prepare
from scripts.smoke_test import fixtures
from scripts import summarize_p4b as stats
from src import ROOT
from src.datasets.polyp_dataset import TEST_SUBSETS
from src.engine import evaluate
from src.utils.logger import load_config, sha256
from src.utils.metrics import mean_metrics


class SeedProtocol(unittest.TestCase):
    def test_only_training_seed_changes(self):
        for base in ("baseline2_lora", "p3_sfg", "p3_with_ll"):
            cfg = load_config(ROOT / "configs" / f"{base}.yaml")
            for seed in (123, 2026):
                exp = f"{base}_s{seed}"
                candidate = train_baseline.configuration(["--config", str(ROOT / "configs" / f"{exp}.yaml")])
                self.assertEqual(candidate, dict(cfg, exp_name=exp, seed=seed, split_seed=42,
                                                 random_init=False, smoke=False))

    def test_split_seed_is_independent_and_legacy_fallback_is_unchanged(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixtures(root, 10)
            with contextlib.redirect_stdout(io.StringIO()):
                prepare(root, smoke=True)
            files = tuple((root / "splits").glob("*"))
            digests = [sha256(p) for p in files]
            legacy = dict(mode="baseline2", seed=42, smoke=True)
            original = train_baseline.training_split(root, legacy)
            self.assertNotIn("split_seed", legacy)
            for seed in (123, 2026):
                cfg = dict(legacy, split_seed=42, seed=seed)
                self.assertEqual(train_baseline.training_split(root, cfg), original)
                with self.assertRaisesRegex(ValueError, "P0 audit"):
                    train_baseline.training_split(root, dict(legacy, seed=seed))
            self.assertEqual(digests, [sha256(p) for p in files])

    def test_invalid_seed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            for value in ("null", "true", "0.5", "-1", "4294967296"):
                path.write_text(f"seed: 42\nsplit_seed: {value}\n", encoding="utf-8")
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    train_baseline.configuration(["--config", str(path)])


class PerImageExport(unittest.TestCase):
    def test_evaluation_reuses_exact_values(self):
        images = torch.tensor([[[[-1., 3.], [-1., 2.]]], [[[1., -1.], [-1., -1.]]]])
        targets = torch.tensor([[[[1., 1.], [0., 1.]]], [[[0., 0.], [1., 1.]]]])
        loader = [(images, targets, ("a", "b"))]
        cfg = dict(threshold=.5, nsd_tolerance_px=2)
        rows = []
        with patch("src.engine.amp", contextlib.nullcontext):
            out = evaluate(torch.nn.Identity(), loader, "cpu", cfg, per_image=rows)
            self.assertEqual(out, evaluate(torch.nn.Identity(), loader, "cpu", cfg))
        self.assertEqual([r["image"] for r in rows], ["a", "b"])
        self.assertEqual(mean_metrics(rows), out)
        self.assertEqual(rows[0]["dice"], .8)

    def test_csv_flag_does_not_change_printed_metrics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fixtures(root, 10)
            cfg = dict(data_root=str(root), seed=123, mode="baseline2", smoke=True,
                       num_workers=0, threshold=.5, nsd_tolerance_px=2)
            (root / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
            out = root / "details" / "rows.csv"
            args = ["--checkpoint", str(root / "example.pth")]
            def cpu_evaluation(model, loader, device, cfg, *, benchmark, per_image):
                self.assertTrue(benchmark)
                with patch("src.engine.amp", contextlib.nullcontext):
                    scores = evaluate(model, loader, device, cfg, per_image=per_image)
                return dict(scores, fps=1., peak_vram_gb=0.)
            def invoke(*extra):
                output = io.StringIO()
                with (patch.object(eval_test, "cuda_device", return_value="cpu"),
                      patch.object(eval_test, "build_model", return_value=torch.nn.Identity()),
                      patch.object(eval_test, "restore_model", return_value=(1, 0.)),
                      patch.object(eval_test, "evaluate", cpu_evaluation),
                      contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO())):
                    eval_test.main(args + list(extra))
                return output.getvalue()
            before = invoke()
            self.assertFalse(out.exists())
            self.assertEqual(before, invoke("--save_per_image_csv", str(out)))
            with out.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, ["subset", "image", "dice", "iou", "hd95", "nsd"])
                rows = list(reader)
            self.assertEqual(len(rows), 2 * len(TEST_SUBSETS))
            for subset in TEST_SUBSETS:
                group = [r for r in rows if r["subset"] == subset]
                self.assertEqual(len({r["image"] for r in group}), 2)
                stats = mean_metrics([{k: float(r[k]) for k in ("dice", "iou", "hd95", "nsd")}
                                      for r in group])
                self.assertIn(f"| {subset} | 2 | " +
                              "{dice:.5f} | {iou:.5f} | {hd95:.3f} | {nsd:.5f} |".format(**stats),
                              before)
            with self.assertRaises(SystemExit):
                invoke("--save_per_image_csv", str(out))
            with self.assertRaises(ValueError):
                eval_test.write_per_image(root / "duplicate.csv", rows + rows)


class PairedStatistics(unittest.TestCase):
    def test_sample_sd_and_equal_subset_weight(self):
        runs = {}
        for name in stats.MODELS:
            for seed, scale in zip(stats.SEEDS, (1, 2, 3)):
                images = {(s, str(i)): np.full(4, scale * j / 100)
                          for j, s in enumerate(TEST_SUBSETS, 1) for i in range(j)}
                scores = stats.aggregate(images)
                scores["Val"] = scores["Kvasir"]
                runs[name, seed] = dict(scores=scores)
        summary = stats.summarize(runs)
        self.assertAlmostEqual(summary["五集宏平均", "B2", "dice"]["mean"], .06)
        self.assertAlmostEqual(summary["外部三集", "B2", "dice"]["sd"], .04)

    def test_three_seed_pairing_before_pooling_and_key_guard(self):
        runs = {}
        keys = [(s, str(i)) for s in TEST_SUBSETS for i in range(3)]
        for m in stats.MODELS:
            for seed, delta in zip(stats.SEEDS, (.09, .12, -.03)):
                shift = delta if m == "p3_sfg" else 0.
                images = {key: np.full(4, shift + i / 100.) for i, key in enumerate(keys)}
                if m == "B2":
                    images = dict(reversed(list(images.items())))
                runs[m, seed] = dict(images=images)
        results = stats.compare(runs)
        self.assertEqual(len(results), 42)
        row = results["外部三集", "p3_sfg", "B2", "dice"]
        self.assertEqual(row["n"], 9)
        self.assertAlmostEqual(row["median"], .06)
        self.assertEqual(results["全五集", "p3_with_ll", "B2", "hd95"]["p"], 1.)
        del runs["p3_sfg", 2026]["images"][keys[-1]]
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            stats.compare(runs)

    def test_signed_rank_zeros_and_holm(self):
        self.assertEqual(stats.signed_rank([0., 0.])["nonzero"], 0)
        rank = stats.signed_rank([1., 2., 3., 4., 5., 6.])
        self.assertEqual(rank["w"], 0.)
        self.assertEqual(rank["p"], 2 / 64)
        np.testing.assert_allclose(stats.holm([.04, .01, .03, .9]), [.09, .04, .09, .9])

    def test_missing_or_duplicate_image_rejected(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "metrics.csv"
            head = "subset,image,dice,iou,hd95,nsd\n"
            record = "Kvasir,a.png,0.7,0.5,3,0.5\n"
            for contents in (record, record * 2, record + record.replace("0.7", "nan").replace("a.png", "b.png")):
                out.write_text(head + contents, encoding="utf-8")
                with self.assertRaises(ValueError):
                    stats.read_images(out, {"Kvasir": 2})
