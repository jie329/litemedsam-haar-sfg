"""Small fixtures for the P7 plan, audit boundary and offline summaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from colab.storage import read, write_json
from scripts import run_p7 as q, summarize_p7 as stats
from scripts.summarize_p4b import METRICS, POOLS, SUBSETS, aggregate, signed_rank
from train_baseline import configuration


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = read(q.PLAN)

    def test_order_and_configurations(self):
        modes = ("p3_pu_with_ll", "p3_ll_no_gate", "p3_ll_channel", "p3_no_gate", "p3_ll_spatial")
        expected = [(stage, mode, seed) for stage, mode in zip((2, 3, 4, 5, 5), modes)
                    for seed in ((42, 123, 2026) if stage == 2 else (123, 2026))]
        self.assertEqual([(j["stage"], j["mode"], j["seed"]) for j in self.plan["jobs"]], expected)
        for job in self.plan["jobs"]:
            cfg = configuration(["--config", str(q.config_path(job))])
            self.assertEqual(cfg, q.config(job))
            self.assertEqual(cfg["split_seed"], 42)
        self.assertEqual(self.plan["seeds"], [42, 123, 2026])
        self.assertEqual(self.plan["pools"], {s: sum(SUBSETS[t] for t in pool)
                                             for s, pool in POOLS.items()})
        self.assertEqual(self.plan["metrics"], list(METRICS))

    def test_registration_is_exclusive_and_detects_drift(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        digest = dict(source_sha256="initial")
        with (patch.object(q, "LOCK", root / "lock.json"), patch.object(q, "RESULTS", root / "runs"),
              patch.object(q, "OUT", root), patch.object(q, "verified_images"),
              patch.object(q, "fingerprint", return_value=digest)):
            q.registration(True)
            self.assertEqual(q.registration()[1], "initial")
            with self.assertRaises(FileExistsError):
                q.registration(True)
            digest["source_sha256"] = "different"
            with self.assertRaises(ValueError):
                q.registration()

    def test_default_does_not_launch(self):
        with (patch.object(q, "registration", return_value=(self.plan, "fixture")),
              patch.object(q, "preflight"), patch.object(q, "sha256"),
              patch.object(q, "run_script") as command, patch.object(q, "process") as job):
            q.main([])
            command.assert_not_called()
            job.assert_not_called()

    def fixture(self):
        runs = {}
        keys = [(s, str(i)) for n, s in enumerate(SUBSETS) for i in range(n + 2)]
        self.plan["pools"] = {label: sum(s in group for s, _ in keys)
                              for label, group in POOLS.items()}
        for m, mode in enumerate(self.plan["models"]):
            for i, seed in enumerate(self.plan["seeds"]):
                rows = {}
                for j, key in enumerate(keys):
                    value = .1 + .01*m*m + .001*i*(m+1) + j*.003
                    rows[key] = np.array([value, .2, (m*j + i) % 7, .6])
                if i == 1:
                    rows = dict(reversed(list(rows.items())))
                scores = aggregate(rows)
                runs[mode, seed] = dict(images=rows, scores={"Val": scores["Kvasir"], **scores})
        return runs

    def test_summary_interactions_and_pairing(self):
        runs = self.fixture()
        data = stats.tables(self.plan, runs)
        self.assertEqual(len(data["summary"]), 8*9*4)
        self.assertEqual(len(data["interactions"]), 2*9*4)
        row = data["summary"][0]
        self.assertAlmostEqual(row["mean"], .1025)
        self.assertAlmostEqual(row["sd"], .001)
        for label, expected in (("I_SC", .01*(36-16-25+9)), ("I_LG", .01*(36-9-4+1))):
            row = next(r for r in data["interactions"] if r["label"] == label)
            self.assertAlmostEqual(row["s42"], expected)
            self.assertNotIn("p", row)
        for family, count in (("P7-A", 14), ("P7-B", 84)):
            rows = data[family]
            self.assertEqual(len(rows), count)
            ordered = sorted(rows, key=lambda r: r["p"])
            for i, r in enumerate(ordered):
                adj = min(1, max((count-j)*ordered[j]["p"] for j in range(i+1)))
                self.assertAlmostEqual(r["p_holm"], adj)
        row = next(r for r in data["P7-A"] if r["scope"] == "全五集" and r["metric"] == "dice")
        self.assertAlmostEqual(row["median"], -.131)
        self.assertEqual(row["n"], 20)
        self.assertEqual(row["p"], signed_rank([-.131]*20)["p"])
        del runs["p3_sfg", 42]["images"]["Kvasir", "0"]
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            stats.tables(self.plan, runs)
        del runs["p3_sfg", 42]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            stats.tables(self.plan, runs)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.job = read(q.PLAN)["jobs"][0]
        self.result = self.root / "runs" / q.name(self.job)
        self.enterContext(patch.object(q, "RESULTS", self.root / "runs"))
        self.enterContext(patch.object(q, "OUT", self.root))
        self.enterContext(patch.object(q, "LOCK", q.PLAN))
        self.enterContext(patch.object(q, "source_hash", return_value="fixture"))
        self.enterContext(patch.object(q, "validate_history", return_value={}))
        self.keys = set(range(798))
        self.enterContext(patch.object(q, "test_scores", return_value=({}, dict.fromkeys(self.keys))))
        self.base = {f"prompt_encoder.t{i}": torch.tensor(i) for i in range(315)}
        file = self.root / "base.pth"
        torch.save(self.base, file)
        self.enterContext(patch.object(q, "WEIGHTS", file))
        self.calls = []
        self.enterContext(patch.object(q, "run_script", self.simulate))

    def prepare(self, path):
        path.mkdir(parents=True)
        cfg = q.config(self.job)
        write_json(path / "config.yaml", cfg)
        torch.save(dict(model=self.base, config=cfg, epoch=4, val_dice=.8), path / "best_model.pth")
        write_json(path / "meta.json", dict(source_sha256="fixture", status="complete", gpu="4060",
                   best_epoch=4, best_val_dice=.8, amp_skips=0, sfg_params=54113,
                   total_params=9889957, trainable_params=4156997))
        for filename in ("metrics.csv", "curves.png"):
            (path / filename).touch()

    def simulate(self, script, *args, stdout=None):
        self.calls.append(script)
        if script == "train_baseline.py":
            options = configuration(list(map(str, args)))
            self.assertEqual(options.pop("_resume_dir"), self.root / "jobs" / q.name(self.job) / "recovery")
            attempts = options.pop("_runs_root")
            self.assertEqual(options, q.config(self.job))
            self.prepare(attempts / "trial")
            return
        self.assertEqual(script, "eval_test.py")
        expected = q.selected({k: q.sha256(self.result / k) for k in q.PAIR})
        self.assertEqual((self.result / "selection.sha256").read_bytes(), expected)
        self.assertEqual(args[args.index("--eval_state_dir")+1], self.result / "evaluation")
        (self.result / q.CSV).write_bytes(b"metrics")
        stdout.write(b"fixture")

    def process(self):
        q.process(self.job, "fixture", self.keys)

    def test_resume_verified_skip_and_tamper(self):
        self.process()
        self.process()
        self.assertEqual(self.calls, ["train_baseline.py", "eval_test.py"])
        (self.result / q.CSV).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.process()
        self.assertEqual(len(self.calls), 2)

    def test_completed_attempt_and_interrupted_audit(self):
        self.prepare(self.root / "jobs" / q.name(self.job) / "attempts" / "trial")
        with patch.object(q, "write_json", side_effect=OSError("interruption")), self.assertRaises(OSError):
            self.process()
        self.process()
        self.assertEqual(self.calls, ["eval_test.py"])

    def test_skips_or_frozen_drift_block_evaluation(self):
        self.prepare(self.result)
        meta = self.result / "meta.json"
        write_json(meta, dict(read(meta), amp_skips=1))
        with self.assertRaisesRegex(ValueError, "Training audit"):
            self.process()
        write_json(meta, dict(read(meta), amp_skips=0))
        self.base["prompt_encoder.t1"] = torch.tensor(-1)
        torch.save(self.base, q.WEIGHTS)
        with self.assertRaises(ValueError):
            self.process()
        self.assertFalse((self.result / "selection.sha256").exists())
        self.assertEqual(self.calls, [])

    def test_changed_lock_prevents_evaluation(self):
        self.prepare(self.result)
        (self.result / "selection.sha256").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "lock changed"):
            self.process()
        self.assertEqual(self.calls, [])
