"""Local selection locks and frozen-encoder checks on small fixtures."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts import run_p4a_controls as controls


class ControlReceipts(unittest.TestCase):
    def setUp(self):
        self.base = {f"prompt_encoder.tensor{i}": torch.tensor(i) for i in range(314)}
        self.base["image_encoder.layer.attn.qkv.weight"] = torch.zeros(2)
        self.state = {k: v.clone() for k, v in self.base.items() if k.startswith("prompt_encoder.")}
        self.key = "image_encoder.layer.block.attn.qkv.base.weight"
        self.state[self.key] = torch.zeros(2)
        self.state["image_encoder.layer.block.attn.qkv.lora_A.weight"] = torch.ones(2)

    def test_complete_frozen_mapping(self):
        self.assertEqual(controls.frozen_count(self.state, self.base), 315)
        for change in (torch.ones(2), torch.zeros(2).double(), torch.zeros(1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                controls.frozen_count({**self.state, self.key: change}, self.base)
        self.state.pop(self.key)
        with self.assertRaises(ValueError):
            controls.frozen_count(self.state, self.base)

    def prepare(self):
        self.enterContext(redirect_stdout(StringIO()))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()
        self.mode = controls.CONTROLS[0]
        cfg = dict(controls.load_config(controls.ROOT / f"configs/{self.mode}.yaml"),
                   random_init=False, smoke=False)
        checkpoint = dict(model=self.state, config=cfg, epoch=1, val_dice=0.5)
        torch.save(checkpoint, self.run_dir / "best_model.pth")
        (self.run_dir / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")
        meta = dict(best_epoch=1, best_val_dice=0.5, amp_skips=0, source_sha256="fixture")
        (self.run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (self.run_dir / "metrics.csv").touch()
        init = self.run_dir / "fixture.pth"
        torch.save(self.base, init)
        self.enterContext(patch.object(controls, "WEIGHTS", init))
        self.enterContext(patch.object(controls, "source_hash", return_value="fixture"))
        self.enterContext(patch.object(controls, "validate_history"))
        self.enterContext(patch.object(controls, "test_scores", return_value=({}, range(798))))
        self.calls = []

    def simulate(self, script, *args, stdout=None):
        self.calls.append(script)
        selection = self.run_dir / "selection.sha256"
        if script == "scripts/analyze_val_failures.py":
            self.assertFalse(selection.exists())
            for name in ("val_failure_features.csv", "val_failure_analysis.md"):
                (self.run_dir / name).touch()
            return
        self.assertEqual(script, "eval_test.py")
        self.assertEqual(selection.read_bytes(), "".join(
            controls.sha256(self.run_dir / name) + "  " + name + "\n"
            for name in controls.PAIR).encode())
        self.assertEqual(args[-2:], ("--save_per_image_csv", self.run_dir / "test_per_image.csv"))
        args[-1].touch()
        stdout.write(b"fixture")

    def finish(self):
        controls.complete(self.run_dir, self.mode, "fixture")

    def test_verified_run_skips_evaluation_and_corrupt_export_fails_closed(self):
        self.prepare()
        with patch.object(controls, "run_script", self.simulate):
            self.finish()
            self.finish()
            (self.run_dir / "test_per_image.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.finish()
        self.assertEqual(self.calls, ["scripts/analyze_val_failures.py", "eval_test.py"])

    def test_change_during_evaluation_cannot_publish_or_replay(self):
        self.prepare()

        def modify(script, *args, **kwargs):
            self.simulate(script, *args, **kwargs)
            if script == "eval_test.py":
                (self.run_dir / "config.yaml").write_bytes(
                    (self.run_dir / "config.yaml").read_bytes() + b"\n")

        with patch.object(controls, "run_script", modify):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.finish()
            with self.assertRaisesRegex(ValueError, "Existing test selection"):
                self.finish()
        self.assertFalse((self.run_dir / "audit.json").exists())
        self.assertEqual(self.calls.count("eval_test.py"), 1)


if __name__ == "__main__":
    unittest.main()
