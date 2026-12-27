"""P5 model and protocol regression checks. All inputs are synthetic."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import eval_test
from src import ROOT
from src.engine import build_model, restore_model, segmentation_loss
from src.p5 import (INITIAL, MOBILE_MODES, MOBILE_SHA256, SOTA_MODES, STAGES, check_weights,
                    formal_config)
from src.utils.logger import sha256
from src.utils.runtime import parameter_counts
from src.utils.seed import seed_everything
from train_baseline import configuration, training_split

OFFICIAL_MOBILE = ROOT / "checkpoints/mobile_sam.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
C, D = MOBILE_MODES


def config(mode, seed=42):
    return formal_config(ROOT, f"{mode}_s{seed}", 0)


def original_keys(model):
    """Undo wrapper namespaces only, never convert, crop, or resample tensors."""
    return {key.replace(".block.", ".").replace(".base.", "."): value.cpu()
            for key, value in model.state_dict().items()
            if "lora_" not in key and not key.startswith("sfg.")}


class P5Protocol(unittest.TestCase):
    def test_exact_configs_workers_and_resume(self):
        for names in STAGES.values():
            for name in names:
                with self.subTest(job=name):
                    args = ["--config", str(ROOT / "configs" / f"{name}.yaml")]
                    self.assertEqual(configuration(args), formal_config(ROOT, name, 0))
                    cfg = configuration([*args, "--num_workers", "2", "--resume_dir", "slot"])
                    self.assertEqual(cfg.pop("_resume_dir"), Path("slot"))
                    self.assertEqual(cfg, formal_config(ROOT, name, 2))

    def test_corrupt_p0_audit_and_changed_protocol_blocked_before_dataset_io(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "splits").mkdir()
            (root / "splits/md5_report.json").write_text(json.dumps(
                dict(status="checked", seed=42, synthetic=False)))
            for mode in (C, "unet_r34"):
                with self.assertRaisesRegex(ValueError, "original P0"):
                    training_split(root, config(mode))
                for changes in (dict(split_seed=123), dict(lr=.01), dict(random_init=True)):
                    with self.assertRaisesRegex(ValueError, "locked configuration"):
                        training_split(root, dict(config(mode), **changes))

    def test_wrong_pretraining_bytes_rejected(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "fake.pt"
            file.write_bytes(b"not an official checkpoint")
            for mode in INITIAL:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    check_weights(mode, file)


class MobileControls(unittest.TestCase):
    @unittest.skipUnless(OFFICIAL_MOBILE.is_file(), "Install pinned mobile_sam.pt for integration")
    def test_official_strict_all_439_and_frozen_after_update(self):
        self.assertEqual(sha256(OFFICIAL_MOBILE), MOBILE_SHA256)
        official = torch.load(OFFICIAL_MOBILE, map_location="cpu", weights_only=True)
        self.assertEqual(len(official), 439)
        dormant = {n for n in official if n.startswith(("image_encoder.norm_head.", "image_encoder.head."))}
        frozen = {n for n in official if n.startswith(("image_encoder.", "prompt_encoder."))}
        self.assertEqual((len(frozen - dormant), len(dormant)), (315, 4))
        x = torch.rand(2, 3, 256, 256, device=DEVICE)
        for mode in MOBILE_MODES:
            with self.subTest(mode=mode):
                seed_everything(42)
                model = build_model(config(mode), DEVICE).train()
                self.assertFalse(model.image_encoder.training or model.prompt_encoder.training)
                self.assertEqual(len(model.lora_targets), 20)
                self.assertTrue(all(t.endswith((".attn.qkv", ".attn.proj")) for t in model.lora_targets))
                actual = original_keys(model)
                self.assertEqual(actual.keys(), official.keys())
                for key in official:
                    torch.testing.assert_close(actual[key], official[key], rtol=0, atol=0, msg=key)
                opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
                logits = model(x)
                loss = segmentation_loss(logits, (x[:, :1] > .5).float())
                loss.backward()
                for key, p in model.named_parameters():
                    active = key.startswith(("sfg.", "mask_decoder.")) or "lora_" in key
                    self.assertEqual(p.requires_grad, active, key)
                    if not active:
                        self.assertIsNone(p.grad, key)
                for branch in ["lora_B", "mask_decoder"] + (["sfg.output"] if mode == D else []):
                    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                        for n, p in model.named_parameters() if branch in n))
                opt.step()
                updated = original_keys(model)
                for key in frozen:
                    self.assertTrue(torch.equal(updated[key], official[key]), key)

    def test_mobile_stem_probe_and_dwt_grid(self):
        model = build_model(config(D), DEVICE, restore=True).eval()
        stem = model.image_encoder.patch_embed
        self.assertEqual(stem.patches_resolution, (64, 64))
        for i, size in ((0, (32, 3, 3, 3)), (2, (64, 32, 3, 3))):
            conv = stem.seq[i].c
            self.assertEqual(tuple(conv.weight.shape), size)
            self.assertEqual((conv.stride, conv.padding), ((2, 2), (1, 1)))
        shapes = model.stage_shapes
        self.assertEqual(shapes["stage0"], [1, 1024, 128])
        self.assertEqual(shapes["shallow"], [1, 128, 32, 32])
        self.assertEqual(shapes["neck"], [1, 256, 16, 16])
        self.assertEqual(shapes["shallow"][-2:], [2 * n for n in shapes["neck"][-2:]])
        self.assertEqual(model.prompt_encoder.image_embedding_size, tuple(shapes["neck"][-2:]))
        observed = []
        handle = model.sfg.high.register_forward_pre_hook(lambda _, inp: observed.append(list(inp[0].shape)))
        try:
            with torch.no_grad():
                y = model(torch.rand(1, 3, 256, 256, device=DEVICE))
        finally:
            handle.remove()
        self.assertEqual(observed, [[1, 128, 16, 16]])
        self.assertTrue(model.sfg.include_ll and model.sfg.use_gate)
        self.assertEqual(tuple(y.shape), (1, 1, 256, 256))
        self.assertFalse(model.image_encoder.layers[0]._forward_hooks)

    @unittest.skipUnless(OFFICIAL_MOBILE.is_file(), "Requires pinned mobile_sam.pt")
    def test_c_d_step_zero_exact_each_training_seed(self):
        x = torch.rand(2, 3, 256, 256, device=DEVICE)
        for seed in (42, 123, 2026):
            preds = []
            for mode in MOBILE_MODES:
                seed_everything(seed)
                model = build_model(config(mode, seed), DEVICE).eval()
                if mode == D:
                    for p in model.sfg.output.parameters():
                        self.assertEqual(torch.count_nonzero(p).item(), 0)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=x.is_cuda):
                    preds.append(model(x))
            self.assertEqual((preds[1] - preds[0]).abs().max().item(), 0.)

    def test_strict_reload_without_initial_checkpoint(self):
        x = torch.rand(1, 3, 256, 256, device=DEVICE)
        for mode in MOBILE_MODES:
            cfg = config(mode)
            model = build_model(cfg, DEVICE, restore=True).eval()
            with TemporaryDirectory() as tmp, torch.no_grad():
                path = Path(tmp) / "best_model.pth"
                if mode == D:
                    model.sfg.output.weight.fill_(.01)
                torch.save(dict(model=model.state_dict(), config=cfg, epoch=3, val_dice=.5), path)
                with patch("src.models.prompt_free_litemedsam.check_weights", side_effect=AssertionError):
                    restored = build_model(cfg, DEVICE, restore=True)
                    self.assertEqual(restore_model(restored, path, cfg), (3, .5))
                    self.assertTrue(torch.equal(model(x), restored(x)))


class AutomaticControls(unittest.TestCase):
    def test_forward_backward_and_strict_restore_all_three(self):
        x = torch.rand(2, 3, 256, 256, device=DEVICE)
        for mode in SOTA_MODES:
            with self.subTest(mode=mode):
                seed_everything(42)
                cfg = config(mode)
                model = build_model(cfg, DEVICE, restore=True)
                counts = parameter_counts(model)
                self.assertEqual(counts["trainable_params"], counts["total_params"])
                with torch.amp.autocast("cuda", enabled=x.is_cuda):
                    pred = model(x)
                    loss = segmentation_loss(pred, (x[:, :1] > .5).float())
                self.assertEqual(tuple(pred.shape), (2, 1, 256, 256))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for branch in (model.encoder, model.decoder):
                    self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                        for p in branch.parameters()))
                clone = build_model(cfg, DEVICE, restore=True)
                clone.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad():
                    self.assertTrue(torch.equal(model.eval()(x), clone.eval()(x)))

    @unittest.skipUnless(all((ROOT / "checkpoints" / INITIAL[m][0]).is_file() for m in SOTA_MODES),
                         "Requires the three pinned ImageNet classifiers")
    def test_official_backbones_and_per_image_export(self):
        from src.engine import evaluate
        x = torch.rand(2, 3, 256, 256)
        names = [f"TestDataset/Kvasir/images/synthetic_{i}.png" for i in range(2)]
        for mode in SOTA_MODES:
            cfg = config(mode)
            model = build_model(cfg, DEVICE)
            rows = []
            with patch("src.engine.amp", side_effect=lambda: torch.amp.autocast(
                    "cuda", enabled=DEVICE.type == "cuda")):
                stats = evaluate(model, [(x, (x[:, :1] > .5).float(), names)], DEVICE, cfg,
                                 per_image=rows)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "out.csv"
                eval_test.write_per_image(path, [dict(subset="Kvasir", **r) for r in rows])
                with path.open(encoding="utf-8", newline="") as f:
                    records = list(csv.DictReader(f))
                self.assertEqual(list(records[0]), ["subset", "image", "dice", "iou", "hd95", "nsd"])
                self.assertEqual([r["image"] for r in records], names)
                for k in stats:
                    self.assertAlmostEqual(stats[k], sum(float(r[k]) for r in records) / len(records))
