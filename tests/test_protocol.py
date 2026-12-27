"""Regression tests for the protocol, including optional official-weight CUDA checks."""
import contextlib
import io
import json
import random
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image
from torch import nn

from scripts.analyze_val_failures import image_features, summaries
from scripts.compare_p3_val import error_counts
from scripts.prepare_splits import prepare
from scripts.smoke_test import fixtures
from scripts.summarize_p4a import SUBSETS, read_test_summary
from src import IMAGE_SIZE, ROOT, WEIGHTS
from src.datasets.polyp_dataset import PolypDataset, load_holdout, split_pool
from src.engine import build_model, restore_model, segmentation_loss
from src.models.dwt import HaarDWT2D, PlainDWTFusionHead
from src.models.lora import LoRALinear
from src.models.prompt_free_litemedsam import PromptFreeLiteMedSAM, _encode_pair
from src.models.sfg import SFG_VARIANTS, SemanticFrequencyGate, shallow_grid
from src.utils.failure_cases import WorstCases, error_map
from src.utils.metrics import binary_metrics, mean_metrics
from src.utils.logger import load_config
from src.utils.p2 import paired_summary
from src.utils.runtime import amp, cuda_device, parameter_counts
from src.utils.seed import seed_everything


class Metrics(unittest.TestCase):
    def test_failure_features_use_gt_neighborhood_and_gray_rings(self):
        y, x = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
        gt = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        gt[80:160, 80:160] = True
        rgb = np.full((*gt.shape, 3), 40, dtype=np.uint8)
        rgb[gt] = 130
        rgb[90:150, 90:150] = 25  # away from the 5 px inner ring
        rgb[120, 65] = 217  # V > 0.85 exactly 15 px outside
        rgb[120, 64] = 255  # beyond the measurement region
        rgb[120, 66] = 216  # V <= 0.85
        rgb[120, 67] = (255, 204, 204)  # S == 0.20, excluded
        rgb[120, 120] = 255  # bright interior
        result = image_features(rgb, gt)
        dx = np.maximum(0, np.maximum(80 - x, x - 159))
        dy = np.maximum(0, np.maximum(80 - y, y - 159))
        self.assertAlmostEqual(result["area"], 80**2 / IMAGE_SIZE**2)
        self.assertAlmostEqual(result["glare"], 2 / np.count_nonzero(dx**2 + dy**2 <= 15**2))
        self.assertEqual(result["contrast"], 90)

    def test_worst_rest_best_partitions(self):
        rows = [dict(dice=i / 145, area=i, glare=1, contrast=2) for i in range(145)]
        stats = summaries(rows)
        self.assertEqual(stats["Worst-20"]["area"], (9.5, 9.5))
        self.assertEqual(stats["Rest-125"]["area"], (82, 82))
        self.assertEqual(stats["Best-20"]["area"], (134.5, 134.5))

    def test_empty_full_partial(self):
        z = np.zeros((3, 4), bool)
        g = ~z
        good = dict(dice=1, iou=1, hd95=0, nsd=1)
        self.assertEqual(binary_metrics(z, z), good)
        self.assertEqual(binary_metrics(g, g), good)
        one = dict(dice=0, iou=0, hd95=5, nsd=0)
        self.assertEqual(binary_metrics(z, g), one)
        self.assertEqual(binary_metrics(g, z), one)
        self.assertEqual(mean_metrics([good, one])["hd95"], 2.5)
        with self.assertRaises(ValueError):
            binary_metrics(g, z.T)

    def test_surface_distance_and_tolerance(self):
        a = np.zeros((10, 10), bool)
        a[3, 3] = True
        for d in [1, 2, 3, 5]:
            b = np.roll(a, d, axis=1)
            m = binary_metrics(a, b)
            self.assertEqual(m["hd95"], d)
            self.assertEqual(m["nsd"], int(d <= 2))
        b = a.copy()
        b[3, 4] = True
        self.assertAlmostEqual(binary_metrics(a, b)["dice"], 2 / 3)
        self.assertAlmostEqual(binary_metrics(a, b)["iou"], 0.5)

    def test_failure_colors_and_ranking(self):
        gt = np.array([[0, 1], [0, 1]])
        pred = np.array([[1, 1], [0, 0]])
        self.assertEqual(error_map(pred, gt).tolist(),
                         [[[255, 0, 0], [0, 255, 0]], [[0, 0, 0], [0, 0, 255]]])
        cases = WorstCases()
        for i in reversed(range(25)):
            cases.add(f"TrainDataset/images/{i}.png", pred, gt, dict(dice=i / 25))
        self.assertEqual([r[0] for r in cases.rows], [i / 25 for i in range(20)])
        with self.assertRaises(ValueError):
            cases.add("TestDataset/Kvasir/images/1.png", pred, gt, dict(dice=0))

    def test_fp16_reductions(self):
        x = torch.full((1, 1, IMAGE_SIZE, IMAGE_SIZE), 30., dtype=torch.float16)
        self.assertLess(float(segmentation_loss(x, torch.ones_like(x))), 1e-6)


class Splits(unittest.TestCase):
    def setUp(self):
        work = ROOT / "work"
        work.mkdir(exist_ok=True)
        self.temp = TemporaryDirectory(dir=work)
        self.root = Path(self.temp.name).resolve()
        self.assertEqual(self.root.parent, work.resolve())
        self.addCleanup(self.temp.cleanup)
        fixtures(self.root, 10)

    def audit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare(self.root, smoke=True)

    def test_seed_and_sizes(self):
        pool = list(range(1450))
        train, val = split_pool(pool)
        self.assertEqual((len(train), len(val)), (1305, 145))
        self.assertFalse(set(train) & set(val))
        self.assertEqual((train, val), split_pool(pool, 42))
        self.assertNotEqual(val, split_pool(pool, 17)[1])
        with self.assertRaises(ValueError):
            split_pool(pool[:-1])

    def test_full_count_csv_and_reproducibility(self):
        # Keep the images tiny. Exercise the normal 1450-pair count check and file IO.
        folder = self.root / "TrainDataset"
        for i in range(10, 1450):
            name = f"syn_{i:04d}.png"
            Image.new("RGB", (6, 8), (i % 256, i // 256, 12)).save(folder / "images" / name)
            Image.new("L", (6, 8), 255).save(folder / "masks" / name)
        with contextlib.redirect_stdout(io.StringIO()):
            report = prepare(self.root)
        train, val = load_holdout(self.root, 42)
        self.assertEqual((len(train), len(val)), (1305, 145))
        self.assertEqual(report["status"], "checked")
        self.assertFalse({p.md5 for p in train} & {p.md5 for p in val})
        self.assertTrue(all(p.image.startswith("TrainDataset/") for p in train + val))

    def test_csv_guard_and_binary_mask(self):
        label = self.root / "TrainDataset/masks/syn_0000.png"
        with Image.open(label) as im:
            original = np.array(im)
        Image.fromarray(original // 255).save(label)
        self.assertEqual(self.audit()["status"], "checked")
        train, val = load_holdout(self.root, 42, True)
        pair = next(p for p in train + val if p.mask.endswith("syn_0000.png"))
        x, y, _ = PolypDataset(self.root, [pair])[0]
        self.assertEqual(tuple(x.shape), (3, 256, 256))
        self.assertTrue(np.array_equal(y[0].numpy(), original // 255))
        f = self.root / "splits/val.csv"
        f.write_text(f.read_text().replace("TrainDataset", "TestDataset/Kvasir"))
        with self.assertRaises(ValueError):
            load_holdout(self.root, 42, True)

    def test_augmentation_alignment_seed_and_disabled_identity(self):
        # A deliberately asymmetric marker makes every flip/quarter turn visible.
        marker = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        marker[17:41, 53:104] = 255
        marker[30:79, 56:65] = 255
        for folder in ("images", "masks"):
            Image.fromarray(marker).save(self.root / "TrainDataset" / folder / "syn_0000.png")
        self.audit()
        train, val = load_holdout(self.root, 42, smoke=True)
        pairs = [p for p in train + val if p.image.endswith("syn_0000.png")]
        plain = PolypDataset(self.root, pairs, augment=False)
        enabled = PolypDataset(self.root, pairs, augment=True)
        expected = torch.from_numpy(marker).float() / 255
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        for dataset in (plain, PolypDataset(self.root, pairs), plain):
            x, y, _ = dataset[0]
            self.assertTrue(torch.equal(x, expected.expand_as(x)))
            self.assertTrue(torch.equal(y[0], expected))
        self.assertEqual(random.getstate(), state)

        def sequence():
            random.seed(42)
            outputs = []
            for _ in range(32):
                x, y, _ = enabled[0]
                self.assertTrue(torch.equal(x, y.expand_as(x)))
                self.assertEqual(y.sum().item(), expected.sum().item())
                outputs.append(y.numpy().tobytes())
            return outputs

        first = sequence()
        self.assertEqual(first, sequence())
        self.assertGreater(len(set(first)), 1)

    def test_duplicate_detection(self):
        image = self.root / "TrainDataset/images/syn_0000.png"
        dest = self.root / "TestDataset/Kvasir/images/syn_0000.png"
        shutil.copyfile(image, dest)
        with Image.open(image) as im:
            im.save(dest.with_name("syn_0001.png"), compress_level=9)
        with self.assertRaises(ValueError):
            self.audit()
        report = json.loads((self.root / "splits/md5_report.json").read_text())
        self.assertEqual(report["test_subsets"]["Kvasir"]["file_matches"], 1)
        self.assertEqual(report["test_subsets"]["Kvasir"]["rgb_matches"], 2)
        self.assertEqual(report["status"], "overlap")
        self.assertFalse((self.root / "splits/train.csv").exists())


class Models(unittest.TestCase):
    def test_lora_identity(self):
        base = nn.Linear(5, 7)
        x = torch.randn(4, 8, 5)
        layer = LoRALinear(base)
        self.assertTrue(torch.equal(layer(x), base(x)))
        self.assertFalse(base.weight.requires_grad)
        layer(x).sum().backward()
        self.assertGreater(torch.count_nonzero(layer.lora_B.weight.grad).item(), 0)

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(),
                         "Requires CUDA and official weights")
    def test_pretrained_both_modes(self):
        device = cuda_device()
        seed_everything(42)
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        y = (x[:, :1] > 0.6).float()
        reference = None
        for mode in ("baseline1", "baseline2"):
            model = PromptFreeLiteMedSAM(mode=mode, device=device)
            model.train()
            self.assertFalse(model.image_encoder.training)
            self.assertFalse(model.prompt_encoder.training)
            self.assertTrue(model.mask_decoder.training)
            for name, param in model.named_parameters():
                trainable = name.startswith("mask_decoder.") or (
                    mode == "baseline2" and ".lora_" in name)
                self.assertEqual(trainable, param.requires_grad, name)
            bn = {k: v.clone() for k, v in model.image_encoder.named_buffers() if "running_" in k}
            with amp():
                logits = model(x)
                loss = segmentation_loss(logits, y)
            self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(logits.shape, y.shape)
            self.assertFalse(torch.equal(logits[0], logits[1]))
            if reference is None:
                reference = logits.detach()
            else:
                torch.testing.assert_close(logits, reference, rtol=1e-3, atol=2e-3)
            loss.backward()
            self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)
                                for p in model.mask_decoder.parameters()))
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    self.assertIsNone(param.grad, name)
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                if "lora_B" in name:
                    self.assertGreater(torch.count_nonzero(param.grad).item(), 0, name)
            for k, v in model.image_encoder.named_buffers():
                if k in bn:
                    self.assertTrue(torch.equal(v, bn[k]))


class HaarFusion(unittest.TestCase):
    def test_dwt_band_order_norm_and_backward(self):
        dwt = HaarDWT2D()
        self.assertEqual(list(dwt.parameters()), [])
        tile = torch.tensor([[[[1., 2.], [3., 4.]], [[1., -1.], [-1., 1.]]]])
        self.assertEqual(dwt(tile).flatten().tolist(), [5, 0, -1, 0, -2, 0, 0, 2])
        x = torch.randn(2, 3, 256, 256, generator=torch.Generator().manual_seed(42),
                        requires_grad=True)
        y = dwt(x)
        self.assertEqual(y.shape, (2, 12, 128, 128))
        # Accumulate the two norms in double precision to isolate transform error.
        torch.testing.assert_close(torch.linalg.vector_norm(y.double()),
                                   torch.linalg.vector_norm(x.double()), rtol=0, atol=1e-5)
        (0.5 * y.square().sum()).backward()
        torch.testing.assert_close(x.grad, x.detach(), rtol=0, atol=1e-5)
        with self.assertRaises(ValueError):
            dwt(x[:, :, :-1])

    def test_config_only_changes_identifiers(self):
        cfg2 = load_config(ROOT / "configs/baseline2_lora.yaml")
        cfg3 = load_config(ROOT / "configs/baseline3_dwt.yaml")
        self.assertEqual(cfg3, dict(cfg2, mode="baseline3_dwt", exp_name="baseline3_dwt"))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_half_filter_accumulates_without_overflow(self):
        # The row sums exceed the half range even though the band values do not.
        x = torch.tensor([[[[40000., 40000.], [0., 0.]]]], device=cuda_device(),
                         dtype=torch.float16)
        with amp():
            y = HaarDWT2D()(x)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(y.flatten().tolist(), [40000, 0, 40000, 0])

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_pretrained_zero_residual_and_reload(self):
        device = cuda_device()
        cfg = load_config(ROOT / "configs/baseline3_dwt.yaml")
        cfg.update(random_init=False, smoke=False)
        seed_everything(42)
        b2 = PromptFreeLiteMedSAM(mode="baseline2", device=device).eval()
        seed_everything(42)
        b3 = build_model(cfg, device).eval()
        self.assertFalse(hasattr(b2, "fusion_head"))
        self.assertIsInstance(b3.fusion_head, PlainDWTFusionHead)
        self.assertEqual(b2.lora_targets, b3.lora_targets)
        self.assertEqual(torch.count_nonzero(b3.fusion_head.output.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(b3.fusion_head.output.bias).item(), 0)
        extra = parameter_counts(b3.fusion_head)["trainable_params"]
        self.assertGreater(extra, 0)
        self.assertLess(extra, 100_000)
        for key, value in parameter_counts(b2).items():
            self.assertEqual(parameter_counts(b3)[key] - value, extra)
        state3 = b3.state_dict()
        for key, value in b2.state_dict().items():
            self.assertTrue(torch.equal(value, state3[key]), key)
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.inference_mode(), amp():
            expected, actual = b2(x), b3(x)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(expected, actual))
        # Use a nonzero residual to catch a missing head during strict reload.
        with torch.no_grad():
            b3.fusion_head.output.bias.fill_(0.25)
        work = ROOT / "work"
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            path = Path(temp) / "best_model.pth"
            torch.save(dict(model=b3.state_dict(), config=cfg, epoch=1, val_dice=0.5), path)
            restored = build_model(cfg, device, restore=True)
            self.assertEqual(restore_model(restored, path, cfg), (1, 0.5))
            with torch.inference_mode(), amp():
                self.assertTrue(torch.equal(restored(x), actual + 0.25))

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_b3_gradient_paths_at_initialization_and_after_update(self):
        device = cuda_device()
        seed_everything(42)
        model = PromptFreeLiteMedSAM(mode="baseline3_dwt", device=device).train()
        self.assertFalse(model.image_encoder.training)
        self.assertFalse(model.prompt_encoder.training)
        self.assertTrue(model.fusion_head.training and model.mask_decoder.training)
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        y = (x[:, :1] > 0.65).float()
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with amp():
                loss = segmentation_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            changed = set()
            for name, p in model.named_parameters():
                allowed = name.startswith(("mask_decoder.", "fusion_head.")) or ".lora_" in name
                self.assertEqual(p.requires_grad, allowed, name)
                if not allowed:
                    self.assertIsNone(p.grad, name)
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    if torch.count_nonzero(p.grad):
                        changed.add(name)
            self.assertIn("fusion_head.output.weight", changed)
            self.assertTrue(any(k.startswith("mask_decoder.") for k in changed))
            self.assertEqual(sum("lora_B.weight" in k for k in changed), len(model.lora_targets))
            # The final zero convolution initially blocks upstream head gradients.
            for branch in ("frequency", "semantic", "fuse", "refine"):
                self.assertEqual(f"fusion_head.{branch}.0.weight" in changed, step == 1)
            self.assertEqual(any("lora_A.weight" in k for k in changed), step == 1)
            scaler.step(opt)
            scaler.update()


class SemanticGateTests(unittest.TestCase):
    def test_region_values_and_fixed_error_membership(self):
        y, x = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
        gt = (x >= 60) & (x < 160) & (y >= 30) & (y < 130)
        rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
        values = image_features(rgb, gt, gt.astype(float))
        self.assertEqual(values["g_lesion"], 1.0)
        self.assertEqual(values["g_background"], 0.0)
        self.assertEqual(values["g_far"], 0.0)
        self.assertTrue(0 < values["g_edge"] < 1)
        with self.assertRaises(ValueError):
            image_features(rgb, gt, gt.astype(float) * 2)
        index = {i: dict(fp=int(i < 20), fn=int(i >= 20),
                         dominant="FP" if i < 20 else "FN") for i in range(40)}
        reverse = dict(reversed(list(index.items())))
        counts = error_counts([index, index, reverse], dict(all=list(index), b2_worst20=list(index)[:20]))
        self.assertEqual(counts["各自 Worst-20"]["P3"]["fn"], 20)
        self.assertEqual(counts["固定 B2 Worst-20"]["P3"]["fp"], 20)

    def test_dynamic_grid_and_scoped_hook(self):
        deep = torch.randn(2, 7, 3, 5)
        grid = torch.randn(2, 9, 6, 10)
        tokens = grid.flatten(2).transpose(1, 2).contiguous()
        self.assertIs(shallow_grid(grid, deep), grid)
        self.assertTrue(torch.equal(shallow_grid(tokens, deep), grid))
        for invalid in (grid[:, :, :-1], tokens[:, :-1], tokens[:1], grid[0, 0]):
            with self.assertRaises(ValueError):
                shallow_grid(invalid, deep)

        class Broken(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Identity()])

            def forward(self, x):
                self.layers[0](x)
                raise RuntimeError("Interrupted after stage 0")

        encoder = Broken()
        with self.assertRaisesRegex(RuntimeError, "Interrupted"):
            _encode_pair(encoder, grid)
        self.assertFalse(encoder.layers[0]._forward_hooks)

    def test_high_only_and_both_semantic_gates(self):
        torch.manual_seed(42)
        layer = SemanticFrequencyGate(9, 11).eval()
        shallow = torch.randn(2, 9, 8, 12)
        deep = torch.randn(2, 11, 4, 6)
        # Force a nonzero residual so a test cannot pass solely due to zero init.
        with torch.no_grad():
            nn.init.normal_(layer.output.weight, mean=0., std=0.1)
            expected, spatial = layer(shallow, deep, return_gate=True)
            channel = layer.channel(deep)
            self.assertEqual(spatial.shape, (2, 1, 4, 6))
            self.assertEqual(channel.shape, (2, 64, 1, 1))
            for weights in (spatial, channel):
                self.assertTrue(((weights >= 0) & (weights <= 1)).all())
            _, lh, hl, hh = layer.dwt(layer.compress(shallow)).chunk(4, 1)
            details = layer.high(torch.cat((lh, hl, hh), 1))
            ref = deep + layer.output(details * layer.spatial(deep) * channel)
            self.assertTrue(torch.equal(expected, ref))
            self.assertFalse(torch.equal(deep, expected))

            def perturb_ll(module, args, value):
                ll, lh, hl, hh = value.chunk(4, 1)
                return torch.cat((ll + 100, lh, hl, hh), 1)

            handle = layer.dwt.register_forward_hook(perturb_ll)
            try:
                self.assertTrue(torch.equal(expected, layer(shallow, deep)))
            finally:
                handle.remove()

    def test_configuration_parity(self):
        ref = load_config(ROOT / "configs/baseline2_lora.yaml")
        self.assertEqual(load_config(ROOT / "configs/p3_sfg.yaml"),
                         dict(ref, exp_name="p3_sfg", mode="p3_sfg"))

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_pretrained_equivalence_and_gate_interface(self):
        device = cuda_device()
        seed_everything(42)
        b2 = PromptFreeLiteMedSAM("baseline2", device=device).eval()
        seed_everything(42)
        p3 = PromptFreeLiteMedSAM("p3_sfg", device=device).eval()
        self.assertFalse(hasattr(p3, "fusion_head"))
        self.assertEqual(p3.lora_targets, b2.lora_targets)
        self.assertEqual(len(p3.lora_targets), 20)
        state = p3.state_dict()
        for name, tensor in b2.state_dict().items():
            self.assertTrue(torch.equal(state[name], tensor), name)
        for parameter in p3.sfg.output.parameters():
            self.assertEqual(parameter.count_nonzero().item(), 0)
        extra = parameter_counts(p3.sfg)["trainable_params"]
        self.assertTrue(0 < extra < 100_000)
        for key, count in parameter_counts(b2).items():
            self.assertEqual(parameter_counts(p3)[key] - count, extra)
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.inference_mode(), amp():
            original, result = b2(x), p3(x)
            extra_result, gate = p3(x, return_gate=True)
        self.assertEqual((original - result).abs().max().item(), 0)
        self.assertTrue(torch.equal(result, extra_result))
        self.assertEqual(gate.shape, (2, 1, *p3.stage_shapes["neck"][-2:]))
        self.assertFalse(p3.image_encoder.layers[0]._forward_hooks)

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_two_updates_frozen_buffers_and_strict_reload(self):
        device = cuda_device()
        seed_everything(42)
        cfg = dict(load_config(ROOT / "configs/p3_sfg.yaml"), smoke=False, random_init=False)
        model = build_model(cfg, device).train()
        self.assertTrue(model.mask_decoder.training and model.sfg.training)
        self.assertFalse(model.prompt_encoder.training or model.image_encoder.training)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        buffers = {n: t.clone() for n, t in model.named_buffers()}
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["lr"])
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        target = (x[:, :1] > 0.60).float()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with amp():
                loss = segmentation_loss(model(x), target)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nonzero = set()
            for name, p in model.named_parameters():
                allowed = name.startswith(("sfg.", "mask_decoder.")) or ".lora_" in name
                self.assertEqual(p.requires_grad, allowed, name)
                if not allowed:
                    self.assertIsNone(p.grad, name)
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    if p.grad.count_nonzero():
                        nonzero.add(name)
            self.assertIn("sfg.output.weight", nonzero)
            self.assertTrue(any(n.startswith("mask_decoder.") for n in nonzero))
            self.assertEqual(sum(n.endswith("lora_B.weight") for n in nonzero), 20)
            self.assertEqual(sum(n.endswith("lora_A.weight") for n in nonzero), 20 * step)
            for path in ("compress.0", "high.0", "spatial.0", "spatial.3", "channel.1"):
                self.assertEqual(f"sfg.{path}.weight" in nonzero, step == 1, path)
            scaler.step(opt)
            scaler.update()
            self.assertFalse(model.image_encoder.layers[0]._forward_hooks)
        for name, param in model.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(param, frozen[name]), name)
        for name, buf in model.named_buffers():
            self.assertTrue(torch.equal(buf, buffers[name]), name)
        model.eval()
        with torch.inference_mode(), amp():
            expected = model(x, return_gate=True)
        work = ROOT / "work"
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as tmp:
            path = Path(tmp) / "best_model.pth"
            torch.save(dict(model=model.state_dict(), config=cfg, epoch=1, val_dice=0.5), path)
            copy = build_model(cfg, device, restore=True)
            self.assertEqual(restore_model(copy, path, cfg), (1, 0.5))
            with torch.inference_mode(), amp():
                loaded = copy(x, return_gate=True)
            for first, second in zip(expected, loaded, strict=True):
                self.assertTrue(torch.equal(first, second))


class FrequencyAblations(unittest.TestCase):
    # LL, spatial, channel and trainable parameters above the LoRA baseline.
    modes = {
        "p3_no_gate": (False, False, False, 27072),
        "p3_ll_no_gate": (True, False, False, 29120),
        "p3_ll_spatial": (True, True, False, 37665),
        "p3_ll_channel": (True, False, True, 45568),
        "p3_with_ll": (True, True, True, 54113),
    }

    def test_unweighted_subset_means_and_incomplete_table(self):
        # Arithmetic fixture only. Unequal N must not weight the subset means.
        rows = [f"| {name} | {n} | 0.{i} | 0.{i} | {i} | 0.{i} | {i}0 | 0.2 |"
                for i, (name, n) in enumerate(SUBSETS.items(), start=1)]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.md"
            path.write_text("header\nseparator\n" + "\n".join(rows), encoding="utf-8")
            result = read_test_summary(path)
            self.assertEqual(float(result["同域两集"]["dice"]), 0.15)
            self.assertEqual(float(result["外部三集"]["dice"]), 0.4)
            self.assertEqual(float(result["五集宏平均"]["dice"]), 0.3)
            self.assertEqual(result["五集宏平均"]["fps"], 30)
            path.write_text("header\nseparator\n" + "\n".join(rows[:-1]), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_test_summary(path)

    def test_config_and_shared_initialization(self):
        cfg = load_config(ROOT / "configs/p3_sfg.yaml")
        torch.manual_seed(42)
        full = SemanticFrequencyGate(9, 11)
        for mode in self.modes:
            with self.subTest(mode=mode):
                self.assertEqual(load_config(ROOT / f"configs/{mode}.yaml"),
                                 dict(cfg, exp_name=mode, mode=mode))
                torch.manual_seed(42)
                module = SemanticFrequencyGate(9, 11, **SFG_VARIANTS[mode])
                wider, spatial, channel, _ = self.modes[mode]
                self.assertEqual((module.include_ll, module.use_spatial, module.use_channel,
                                  module.use_gate), (wider, spatial, channel, spatial or channel))
                self.assertEqual(hasattr(module, "spatial"), spatial)
                self.assertEqual(hasattr(module, "channel"), channel)
                self.assertEqual(module.high[0].in_channels, 128 if wider else 96)
                expected_keys = {k for k in full.state_dict()
                                 if (spatial or not k.startswith("spatial."))
                                 and (channel or not k.startswith("channel."))}
                self.assertEqual(set(module.state_dict()), expected_keys)
                for key, param in module.state_dict().items():
                    if wider and key == "high.0.weight":
                        continue
                    if key.startswith("channel.") and not spatial:
                        continue  # no spatial-layer RNG draws before this projection
                    self.assertTrue(torch.equal(param, full.state_dict()[key]), key)

    def test_independent_overrides(self):
        for default, sp, ch, expected in (
            (True, None, False, (True, False)), (False, True, None, (True, False)),
            (False, None, True, (False, True)), (True, False, False, (False, False)),
        ):
            layer = SemanticFrequencyGate(9, 11, use_gate=default, use_spatial=sp, use_channel=ch)
            self.assertEqual((layer.use_spatial, layer.use_channel), expected)
            self.assertEqual(layer.use_gate, any(expected))

    def test_exact_projection_inputs_and_residuals(self):
        torch.manual_seed(42)
        x, neck = torch.randn(2, 9, 8, 12), torch.randn(2, 11, 4, 6)
        with torch.no_grad():
            for mode in self.modes:
                layer = SemanticFrequencyGate(9, 11, **SFG_VARIANTS[mode])
                nn.init.normal_(layer.output.weight, std=0.1)
                bands = layer.dwt(layer.compress(x))
                ll, spatial, channel, _ = self.modes[mode]
                expected = layer.high(bands if ll else bands[:, 32:].contiguous())
                if not spatial:
                    with self.assertRaises(ValueError):
                        layer(x, neck, return_gate=True)
                    actual = layer(x, neck)
                else:
                    actual, gate = layer(x, neck, return_gate=True)
                    self.assertTrue(torch.equal(gate, layer.spatial(neck)))
                    self.assertTrue(torch.equal(actual, layer(x, neck)))
                    expected = expected * gate
                if channel:
                    expected = expected * layer.channel(neck)
                torch.testing.assert_close(actual, neck + layer.output(expected), rtol=0, atol=0)

                def change_ll(module, args, output):
                    ll, lh, hl, hh = output.chunk(4, 1)
                    return torch.cat((ll + 10, lh, hl, hh), 1)

                hook = layer.dwt.register_forward_hook(change_ll)
                try:
                    self.assertEqual(torch.equal(actual, layer(x, neck)), mode == "p3_no_gate")
                finally:
                    hook.remove()

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_all_variants_equal_b2_at_step_zero(self):
        device = cuda_device()
        seed_everything(42)
        b2 = PromptFreeLiteMedSAM("baseline2", device=device).eval()
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        with torch.inference_mode(), amp():
            reference = b2(x)
        for mode, (_, spatial, _, extra) in self.modes.items():
            with self.subTest(mode=mode):
                seed_everything(42)
                model = PromptFreeLiteMedSAM(mode, device=device).eval()
                self.assertEqual(model.lora_targets, b2.lora_targets)
                self.assertFalse(hasattr(model, "fusion_head"))
                weights = model.state_dict()
                for key, tensor in b2.state_dict().items():
                    self.assertTrue(torch.equal(weights[key], tensor), key)
                for key, value in parameter_counts(model).items():
                    self.assertEqual(value - parameter_counts(b2)[key], extra)
                for param in model.sfg.output.parameters():
                    self.assertEqual(param.count_nonzero().item(), 0)
                with torch.inference_mode(), amp():
                    self.assertEqual((model(x) - reference).abs().max().item(), 0)
                    if spatial:
                        logits, gate = model(x, return_gate=True)
                        self.assertTrue(torch.equal(logits, reference))
                        self.assertEqual(tuple(gate.shape), (2, 1, 64, 64))
                    else:
                        with self.assertRaisesRegex(ValueError, "no spatial gate"):
                            model(x, return_gate=True)

    def _exercise(self, mode):
        device = cuda_device()
        seed_everything(42)
        cfg = dict(load_config(ROOT / f"configs/{mode}.yaml"), smoke=False, random_init=False)
        model = build_model(cfg, device).train()
        self.assertFalse(model.image_encoder.training or model.prompt_encoder.training)
        self.assertTrue(model.sfg.training and model.mask_decoder.training)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        buffers = {n: t.clone() for n, t in model.named_buffers()}
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
        target = (x[:, :1] > 0.60).float()
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["lr"])
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with amp():
                loss = segmentation_loss(model(x), target)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nonzero = set()
            for name, p in model.named_parameters():
                allowed = name.startswith(("sfg.", "mask_decoder.")) or ".lora_" in name
                self.assertEqual(p.requires_grad, allowed, name)
                if not allowed:
                    self.assertIsNone(p.grad, name)
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all(), name)
                    if p.grad.count_nonzero():
                        nonzero.add(name)
            self.assertTrue(any(n.startswith("mask_decoder.") for n in nonzero))
            self.assertEqual(sum(n.endswith("lora_B.weight") for n in nonzero), 20)
            self.assertEqual(sum(n.endswith("lora_A.weight") for n in nonzero), 20 * step)
            for name, _ in model.sfg.named_parameters():
                if name.endswith("weight"):
                    self.assertEqual("sfg." + name in nonzero, step == 1 or name == "output.weight", name)
            if step and self.modes[mode][0]:
                self.assertGreater(model.sfg.high[0].weight.grad[:, :32].count_nonzero().item(), 0)
            scaler.step(opt)
            scaler.update()
        for n, t in model.named_parameters():
            if n in frozen:
                self.assertTrue(torch.equal(t, frozen[n]), n)
        for n, t in model.named_buffers():
            self.assertTrue(torch.equal(t, buffers[n]), n)
        self.assertFalse(model.image_encoder.layers[0]._forward_hooks)
        model.eval()
        with torch.inference_mode(), amp():
            expected = model(x)
        with TemporaryDirectory(dir=ROOT / "work") as temp:
            path = Path(temp) / "best_model.pth"
            torch.save(dict(model=model.state_dict(), config=cfg, epoch=2, val_dice=0.5), path)
            restored = build_model(cfg, device, restore=True)
            self.assertEqual(restore_model(restored, path, cfg), (2, 0.5))
            with torch.inference_mode(), amp():
                self.assertTrue(torch.equal(restored(x), expected))

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_no_gate_gradients_and_reload(self):
        self._exercise("p3_no_gate")

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_with_ll_gradients_and_reload(self):
        self._exercise("p3_with_ll")

    @unittest.skipUnless(torch.cuda.is_available() and WEIGHTS.is_file(), "Requires CUDA and weights")
    def test_four_band_controls_gradients_and_reload(self):
        for mode in ("p3_ll_no_gate", "p3_ll_spatial", "p3_ll_channel"):
            with self.subTest(mode=mode):
                self._exercise(mode)


class PairedGroups(unittest.TestCase):
    def test_fixed_b2_membership_strict_cutoffs_and_name_join(self):
        b2 = [dict(image=str(i), dice=i/25, hd95=15., nsd=0.7,
                   area=0.06 if i == 0 else 0.07, contrast=5.0 if i == 24 else 5.5)
              for i in range(25)]
        b3 = [dict(r, dice=1-r["dice"], hd95=13., nsd=0.8) for r in reversed(b2)]
        names = {r["image"] for r in b2}
        summary = paired_summary(b2, b3, names)
        self.assertEqual(summary["area_lt_007"]["n"], 1)
        self.assertEqual(summary["contrast_lt_55"]["n"], 1)
        self.assertEqual(summary["area_lt_007"]["dice"][2], 1)
        self.assertAlmostEqual(summary["contrast_lt_55"]["dice"][2], -0.92)
        self.assertAlmostEqual(summary["b2_worst20"]["dice"][2], 0.24)
        self.assertAlmostEqual(summary["b2_worst20"]["hd95"][2], -2)
        self.assertAlmostEqual(summary["b2_worst20"]["nsd"][2], 0.1)
        for bad in (b3[:-1], b3 + b3[:1], [dict(b3[0], area=0.1)] + b3[1:]):
            with self.assertRaises(ValueError):
                paired_summary(b2, bad, names)


if __name__ == "__main__":
    unittest.main()
