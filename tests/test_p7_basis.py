"""CPU checks for the projection basis and the native spatial control."""
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from src.models.dwt import HaarDWT2D
from src.models.prompt_free_litemedsam import PromptFreeLiteMedSAM
from src.models.sfg import SFG_VARIANTS, SemanticFrequencyGate
from src.utils.runtime import parameter_counts


def transform():
    # Rows index bands first. Columns index the four row-major phases within each channel.
    h = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                      [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.double) / 2
    eye = torch.eye(32, dtype=torch.double)
    return torch.einsum("bi,cd->bcdi", h, eye).reshape(128, 128)


def layer(mode):
    return SemanticFrequencyGate(128, 256, **SFG_VARIANTS[mode]).double()


class BasisTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(42)

    def test_orthogonal_and_band_order(self):
        t = transform()
        self.assertTrue(torch.equal(t.T @ t, torch.eye(128, dtype=t.dtype)))
        basis = torch.eye(128, dtype=t.dtype).reshape(128, 32, 2, 2)
        self.assertTrue(torch.equal(HaarDWT2D()(basis).flatten(1), t.T))
        self.assertTrue(torch.equal(F.pixel_unshuffle(basis, 2).flatten(1), basis.flatten(1)))

    def test_details_annihilate_independent_constant_blocks(self):
        m = layer("p3_sfg")
        self.assertFalse(m.include_ll)
        values = torch.randn(2, 32, 4, 5, dtype=torch.double)
        u = values.repeat_interleave(2, 2).repeat_interleave(2, 3)
        ll, details = m.dwt(u).split([32, 96], dim=1)
        self.assertTrue(torch.equal(ll, 2 * values))
        self.assertEqual(torch.count_nonzero(details).item(), 0)
        self.assertEqual(torch.count_nonzero(m.high[0](details)).item(), 0)
        kernels = (m.high[0].weight.flatten(1) @ transform()[32:]).view(64, 32, 4)
        torch.testing.assert_close(kernels.sum(-1), torch.zeros_like(kernels[..., 0]),
                                   atol=1e-14, rtol=0)

    def test_projection_fusion_and_gradients(self):
        t = transform()
        haar, phases, stride = (layer(mode) for mode in
                                ("p3_with_ll", "p3_pu_with_ll", "p3_with_ll"))
        with torch.no_grad():
            haar.output.weight.normal_(std=0.07)
            phases.load_state_dict(haar.state_dict())
            stride.load_state_dict(haar.state_dict())
            projected = haar.high[0].weight.flatten(1) @ t
            phases.high[0].weight.copy_(projected.view(64, 128, 1, 1))
            stride.dwt = nn.Identity()
            stride.high[0] = nn.Conv2d(32, 64, 2, stride=2, bias=False).double()
            stride.high[0].weight.copy_(projected.reshape(64, 32, 2, 2))

        x = torch.randn(2, 128, 8, 10, dtype=torch.double)
        z = torch.randn(2, 256, 4, 5, dtype=torch.double)
        direction = torch.randn_like(z)

        def evaluate(m):
            a, b = (v.clone().requires_grad_() for v in (x, z))
            features = []
            hook = m.high[0].register_forward_hook(lambda _, args, y: features.append(y.detach()))
            try:
                y = m(a, b)
            finally:
                hook.remove()
            self.assertGreater((y - b).abs().max().item(), 1e-4)
            y.backward(direction)
            grads = {k: p.grad for k, p in m.named_parameters()}
            dw = grads.pop("high.0.weight").flatten(1)
            self.assertGreater(dw.abs().max().item(), 1e-4)
            return dict(projection=features[0], fused=y, shallow=a.grad, deep=b.grad,
                        kernel=dw @ t if m is haar else dw, **grads)

        ref = evaluate(haar)
        for alternative in (phases, stride):
            other = evaluate(alternative)
            self.assertEqual(ref.keys(), other.keys())
            for k in ref:
                with self.subTest(parameter=k):
                    torch.testing.assert_close(other[k], ref[k], atol=2e-11, rtol=2e-11)

    def test_native_initialization_and_cpu_rng(self):
        # Skip the expensive shape probe only. Instantiate the actual complete architecture.
        def probe(encoder, device, stage_shapes):
            stage_shapes.update(shallow=[1, 128, 128, 128], neck=[1, 256, 64, 64])
            return 256, (64, 64)

        def construct(mode):
            torch.random.default_generator.manual_seed(123)
            with patch("src.models.prompt_free_litemedsam._probe", probe):
                model = PromptFreeLiteMedSAM(mode, random_init=True, device="cpu")
            return model, torch.get_rng_state()

        h, r1 = construct("p3_with_ll")
        p, r2 = construct("p3_pu_with_ll")
        self.assertTrue(torch.equal(r1, r2))
        self.assertFalse(h.sfg.pixel_unshuffle)
        self.assertTrue(p.sfg.pixel_unshuffle)
        self.assertEqual(parameter_counts(p), dict(total_params=9889957, trainable_params=4156997))
        self.assertEqual(parameter_counts(h), parameter_counts(p))
        self.assertEqual(tuple(p.sfg.high[0].weight.shape), (64, 128, 1, 1))
        self.assertTrue(torch.equal(p.sfg.high[0].weight, h.sfg.high[0].weight))
        self.assertEqual(h.state_dict().keys(), p.state_dict().keys())
        state = p.state_dict()
        for name, value in h.state_dict().items():
            self.assertTrue(torch.equal(value, state[name]), name)
        self.assertEqual(torch.count_nonzero(p.sfg.output.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(p.sfg.output.bias).item(), 0)
