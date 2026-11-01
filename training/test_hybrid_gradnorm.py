"""CPU checks for fixed M2F and auxiliary-only GradNorm gradient paths."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from gradnorm import (AUXILIARY_NAMES, AUXILIARY_COEFFICIENTS,
                      PROBE_LOSS_SCALE, GradNorm, shared_reins_gradients)
from pilot_components import LoRAReins, mim_loss, prototype_loss, refinement_loss
from prototype_streaming import prototype_summary, prototype_micro_gradient


class HybridGradNormTest(unittest.TestCase):
    def test_streaming_prototype_matches_full_batch_gradient(self):
        torch.manual_seed(31)
        features = torch.randn(7, 4, 128, 128)
        labels = torch.zeros(7, 512, 512, dtype=torch.long)
        labels[:, 256:, :] = 1
        labels[2, :256, :256] = 1
        domains = torch.tensor([0, 0, 1, 1, 2, 2, -1])

        class Model:
            _last_mask_features = None

            def forward_main(self, rgb, spec, label):
                self._last_mask_features = rgb
                return {"mask_features": rgb}

        batch = {"rgb": features, "spec": features, "label": labels,
                 "domain": domains}
        reference = features.detach().requires_grad_()
        loss = prototype_loss(reference, labels, domains)
        expected = torch.autograd.grad(loss, reference)[0]
        replay = prototype_summary(Model(), batch, 3, torch.get_rng_state)
        actual = torch.cat([
            prototype_micro_gradient(features[start:start + 3],
                                     labels[start:start + 3],
                                     domains[start:start + 3], replay["weights"])
            for start in range(0, len(features), 3)
        ])
        torch.testing.assert_close(replay["loss"], loss.detach(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)

    def test_auxiliary_weights_normalize_only_active_tasks(self):
        balancer = GradNorm()
        initial = balancer.weights.detach().clone()
        weights, record = balancer.update(
            [2.0, 0.5, 0.1],
            [3.0, 2.0, 1.0],
            step=0,
            raw_losses=[2.0, 0.5, 1.0],
            prototype_threshold=2,
        )
        self.assertEqual(AUXILIARY_NAMES, ("ref", "mim", "proto"))
        self.assertAlmostEqual(float(weights.sum()), 2.0, places=5)
        self.assertEqual(weights[2], 0)
        self.assertFalse(record["proto_valid"])
        self.assertNotEqual(float(weights[0]), float(initial[0]))
        self.assertNotEqual(float(weights[1]), float(initial[1]))

        weights, record = balancer.update(
            [1.5, 0.4, 0.1],
            [2.0, 1.0, 0.5],
            step=2,
            raw_losses=[1.5, 0.4, 1.0],
            prototype_threshold=2,
        )
        self.assertTrue(record["proto_valid"])
        self.assertTrue(record["proto_active"])
        self.assertGreater(float(weights[2]), 0)
        self.assertNotAlmostEqual(float(weights[2]), 1.0, places=5)
        self.assertAlmostEqual(float(weights.sum()), 3.0, places=5)

        weights, record = balancer.update(
            [1.0, 0.3, 0.1],
            [1.0, 1.0, 0.0],
            step=3,
            raw_losses=[1.0, 0.3, 1.0],
            prototype_threshold=2,
        )
        self.assertTrue(record["proto_active"])
        self.assertFalse(record["proto_valid"])
        self.assertGreater(float(weights[2]), 0)
        self.assertTrue(record["fallback_used"]["proto"])
        self.assertFalse(record["probe_valid"]["proto"])
        self.assertAlmostEqual(float(weights.sum()), 3.0, places=5)
        self.assertEqual(set(record["weights"]), {"ref", "mim", "proto"})
        self.assertNotIn("m2f", record["weights"])

    def test_scaled_probe_recovers_fp16_tiny_gradient(self):
        class Probe:
            learnable_tokens_a = torch.nn.Parameter(torch.ones(24, 2, 2))
            learnable_tokens_b = torch.nn.Parameter(torch.ones(24, 2, 2))

        probe = Probe()
        half_path = (probe.learnable_tokens_a[7].sum()
                     + probe.learnable_tokens_b[7].sum()).to(torch.float16)
        loss = 1 + half_path.float() * 1e-8
        ordinary = torch.autograd.grad(
            loss, (probe.learnable_tokens_a, probe.learnable_tokens_b),
            retain_graph=True)
        self.assertTrue(all(torch.count_nonzero(g[7]) == 0 for g in ordinary))
        recovered, diagnostic = shared_reins_gradients(
            loss, probe, return_diagnostics=True)
        self.assertGreater(PROBE_LOSS_SCALE, 1)
        self.assertTrue(all(torch.count_nonzero(g) > 0 for g in recovered))
        self.assertFalse(diagnostic["none"])
        self.assertFalse(diagnostic["nonfinite"])
        self.assertGreater(diagnostic["scaled_norm"], 0)
        self.assertGreater(diagnostic["unscaled_norm"], 0)
        self.assertAlmostEqual(float(recovered[0][0, 0]), 1e-8, delta=1e-10)

    def test_probe_failure_uses_previous_weight_and_recovers(self):
        balancer = GradNorm()
        initial, initial_record = balancer.update(
            [2, 1, 0], [0, 0, 0], 0, [2, 1, 0], prototype_threshold=2)
        self.assertEqual(initial.tolist(), [1.0, 1.0, 0.0])
        self.assertTrue(initial_record["fallback_used"]["ref"])
        self.assertTrue(initial_record["fallback_used"]["mim"])
        _, first = balancer.update([2, 1, 0], [1, 2, 0], 0,
                                   [2, 1, 0], prototype_threshold=2)
        previous = first["applied_weights"]["ref"]
        _, failed = balancer.update(
            [2, 1, 0], [0, 2, 0], 1, [2, 1, 0],
            prototype_threshold=2,
            probe_diagnostics={"ref": {"true_zero": True, "scaled_norm": 0.0}})
        self.assertEqual(failed["applied_weights"]["ref"], previous)
        self.assertTrue(failed["task_loss_valid"]["ref"])
        self.assertFalse(failed["probe_valid"]["ref"])
        self.assertTrue(failed["fallback_used"]["ref"])
        self.assertEqual(failed["weight_source"]["ref"], "fallback")
        self.assertEqual(failed["stored_weights"]["ref"], previous)
        self.assertAlmostEqual(failed["active_weight_sum"], 2, places=5)
        _, recovered = balancer.update([2, 1, 0], [1, 2, 0], 2,
                                       [2, 1, 0], prototype_threshold=3)
        self.assertTrue(recovered["probe_valid"]["ref"])
        self.assertFalse(recovered["fallback_used"]["ref"])
        self.assertGreater(recovered["applied_weights"]["ref"], 0)

    def test_nonfinite_and_none_probe_fall_back_without_weight_explosion(self):
        balancer = GradNorm()
        _, record = balancer.update(
            [1, 1, .08], [float("nan"), 0, 0], 2, [1, 1, .8],
            prototype_threshold=2,
            probe_diagnostics={"ref": {"nonfinite": True},
                               "mim": {"none": True}})
        self.assertEqual(record["applied_weights"],
                         {"ref": 1.0, "mim": 1.0, "proto": 1.0})
        self.assertTrue(record["probe_nonfinite"]["ref"])
        self.assertTrue(record["probe_none"]["mim"])
        self.assertIsNone(record["gradient_norms"]["ref"])
        self.assertEqual(record["active_weight_sum"], 3.0)
        with torch.no_grad():
            balancer.weights.fill_(3.0)
        _, capped = balancer.update([1, 1, .08], [0, 0, 0], 3,
                                    [1, 1, .8], prototype_threshold=2)
        self.assertAlmostEqual(capped["active_weight_sum"], 3.0, places=5)
        self.assertEqual(capped["stored_weights"],
                         {"ref": 3.0, "mim": 3.0, "proto": 3.0})
        self.assertTrue(capped["normalization_capped"])

    def test_prototype_activation_and_fallback_preserve_fixed_objective(self):
        balancer = GradNorm()
        before, record = balancer.update([1, 1, .08], [1, 1, 1], 0,
                                         [1, 1, .8], prototype_threshold=2)
        self.assertEqual(float(before[2]), 0)
        self.assertFalse(record["task_loss_valid"]["proto"])
        active, record = balancer.update([1, 1, .08], [1, 1, .01], 2,
                                         [1, 1, .8], prototype_threshold=2)
        self.assertTrue(record["proto_valid"])
        self.assertGreater(float(active[2]), 0)
        proto_weight = record["stored_weights"]["proto"]
        failed, record = balancer.update([1, 1, .08], [1, 1, 0], 3,
                                         [1, 1, .8], prototype_threshold=2)
        self.assertFalse(record["proto_valid"])
        self.assertTrue(record["task_loss_valid"]["proto"])
        self.assertTrue(record["fallback_used"]["proto"])
        self.assertEqual(float(failed[2]), proto_weight)
        self.assertAlmostEqual(record["weighted_losses"]["proto"],
                               proto_weight * .08, places=6)
        self.assertEqual(AUXILIARY_COEFFICIENTS,
                         {"ref": 1.0, "mim": 1.0, "proto": 0.1})
        self.assertNotIn("m2f", record["stored_weights"])

    def test_real_refinement_mim_and_prototype_paths_reach_probe(self):
        torch.manual_seed(19)
        reins = LoRAReins(
            num_layers=24,
            embed_dims=8,
            patch_size=2,
            query_dims=4,
            token_length=4,
            lora_dim=2,
        )
        tokens = torch.randn(4, 5, 8)
        output = reins(tokens, 7)
        features = output[:, 1:].transpose(1, 2).reshape(4, 8, 2, 2)

        labels = torch.zeros(4, 512, 512, dtype=torch.long)
        labels[:, 256:, 256:] = 1
        labels[1, :256, 256:] = 1
        labels[2, 256:, :256] = 1
        labels[3, :256, :256] = 1
        domains = torch.tensor([0, 0, 1, 1])

        refine_head = torch.nn.Conv2d(8, 2, 1)
        ref_loss = refinement_loss(refine_head(features), labels)
        mim_head = torch.nn.Conv2d(8, 4, 1)
        mim_prediction = mim_head(features)
        mim_target = torch.randn_like(mim_prediction)
        mim_loss_value = mim_loss(
            mim_prediction,
            mim_target,
            torch.ones(4, 2, 2, dtype=torch.bool),
            torch.ones(4, 2, 2, dtype=torch.bool),
        )
        mask_features = F.interpolate(features, size=(128, 128), mode="bilinear",
                                       align_corners=False)
        proto_loss = prototype_loss(mask_features, labels, domains)
        self.assertGreater(float(proto_loss.detach()), 0)

        ref_probe = shared_reins_gradients(ref_loss, reins)
        mim_probe = shared_reins_gradients(mim_loss_value, reins)
        self.assertGreater(sum(float(g.square().sum()) for g in ref_probe), 0)
        self.assertGreater(sum(float(g.square().sum()) for g in mim_probe), 0)

        replay_features = mask_features.detach().requires_grad_()
        replay_loss = prototype_loss(replay_features, labels, domains)
        replay_gradient = torch.autograd.grad(replay_loss, replay_features)[0]
        proto_surrogate = 0.1 * (mask_features * replay_gradient.detach()).sum()
        proto_probe = shared_reins_gradients(proto_surrogate, reins)
        self.assertGreater(sum(float(g.square().sum()) for g in proto_probe), 0)

        actual_parameters = (
            reins.learnable_tokens_a,
            reins.learnable_tokens_b,
        )
        actual_gradients = torch.autograd.grad(
            proto_surrogate, actual_parameters, retain_graph=True
        )
        self.assertGreater(float(actual_gradients[0][7].norm()), 0)
        self.assertGreater(float(actual_gradients[1][7].norm()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
