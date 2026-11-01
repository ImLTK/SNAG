"""CPU checks for the PDF-derived production objective; no GPU training run."""

import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pilot_runtime as runtime
import prototype_streaming
from pilot_components import prototype_loss as real_prototype_loss
from execution_config import FIXED_EXECUTION_CONFIG
from pilot_loss import (FIXED_AUXILIARY_COEFFICIENTS, FIXED_LOSS_STRATEGY,
                        M2F_COMPONENT_COEFFICIENTS, M2F_FIXED_COEFFICIENT)
from training_schedule import exposure_updates, resolve_training_schedule

SPEC = json.loads((ROOT / "proposal_loss_spec.json").read_text())


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.decode_head = None
        self._last_mask_features = None

    def forward_main(self, rgb, spec, label):
        value = self.weight * rgb
        return {"cls_predictions": [value], "mask_predictions": [value],
                "refined_logits": value, "mask_features": value}

    def forward_mim(self, rgb):
        return self.weight * rgb, None


def toy_batch(size=4):
    rgb = torch.arange(1, size + 1, dtype=torch.float32).reshape(size, 1, 1, 1) / size
    return {"rgb": rgb, "spec": rgb, "label": torch.ones(size, 1, 1, dtype=torch.long),
            "mim_target": rgb, "valid": torch.ones(size, 1, 1, dtype=torch.bool),
            "domain": torch.arange(size) % 2}


def fake_m2f(_head, classes, _masks, _labels):
    raw = classes[0].square().mean()
    cls = M2F_COMPONENT_COEFFICIENTS["cls"] * raw
    mask = M2F_COMPONENT_COEFFICIENTS["mask"] * raw
    dice = M2F_COMPONENT_COEFFICIENTS["dice"] * raw
    return {"m2f/cls": cls, "m2f/mask": mask, "m2f/dice": dice,
            "m2f/total": cls + mask + dice}


class FixedObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.patches = [
            patch.object(runtime, "mask2former_loss", fake_m2f),
            patch.object(runtime, "refinement_loss", lambda logits, _label: logits.square().mean()),
            patch.object(runtime, "mim_loss", lambda pred, *_: pred.square().mean()),
            patch.object(runtime, "prototype_loss", lambda feat, *_: feat.square().mean()),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()

    def test_coefficients_and_schedule_match_pdf_spec(self):
        proposal = ROOT / "docs" / SPEC["source"]
        self.assertEqual(hashlib.sha256(proposal.read_bytes()).hexdigest(),
                         SPEC["source_sha256"])
        self.assertEqual(M2F_FIXED_COEFFICIENT, SPEC["m2f_outer"]["value"])
        self.assertEqual(M2F_COMPONENT_COEFFICIENTS,
                         {name: item["value"] for name, item in SPEC["m2f_components"].items()})
        self.assertEqual(FIXED_AUXILIARY_COEFFICIENTS,
                         {name: item["value"] for name, item in SPEC["auxiliary"].items()})
        schedule = resolve_training_schedule(6825, FIXED_EXECUTION_CONFIG)
        self.assertEqual(schedule["warmup_updates"], exposure_updates(SPEC["warmup_updates"]["value"]))
        self.assertEqual(schedule["prototype_threshold_updates"],
                         exposure_updates(SPEC["prototype"]["after_update"]))
        self.assertEqual(schedule["prototype_start_update"],
                         exposure_updates(SPEC["prototype"]["after_update"]) + 1)
        config = ast.parse((ROOT / "src" / "cross_earth_config.py").read_text())
        config_text = ast.unparse(config)
        for name, coefficient in M2F_COMPONENT_COEFFICIENTS.items():
            self.assertIn(f"loss_{name}=dict(", config_text)
            section = config_text.split(f"loss_{name}=dict(", 1)[1].split("),", 1)[0]
            self.assertIn(f"loss_weight={coefficient}", section)

    def test_fixed_terms_and_prototype_activation(self):
        model, batch = Toy(), toy_batch()
        threshold = exposure_updates(SPEC["prototype"]["after_update"])
        for iteration, enabled, expected_active in (
                (threshold, True, False), (threshold + 1, False, False),
                (threshold + 1, True, True)):
            loss, parts, _ = runtime.one_loss(
                model, batch, iteration, enabled,
                prototype_threshold=threshold)
            expected = (M2F_FIXED_COEFFICIENT * parts["m2f_raw"]
                        + FIXED_AUXILIARY_COEFFICIENTS["ref"] * parts["ref"]
                        + FIXED_AUXILIARY_COEFFICIENTS["mim"] * parts["mim"]
                        + (FIXED_AUXILIARY_COEFFICIENTS["proto"] * parts["proto"]
                           if expected_active else 0.0))
            self.assertAlmostEqual(float(loss.detach()), expected, places=5)
            self.assertEqual(parts["proto"] > 0, expected_active)
            self.assertGreater(parts["ref"], 0)
            self.assertGreater(parts["mim"], 0)

    def test_microbatch_update_and_toy_learning(self):
        results = []
        for micro_size in (1, 2, 4):
            model = Toy()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            initial = None
            for iteration in range(1, 11):
                parts, _ = runtime._train_step_once(
                    model, toy_batch(), optimizer, scaler, iteration,
                    False, micro_size=micro_size)
                if initial is None:
                    initial = parts["total"]
            self.assertLess(parts["total"], initial)
            self.assertEqual(parts["proto_active"], 0)
            self.assertEqual(parts["proto_fixed_contribution"], 0)
            self.assertAlmostEqual(parts["ref_fixed_contribution"], parts["ref"])
            self.assertAlmostEqual(parts["mim_fixed_contribution"], parts["mim"])
            payload = runtime.fixed_loss_payload(parts)
            self.assertFalse(any("gradnorm" in key or "probe" in key for key in payload))
            self.assertAlmostEqual(payload["loss/total"], sum(
                payload[f"loss/contributions/{name}"]
                for name in ("m2f", "ref", "mim", "proto")))
            results.append(float(model.weight.detach()))
        for value in results[1:]:
            self.assertAlmostEqual(value, results[0], places=6)

    def test_checkpoint_rejects_other_strategy_and_balancer_state(self):
        model = Toy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        schedule = resolve_training_schedule(6825, FIXED_EXECUTION_CONFIG)
        metadata = {"execution": FIXED_EXECUTION_CONFIG,
                    "training_schedule": schedule, "loss_strategy": FIXED_LOSS_STRATEGY}
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / "fixed.pt"
            runtime.write_checkpoint(path, model, optimizer, scheduler, scaler,
                                     {"iteration": 1}, "run", lambda: {}, metadata)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertNotIn("gradnorm", payload["rng"])
            self.assertEqual(payload["metadata"]["loss_strategy"], FIXED_LOSS_STRATEGY)
            runtime.load_checkpoint(path, model, optimizer, scheduler, scaler,
                                    lambda _: None, expected_metadata=metadata)
            mismatched = {**metadata, "loss_strategy": "fixed_m2f_gradnorm_auxiliary_v1"}
            with self.assertRaisesRegex(ValueError, "loss strategy mismatch"):
                runtime.load_checkpoint(path, model, optimizer, scheduler, scaler,
                                        lambda _: None, expected_metadata=mismatched)
            payload["rng"]["gradnorm"] = {"weights": [1, 1, 1]}
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                runtime.load_checkpoint(path, model, optimizer, scheduler, scaler,
                                        lambda _: None, expected_metadata=metadata)
            import hashlib
            path.with_suffix(path.suffix + ".sha256").write_text(
                hashlib.sha256(path.read_bytes()).hexdigest() + "\n")
            with self.assertRaisesRegex(ValueError, "contains GradNorm state"):
                runtime.load_checkpoint(path, model, optimizer, scheduler, scaler,
                                        lambda _: None, expected_metadata=metadata)

    def test_default_runtime_does_not_import_gradnorm(self):
        tree = ast.parse((ROOT / "src" / "pilot_runtime.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn(node.module, {"gradnorm", "gradnorm_training"})

    def test_prototype_domain_and_pixel_eligibility(self):
        pixels = SPEC["prototype"]["minimum_pixels_per_class_per_domain"]
        feat = torch.randn(2, 3, 128, 128, requires_grad=True)
        label = torch.zeros(2, 128, 128, dtype=torch.long)
        label[:, :64] = 1
        domains = torch.tensor([0, 1])
        self.assertEqual(SPEC["prototype"]["minimum_eligible_domains"], 2)
        self.assertEqual(float(real_prototype_loss(
            feat, label, torch.tensor([0, 0]), n_min=pixels).detach()), 0.0)
        sparse = label.clone()
        sparse[1] = 0
        sparse[1, 0, 0] = 1
        self.assertEqual(float(real_prototype_loss(
            feat, sparse, domains, n_min=pixels).detach()), 0.0)
        self.assertGreaterEqual(float(real_prototype_loss(
            feat, label, domains, n_min=pixels).detach()), 0.0)

    def test_streamed_prototype_microbatch_update(self):
        def summary(_model, batch, micro_size, _rng):
            return {"loss": torch.tensor(2.0), "weights": {0: (1, 1)},
                    "states": [None] * ((len(batch["rgb"]) + micro_size - 1) // micro_size)}

        results = []
        with patch.object(prototype_streaming, "prototype_summary", summary), \
             patch.object(prototype_streaming, "prototype_micro_gradient",
                          lambda features, *_: torch.ones_like(features)), \
             patch.object(runtime, "_restore_rng", lambda _: None):
            for micro_size in (1, 2, 4):
                model = Toy()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                scaler = torch.amp.GradScaler("cuda", enabled=False)
                parts, _ = runtime._train_step_once(
                    model, toy_batch(), optimizer, scaler,
                    exposure_updates(SPEC["prototype"]["after_update"]) + 1, True,
                    micro_size=micro_size,
                    prototype_threshold=exposure_updates(SPEC["prototype"]["after_update"]))
                self.assertEqual(parts["proto_active"], 1)
                self.assertEqual(parts["proto_valid"], 1)
                self.assertAlmostEqual(parts["proto_fixed_contribution"],
                                       SPEC["auxiliary"]["proto"]["value"] * parts["proto"])
                results.append(float(model.weight.detach()))
        for value in results[1:]:
            self.assertAlmostEqual(value, results[0], places=6)


if __name__ == "__main__":
    unittest.main()
