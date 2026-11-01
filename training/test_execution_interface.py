"""CPU checks for EB8 accumulation; real RTX 4090 is a separate startup gate."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from execution_config import FIXED_EXECUTION_CONFIG
from training_schedule import resolve_training_schedule
import pilot_runtime as runtime


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.decode_head = None
        self._last_mask_features = None
        self.gradient_checkpointing = True
        self.main_chunks = []

    def forward_main(self, rgb, spec, label):
        self.main_chunks.append(len(rgb))
        value = self.weight * rgb
        return {"cls_predictions": [value], "mask_predictions": [value],
                "refined_logits": value, "mask_features": value}

    def forward_mim(self, rgb):
        return self.weight * rgb, None


def m2f_loss(_head, predictions, _masks, _labels):
    value = predictions[0].square().mean()
    zero = value * 0
    return {"m2f/total": value, "m2f/cls": value,
            "m2f/mask": zero, "m2f/dice": zero}


class EB8ExecutionTests(unittest.TestCase):
    def test_fixed_schedule_rejects_eb128(self):
        schedule = resolve_training_schedule(6825, FIXED_EXECUTION_CONFIG)
        self.assertEqual(schedule["effective_batch"], 8)
        self.assertEqual(schedule["prototype_start_update"], 2001)
        with self.assertRaisesRegex(ValueError, "effective batch 8"):
            resolve_training_schedule(6825, {"effective_batch": 128,
                                             "microbatch": 4,
                                             "checkpointing": False})

    def test_one_optimizer_step_and_no_double_division(self):
        x = torch.arange(1, 9, dtype=torch.float32).reshape(8, 1, 1, 1)
        batch = {"rgb": x, "spec": x, "label": torch.zeros(8, 1, 1, dtype=torch.long),
                 "mim_target": x, "valid": torch.ones(8, 1, 1, dtype=torch.bool)}
        results = []
        with patch.object(runtime, "mask2former_loss", side_effect=m2f_loss), \
             patch.object(runtime, "refinement_loss", side_effect=lambda logits, label: logits.sum() * 0), \
             patch.object(runtime, "mim_loss", side_effect=lambda pred, target, mask, valid: pred.sum() * 0), \
             patch.object(runtime, "_rng_state", side_effect=torch.get_rng_state), \
             patch.object(runtime, "_restore_rng", side_effect=torch.set_rng_state):
            for micro in (1, 2, 4, 8):
                model = Toy()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                updates = []
                optimizer.register_step_post_hook(lambda *_: updates.append(1))
                scaler = torch.amp.GradScaler("cuda", enabled=False)
                parts, norm = runtime.train_step(model, batch, optimizer, scaler,
                                                 1, False, micro_size=micro)
                self.assertEqual(len(updates), 1)
                self.assertEqual(model.main_chunks, [micro] * (8 // micro))
                self.assertAlmostEqual(float(model.weight.detach()), 0.49, places=5)
                self.assertAlmostEqual(norm, 51.0, places=4)
                self.assertAlmostEqual(parts["m2f_raw"], 25.5, places=5)
                self.assertEqual(parts["proto_active"], 0)
                results.append(float(model.weight.detach()))
        self.assertTrue(all(abs(x - results[0]) < 1e-6 for x in results))


if __name__ == "__main__":
    unittest.main()
