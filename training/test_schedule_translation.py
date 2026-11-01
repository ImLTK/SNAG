"""Proposal EB8 schedule, with legacy exposure helper kept separate."""

import json
import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from execution_config import FIXED_EXECUTION_CONFIG
from pilot_loss import (FIXED_AUXILIARY_COEFFICIENTS,
                        M2F_COMPONENT_COEFFICIENTS, M2F_FIXED_COEFFICIENT)
from pilot_runtime import build_scheduler
from training_schedule import (exposure_updates, require_same_schedule,
                               resolve_training_schedule)

SPEC = json.loads((ROOT / "proposal_loss_spec.json").read_text())


class NativeEB8ScheduleTests(unittest.TestCase):
    def test_legacy_translation_helper_is_not_active(self):
        self.assertEqual(exposure_updates(1500, 128), 94)
        self.assertEqual(exposure_updates(2000, 128), 125)
        self.assertEqual(FIXED_EXECUTION_CONFIG["effective_batch"], 8)

    def test_forest_native_budget(self):
        schedule = resolve_training_schedule(6825, FIXED_EXECUTION_CONFIG)
        self.assertEqual(schedule["schedule_version"], "proposal_eb8_native_v1")
        self.assertEqual(schedule["steps_per_epoch"], math.ceil(6825 / 8))
        self.assertEqual(schedule["budget_updates"], min(30000, 40 * math.ceil(6825 / 8)))
        self.assertEqual(schedule["budget_updates"], 30000)
        self.assertEqual(schedule["warmup_updates"], SPEC["warmup_updates"]["value"])
        self.assertEqual(schedule["prototype_threshold_updates"],
                         SPEC["prototype"]["after_update"])
        self.assertEqual(schedule["prototype_start_update"], 2001)
        self.assertEqual(schedule["validation_interval"], 854)
        self.assertEqual(schedule["max_updates_cap"], 30000)
        self.assertEqual(schedule["poly_end_update"], 30000)
        self.assertEqual(schedule["exposure_conversion_ratio"], 1)

    def test_epoch_rule_and_execution_identity(self):
        for samples in (8, 80, 6825, 20000):
            for micro in (1, 2, 4, 8):
                execution = {"effective_batch": 8, "microbatch": micro,
                             "checkpointing": micro == 1}
                schedule = resolve_training_schedule(samples, execution)
                steps = math.ceil(samples / 8)
                self.assertEqual(schedule["steps_per_epoch"], steps)
                self.assertEqual(schedule["validation_interval"], min(2000, steps))
                self.assertEqual(schedule["budget_updates"], min(30000, 40 * steps))
        with self.assertRaisesRegex(ValueError, "effective batch 8"):
            resolve_training_schedule(6825, {"effective_batch": 128,
                                             "microbatch": 4, "checkpointing": False})
        recorded = resolve_training_schedule(6825, FIXED_EXECUTION_CONFIG)
        with self.assertRaisesRegex(ValueError, "schedule_version"):
            require_same_schedule({**recorded, "schedule_version":
                                   "proposal_eb8_to_eb128_v1"}, recorded)

    def test_poly_lr_and_fixed_objective(self):
        schedule = resolve_training_schedule(80, FIXED_EXECUTION_CONFIG)
        optimizer = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=1e-4)
        scheduler = build_scheduler(optimizer, schedule["budget_updates"],
                                    schedule["warmup_updates"], schedule["poly_power"])
        self.assertAlmostEqual(scheduler.get_last_lr()[0],
                               1e-4 / min(1500, schedule["budget_updates"] - 1))
        for _ in range(schedule["budget_updates"]):
            optimizer.step()
            scheduler.step()
        self.assertEqual(scheduler.get_last_lr()[0], 0.0)
        self.assertEqual(M2F_FIXED_COEFFICIENT, SPEC["m2f_outer"]["value"])
        self.assertEqual(M2F_COMPONENT_COEFFICIENTS,
                         {k: v["value"] for k, v in SPEC["m2f_components"].items()})
        self.assertEqual(FIXED_AUXILIARY_COEFFICIENTS,
                         {k: v["value"] for k, v in SPEC["auxiliary"].items()})


if __name__ == "__main__":
    unittest.main()
