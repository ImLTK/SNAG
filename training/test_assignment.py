"""The launcher plans the paper variants and does not reuse mislabeled runs."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import run_assignment
from run_identity import resolve_run


class AssignmentTests(unittest.TestCase):
    def test_default_plan_for_east_to_west_and_climate(self):
        for scenario in ("e_to_w", "climate"):
            with self.subTest(scenario=scenario):
                stdout = io.StringIO()
                argv = ["run_assignment.py", "--task", scenario, "--data", "no-data",
                        "--output", "results", "--plan"]
                with patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout), \
                        patch.object(run_assignment.subprocess, "run") as subprocess_run:
                    run_assignment.main()
                planned = [json.loads(line) for line in stdout.getvalue().splitlines()]
                self.assertEqual([p["command"][p["command"].index("--seed") + 1] for p in planned],
                                 ["42", "2025", "2026"])
                self.assertIn("nir_ndvi_only", planned[0]["command"])
                self.assertIn("nir_ndvi", Path(planned[0]["output"]).parts)
                subprocess_run.assert_not_called()

    def test_mislabeled_completed_result_is_not_skipped(self):
        argv = ["run_assignment.py", "--task", "e_to_w", "--data", "data",
                "--output", "results", "--seed", "42"]
        mode = resolve_run("e_to_w", 42, "rgb_nir_ndvi")
        mislabeled = {"scenario": "e_to_w", "seed": 42, "ablation_id": mode.variant,
                      "spectral_mode": mode.spectral_mode, "ablation_flags": mode.model_flags,
                      "status": "completed", "training_completed": True}
        with patch.object(sys, "argv", argv), patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "read_text", return_value=json.dumps(mislabeled)), \
                patch.object(run_assignment.subprocess, "run") as subprocess_run:
            with self.assertRaisesRegex(ValueError, "Run identity mismatch"):
                run_assignment.main()
            subprocess_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
