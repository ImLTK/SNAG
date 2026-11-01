"""The team launcher must run every required seed and skip only complete results."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_assignment


class AssignmentTests(unittest.TestCase):
    def test_random_runs_three_seeds_and_skips_completed_seed(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            output = Path(temporary)
            completed = output / "random" / "seed_42" / "result.json"
            completed.parent.mkdir(parents=True)
            completed.write_text(json.dumps({
                "scenario": "random", "seed": 42, "west_all_metrics": {}
            }))
            argv = ["run_assignment.py", "--task", "random", "--data", "data",
                    "--output", str(output)]
            with patch.object(sys, "argv", argv), patch.object(
                run_assignment.subprocess, "run"
            ) as subprocess_run:
                run_assignment.main()
            training = [call.args[0] for call in subprocess_run.call_args_list
                        if "run_task.py" in call.args[0][1]]
            self.assertEqual([cmd[cmd.index("--seed") + 1] for cmd in training],
                             ["2025", "2026"])
            summary = [call for call in subprocess_run.call_args_list
                       if "summarize.py" in call.args[0][1]]
            self.assertEqual(len(summary), 3)

    def test_invalid_completed_result_is_not_skipped(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            output = Path(temporary)
            completed = output / "e_to_w" / "seed_42" / "result.json"
            completed.parent.mkdir(parents=True)
            completed.write_text(json.dumps({"scenario": "forest", "seed": 42}))
            argv = ["run_assignment.py", "--task", "e_to_w", "--data", "data",
                    "--output", str(output)]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "Result identity mismatch"):
                    run_assignment.main()


if __name__ == "__main__":
    unittest.main()
