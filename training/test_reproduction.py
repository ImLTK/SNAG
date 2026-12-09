"""CPU-only synthetic tests. These fractions are not experimental results."""
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import contextlib
import io
import sys

import paper_tables
from paper_tables import ABLATIONS, BASELINE, FLAG_NAMES, FIVE, SNAG, needed_keys
from run_identity import resolve_run


def fake_run(variant, scenario, seed):
    value = {"variant": variant, "scenario": scenario, "seed": seed, "status": "completed",
             "checkpoint_sha256": "a" * 64, "split_sha256": "b" * 64}
    offset = {42: 0.0, 2025: 0.1, 2026: 0.2}[seed]
    f1 = 0.4 + offset + (0.05 if variant == SNAG else 0.0)
    fixed = dict(f1=f1, precision=0.7, recall=0.6, iou=0.4)
    tuned = fixed | {"f1": f1 - 0.2}
    if variant == BASELINE:
        return value | {"threshold_fixed": 0.5, "threshold_tuned": 0.7,
                        "metrics_fixed_0p5": fixed, "metrics_tuned": tuned}
    return value | {"ablation_id": variant, "spectral_mode": "rgb_nir_ndvi" if variant == FIVE else "nir_ndvi_only",
                    "ablation_flags": dict(zip(FLAG_NAMES, ABLATIONS.get(variant, (True,) * 5))),
                    "loss_strategy": "proposal_fixed_v1", "training_completed": True,
                    "best_threshold": 0.7, "test_all_metrics_fixed_0p5": {"dead_tree": fixed},
                    "west_all_metrics": {"dead_tree": tuned}}


class ReproductionTests(unittest.TestCase):
    def build(self, keys, mutate=None, broken_hash=False):
        files = {}
        for i, key in enumerate(keys):
            result = fake_run(*key)
            if mutate:
                mutate(result)
            files[f"result_{i}.json"] = json.dumps(result)
        entries = [{"variant": v, "scenario": sc, "seed": seed, "result": f"result_{i}.json",
                    "provenance": {"source_commit": "c" * 40,
                                   "result_sha256": hashlib.sha256(files[f"result_{i}.json"].encode()).hexdigest(),
                                   "split_sha256": "b" * 64, "checkpoint_sha256": "a" * 64}}
                   for i, (v, sc, seed) in enumerate(keys)]
        if broken_hash:
            entries[0]["provenance"]["result_sha256"] = "d" * 64
        files["manifest.json"] = json.dumps({"schema_version": 1, "runs": entries})
        with patch.object(Path, "read_text", lambda path, **kw: files[path.name]), \
                patch.object(Path, "open", lambda path, *args, **kwargs:
                             io.BytesIO(files[path.name].encode("utf-8"))):
            return paper_tables.paper_tables(Path("/mock/manifest.json"))

    def test_variants_and_seed_folders_are_isolated(self):
        root = Path("out")
        nir = resolve_run("e_to_w", 42)
        five = resolve_run("e_to_w", 42, "rgb_nir_ndvi")
        another = resolve_run("e_to_w", 2025)
        self.assertEqual(len({run.folder(root) for run in (nir, five, another)}), 3)
        self.assertEqual(nir.spectral_mode, "nir_ndvi_only")

    def test_tables_keep_operating_points_and_seed_sets_separate(self):
        table = self.build(list(needed_keys()))
        self.assertFalse(table["missing_runs"])
        self.assertEqual(table["table_1"]["e_to_w"][SNAG]["seeds"], [42])
        self.assertAlmostEqual(table["table_1"]["e_to_w"][SNAG]["fixed"]["f1"]["mean"], 0.45)
        self.assertAlmostEqual(table["table_1"]["e_to_w"][SNAG]["tuned"]["f1"]["mean"], 0.25)
        multi = table["table_3"]["e_to_w"][SNAG]
        self.assertEqual(multi["seeds"], [42, 2025, 2026])
        self.assertAlmostEqual(multi["fixed"]["f1"]["sample_std"], 0.1)
        self.assertAlmostEqual(table["table_3"]["climate"]["paired_delta_f1_nir_ndvi_minus_5channels"]["fixed"], 0.05)
        self.assertEqual(table["table_3"]["e_to_w"][BASELINE]["seeds"], [42])
        self.assertEqual(len(table["table_2"]), 6)

    def test_partial_inputs_do_not_present_partial_average(self):
        table = self.build([(SNAG, "e_to_w", 42), (SNAG, "e_to_w", 2026)])
        self.assertIsNotNone(table["table_1"]["e_to_w"][SNAG])
        self.assertIsNone(table["table_3"]["e_to_w"][SNAG])
        self.assertIsNone(table["table_1"]["mean_7_shifts"][SNAG])

    def test_reject_cross_variant_evidence_and_modified_bytes(self):
        key = (SNAG, "e_to_w", 42)
        with self.assertRaisesRegex(ValueError, "variant"):
            self.build([key], lambda row: row.update(spectral_mode="rgb_nir_ndvi"))
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.build([key], broken_hash=True)

    def test_reject_duplicate_run_and_unfinished_run(self):
        key = (FIVE, "climate", 42)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.build([key, key])
        with self.assertRaisesRegex(ValueError, "not completed"):
            self.build([key], lambda row: row.update(status="paused"))

    def test_strict_cli_emits_missing_report_and_exits_nonzero(self):
        writes = {}
        argv = ["paper_tables.py", "--manifest", "manifest.json", "--output", "report.json",
                "--require-complete"]
        with patch.object(sys, "argv", argv), \
                patch.object(Path, "read_text", return_value='{"schema_version": 1, "runs": []}'), \
                patch.object(Path, "mkdir"), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()), \
                patch.object(Path, "write_text", lambda path, data, **kw: writes.update({path.name: data})):
            with self.assertRaises(SystemExit) as stopped:
                paper_tables.main()
        self.assertEqual(stopped.exception.code, 2)
        report = json.loads(writes["report.json"])
        self.assertEqual(report["required_run_count"], len(report["missing_runs"]))


if __name__ == "__main__":
    unittest.main()
