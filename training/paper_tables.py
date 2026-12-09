"""Build paper-shaped metric tables from explicitly identified original artifacts."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path

from run_identity import FIXED_LOSS, PAPER_SEEDS, SCENARIOS, read_json, sha256_file

BASELINE = "dinov2_l"
SNAG = "nir_ndvi"
FIVE = "5channels"
METRICS = ("f1", "precision", "recall", "iou")
ABLATIONS = {
    "ablation_1_rgb_rein": (False, False, False, False, False),
    "ablation_2_plus_spectral_inj": (True, False, False, False, False),
    "ablation_3_skip_refine": (True, True, True, False, False),
    "ablation_4_mim": (True, True, True, True, False),
}
FLAG_NAMES = ("use_spectral_branch", "use_c2_skip", "use_c1_refine", "use_mim", "use_proto")
MAIN_MODELS = (BASELINE, FIVE, SNAG)
TWO_SHIFTS = ("e_to_w", "climate")


def fraction(value, label):
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a finite fraction in [0,1]")
    return float(value)


def digest(value, label, digits=64):
    if not isinstance(value, str) or not re.fullmatch(rf"[a-f0-9]{{{digits}}}", value):
        raise ValueError(f"{label} must be a lowercase hexadecimal digest of length {digits}")
    return value


def checked_metrics(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"Missing metrics object: {label}")
    return {metric: fraction(value.get(metric), f"{label}.{metric}") for metric in METRICS}


def snag_metrics(result, label):
    fixed = result.get("test_all_metrics_fixed_0p5")
    tuned = result.get("west_all_metrics")
    return {
        "fixed": checked_metrics(fixed.get("dead_tree") if isinstance(fixed, dict) else None,
                                 f"{label}.fixed"),
        "tuned": checked_metrics(tuned.get("dead_tree") if isinstance(tuned, dict) else None,
                                 f"{label}.tuned"),
    }


def needed_keys():
    for scenario in SCENARIOS:
        for variant in MAIN_MODELS:
            if scenario == "random" or scenario in TWO_SHIFTS and variant != BASELINE:
                seeds = PAPER_SEEDS
            else:
                seeds = (42,)
            for seed in seeds:
                yield variant, scenario, seed
    for variant in ABLATIONS:
        for scenario in TWO_SHIFTS:
            yield variant, scenario, 42


def load_record(entry, base, needed):
    key = entry.get("variant"), entry.get("scenario"), entry.get("seed")
    if not isinstance(key[0], str) or not isinstance(key[1], str) or type(key[2]) is not int or key not in needed:
        raise ValueError(f"Unexpected run in paper manifest: {key!r}")
    file_name = entry.get("result")
    if not isinstance(file_name, str) or not file_name:
        raise ValueError(f"Missing result path for {key}")
    file = base / file_name
    provenance = entry.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"Missing provenance for {key}")
    for field, width in (("source_commit", 40), ("split_sha256", 64),
                         ("checkpoint_sha256", 64), ("result_sha256", 64)):
        digest(provenance.get(field), f"{key}.{field}", width)
    if sha256_file(file) != provenance["result_sha256"]:
        raise ValueError(f"Result checksum mismatch: {file}")
    result = read_json(file)
    variant, scenario, seed = key
    if result.get("scenario") != scenario or type(result.get("seed")) is not int or result["seed"] != seed:
        raise ValueError(f"Result scenario/seed mismatch: {file}")
    if result.get("status") != "completed":
        raise ValueError(f"Result is not completed: {file}")
    for field in ("split_sha256", "checkpoint_sha256"):
        if field in result and result[field] != provenance[field]:
            raise ValueError(f"Result {field} differs from its manifest: {file}")
    if variant == BASELINE:
        if (result.get("variant") != BASELINE or result.get("threshold_fixed") != 0.5
                or any(field not in result for field in ("split_sha256", "checkpoint_sha256"))):
            raise ValueError(f"Baseline variant, threshold or provenance missing/mismatched: {file}")
        tau = fraction(result.get("threshold_tuned"), f"{file}.threshold_tuned")
        metrics = {name: checked_metrics(result.get(field), f"{file}.{field}")
                   for name, field in (("fixed", "metrics_fixed_0p5"), ("tuned", "metrics_tuned"))}
    else:
        mode = "rgb_nir_ndvi" if variant == FIVE else "nir_ndvi_only"
        expected_flags = dict(zip(FLAG_NAMES, ABLATIONS.get(variant, (True,) * len(FLAG_NAMES))))
        if (result.get("ablation_id") != variant or result.get("spectral_mode") != mode
                or result.get("training_completed") is not True):
            raise ValueError(f"SNAG variant or completion mismatch: {file}")
        # Historical outputs can lack flag/strategy fields. To use one, retain
        # original result bytes and recover these fields from its run identity.
        for field, expected in (("ablation_flags", expected_flags), ("loss_strategy", FIXED_LOSS)):
            if result.get(field, provenance.get(field)) != expected:
                raise ValueError(f"SNAG {field} mismatch or missing provenance: {file}")
        tau = fraction(result.get("best_threshold"), f"{file}.best_threshold")
        metrics = snag_metrics(result, file)
    return key, {"metrics": metrics, "source_threshold": tau, "provenance": provenance}


def describe(values):
    return {"mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values) > 1 else None}


def aggregate(records, variant, scenario, seeds):
    """Do not produce a partial-seed average."""
    if any((variant, scenario, seed) not in records for seed in seeds):
        return None
    selected = [records[variant, scenario, seed] for seed in seeds]
    return {"seeds": list(seeds), **{threshold: {
        metric: describe([row["metrics"][threshold][metric] for row in selected])
        for metric in METRICS} for threshold in ("fixed", "tuned")}}


def paper_tables(manifest):
    data = read_json(manifest)
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Expected paper manifest schema_version 1")
    entries = data.get("runs")
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("Manifest runs must be a list of objects")
    needed = set(needed_keys())
    records = {}
    for entry in entries:
        key, value = load_record(entry, manifest.parent, needed)
        if key in records:
            raise ValueError(f"Duplicate paper run: {key}")
        records[key] = value
    external = data.get("published_references", {})
    if not isinstance(external, dict) or set(external) - set(SCENARIOS):
        raise ValueError("published_references may contain only named Table 1 scenarios")
    for scenario, value in external.items():
        if (not isinstance(value, dict) or not isinstance(value.get("citation"), str)
                or not value["citation"].strip() or not isinstance(value.get("model"), str)
                or not value["model"].strip()):
            raise ValueError(f"Published {scenario} reference needs a model and citation")
        fraction(value.get("f1"), f"published {scenario}.f1")
        if "sample_std" in value:
            fraction(value["sample_std"], f"published {scenario}.sample_std")

    table1 = {scenario: {**{variant: aggregate(records, variant, scenario,
                PAPER_SEEDS if scenario == "random" else (42,)) for variant in MAIN_MODELS},
                "published_reference": external.get(scenario)} for scenario in SCENARIOS}
    shifts = [table1[scenario] for scenario in SCENARIOS if scenario != "random"]
    table1["mean_7_shifts"] = {
        variant: {threshold: {metric: statistics.mean(
            row[variant][threshold][metric]["mean"] for row in shifts)
            for metric in METRICS} for threshold in ("fixed", "tuned")}
        if all(row[variant] is not None for row in shifts) else None for variant in MAIN_MODELS
    }
    table1["mean_7_shifts"]["published_reference_f1"] = (
        statistics.mean(row["published_reference"]["f1"] for row in shifts)
        if all(row["published_reference"] is not None for row in shifts) else None)

    table2 = {}
    for variant in (BASELINE, *ABLATIONS, SNAG):
        rows = {scenario: aggregate(records, variant, scenario, (42,)) for scenario in TWO_SHIFTS}
        table2[variant] = {**rows, "mean_2_shifts": {
            threshold: statistics.mean(row[threshold]["f1"]["mean"] for row in rows.values())
            for threshold in ("fixed", "tuned")} if all(row is not None for row in rows.values()) else None}

    table3 = {}
    for scenario in TWO_SHIFTS:
        rows = {variant: aggregate(records, variant, scenario,
                (42,) if variant == BASELINE else PAPER_SEEDS) for variant in MAIN_MODELS}
        rows["published_reference"] = external.get(scenario)
        rows["paired_delta_f1_nir_ndvi_minus_5channels"] = {
            threshold: statistics.mean(records[SNAG, scenario, seed]["metrics"][threshold]["f1"]
                - records[FIVE, scenario, seed]["metrics"][threshold]["f1"] for seed in PAPER_SEEDS)
            for threshold in ("fixed", "tuned")} if rows[SNAG] is not None and rows[FIVE] is not None else None
        table3[scenario] = rows

    return {"schema_version": 1, "metric_scale": "fraction (multiply by 100 for percent)",
            "fixed_threshold": "p > 0.5", "tuned_threshold": "p >= source-validation cutoff",
            "required_run_count": len(needed), "completed_run_count": len(records),
            "missing_runs": [dict(zip(("variant", "scenario", "seed"), key))
                             for key in sorted(needed - records.keys())],
            "missing_published_references": sorted(set(SCENARIOS) - external.keys()),
            "run_index": [dict(zip(("variant", "scenario", "seed"), key)) | records[key]
                          for key in sorted(records)],
            "table_1": table1, "table_2": table2, "table_3": table3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true",
                        help="Exit nonzero if any table input is missing; keep the diagnostic JSON")
    args = parser.parse_args()
    try:
        result = paper_tables(args.manifest.resolve())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {result['completed_run_count']}/{result['required_run_count']} verified manifest runs "
          f"to {args.output}; {len(result['missing_published_references'])} published references missing.")
    if args.require_complete and (result["missing_runs"] or result["missing_published_references"]):
        parser.exit(2, "Paper tables are incomplete; see missing_runs and missing_published_references.\n")


if __name__ == "__main__":
    main()
