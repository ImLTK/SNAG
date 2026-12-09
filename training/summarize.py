"""Summarize completed runs for one spectral variant at both thresholds."""
import argparse
import json
from pathlib import Path

from paper_tables import describe, snag_metrics
from run_identity import DEFAULT_SPECTRAL, MODE_TO_VARIANT, PAPER_SEEDS, REPEATED, SCENARIOS, resolve_run


def summarize(root, mode):
    rows = []
    for scenario in SCENARIOS:
        for seeds in ((42,), PAPER_SEEDS) if scenario in REPEATED else ((42,),):
            records = []
            for seed in seeds:
                run = resolve_run(scenario, seed, mode)
                path = run.folder(root) / "result.json"
                if path.is_file():
                    records.append((seed, snag_metrics(run.completed(path), path)))
            row = {"scenario": scenario, "variant": MODE_TO_VARIANT[mode],
                   "required_seeds": list(seeds),
                   "completed_seeds": [seed for seed, _ in records]}
            row["summary_status"] = "complete" if len(records) == len(seeds) else "pending"
            row["dead_tree"] = {threshold: {
                metric: describe([item[threshold][metric] for _, item in records])
                for metric in ("f1", "precision", "recall", "iou")}
                for threshold in ("fixed", "tuned")} if row["summary_status"] == "complete" else None
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spectral-mode", choices=tuple(MODE_TO_VARIANT), default=DEFAULT_SPECTRAL)
    args = parser.parse_args()
    rows = summarize(args.output, args.spectral_mode)
    target = args.output / MODE_TO_VARIANT[args.spectral_mode] / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
