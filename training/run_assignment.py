"""Run a paper scenario for one spectral model, with strict result reuse."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from run_identity import DEFAULT_SPECTRAL, MODE_TO_VARIANT, PAPER_SEEDS, REPEATED, SCENARIOS, resolve_run

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=SCENARIOS)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--spectral-mode", choices=tuple(MODE_TO_VARIANT), default=DEFAULT_SPECTRAL)
    parser.add_argument("--seed", action="append", type=int, choices=PAPER_SEEDS,
                        help="Override the paper seed list; this option may repeat")
    parser.add_argument("--plan", action="store_true", help="Print commands and output paths without training")
    args = parser.parse_args()
    seeds = args.seed or (PAPER_SEEDS if args.task in REPEATED else (42,))

    for seed in dict.fromkeys(seeds):
        run = resolve_run(args.task, seed, args.spectral_mode)
        result = run.folder(args.output) / "result.json"
        command = [sys.executable, str(ROOT / "run_task.py"),
                   "--scenario", args.task, "--seed", str(seed),
                   "--spectral-mode", run.spectral_mode, "--data", args.data, "--output", args.output]
        if args.plan:
            print(json.dumps({"output": str(result), "command": command}))
        elif result.is_file():
            run.completed(result)
            print(f"SKIP completed {run.variant}/{run.scenario} seed {seed}: {result}", flush=True)
        else:
            print(f"RUN {run.variant}/{run.scenario} seed {seed}", flush=True)
            subprocess.run(command, check=True)
            if not result.is_file():
                raise RuntimeError(f"No completed result at {result}; check run status before retrying")
            run.completed(result)
    if not args.plan:
        subprocess.run([sys.executable, str(ROOT / "summarize.py"), "--output", args.output,
                        "--spectral-mode", args.spectral_mode], check=True)


if __name__ == "__main__":
    main()
