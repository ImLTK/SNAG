"""Run one assigned scenario, including all three required Random seeds."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ASSIGNMENTS = {
    "random": (42, 2025, 2026),
    "e_to_w": (42,),
    "w_to_e": (42,),
    "colorado": (42,),
    "climate": (42,),
    "climate_hard": (42,),
    "forest": (42,),
    "forest_hard": (42,),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=ASSIGNMENTS)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    for seed in ASSIGNMENTS[args.task]:
        result_path = output / args.task / f"seed_{seed}" / "result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if (result.get("scenario") != args.task or result.get("seed") != seed
                    or not isinstance(result.get("west_all_metrics"), dict)):
                raise ValueError(f"Result identity mismatch: {result_path}")
            print(f"SKIP completed {args.task} seed {seed}: {result_path}", flush=True)
        else:
            print(f"RUN {args.task} seed {seed}", flush=True)
            subprocess.run([
                sys.executable, str(ROOT / "run_task.py"),
                "--scenario", args.task, "--seed", str(seed),
                "--data", args.data, "--output", args.output,
            ], check=True)
        subprocess.run([
            sys.executable, str(ROOT / "summarize.py"),
            "--output", args.output,
        ], check=True)


if __name__ == "__main__":
    main()
