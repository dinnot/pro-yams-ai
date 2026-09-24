#!/usr/bin/env python3
"""Run the predeclared cheap 1v1 screen; each result retains its game seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs/exploration_1v1"
BASE = "checkpoints/mlp-256/selfplay10/checkpoint_step_200000"
CANDIDATES = [
    ("soup_sweeps12", "checkpoints/exploration_1v1/soup_sweeps12", 910_000_000),
    ("soup_recent", "checkpoints/exploration_1v1/soup_recent", 920_000_000),
    ("sweep_v2s3", "checkpoints/endgame_pilot/sweep_v2_s3/shell_155", 930_000_000),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cohort", type=int, default=16)
    args = parser.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    expected_hashes = json.loads((LOGS / "checkpoint_hashes.json").read_text())
    for path, expected in expected_hashes.items():
        actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"checkpoint changed since experiment registration: {path}")
    for name, path, seed in CANDIDATES:
        output = LOGS / f"screen_{name}.json"
        if output.exists():
            old = json.loads(output.read_text())
            if (old.get("complete") is True and old["games"] == 8192
                    and old["a"] == [path] and old["b"] == [BASE]
                    and old["seed_start"] == seed and old["device"] == args.device
                    and old["cohort"] == args.cohort and old["workers"] == args.workers):
                print(f"Already completed {name}", flush=True)
                continue
            raise RuntimeError(f"existing incompatible result: {output}")
        cmd = [str(ROOT / "build/src/tools/policy_match_1v1"),
               "--a", path, "--b", BASE, "--games", "8192", "--seed", str(seed),
               "--device", args.device, "--workers", str(args.workers),
               "--cohort", str(args.cohort), "--out", str(output)]
        (LOGS / f"screen_{name}.command.json").write_text(json.dumps(cmd, indent=2)+"\n")
        print(f"Starting {name}, seeds [{seed}, {seed+8192})", flush=True)
        with (LOGS / f"screen_{name}.log").open("w") as log:
            subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(output.read_text())
        print(f"Completed {name}: score={result['score_a']:.6f}, "
              f"95% CI={result['ci95']}, seconds={result['elapsed_seconds']:.1f}", flush=True)
    print("Screen complete. Lock the candidate before launching independent confirmation.", flush=True)


if __name__ == "__main__":
    main()
