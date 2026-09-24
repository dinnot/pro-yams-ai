#!/usr/bin/env python3
"""Independently audit a policy_match_1v1 result from its per-game records."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist


def summarize(margins):
    scores = [1.0 if m > 0 else 0.0 if m < 0 else 0.5 for m in margins]
    n = len(scores)
    if n < 2:
        raise ValueError("need at least two games")
    mean = sum(scores) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in scores) / (n - 1) / n)
    result = {"games": n, "wins": sum(m > 0 for m in margins),
              "losses": sum(m < 0 for m in margins), "draws": sum(m == 0 for m in margins),
              "score": mean, "avg_margin": sum(margins) / n}
    for confidence in (0.95, 0.99):
        z = NormalDist().inv_cdf((1 + confidence) / 2)
        interval = [max(0.0, mean - z * se), min(1.0, mean + z * se)]
        label = str(round(confidence * 100))
        result["ci" + label] = interval
        result["elo_ci" + label] = [400 * math.log10(p / (1-p)) if 0 < p < 1 else None
                                       for p in interval]
    result["elo"] = 400 * math.log10(mean / (1-mean)) if 0 < mean < 1 else None
    result["positive_at_99_percent"] = result["ci99"][0] > 0.5
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--lock", type=Path,
                        help="also verify the predeclared confirmation settings and artifact hashes")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if report.get("complete") is not True:
        raise ValueError("match is incomplete")
    csv_path = Path(str(args.report) + ".games.csv")
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != report["games"] or report["games"] % 2:
        raise ValueError("game count mismatch or unbalanced seats")
    if report["seed_end_exclusive"] != report["seed_start"] + len(rows):
        raise ValueError("seed interval mismatch")
    margins, seats = [], [[], []]
    for i, row in enumerate(rows):
        if (int(row["game"]) != i or int(row["seed"]) != report["seed_start"]+i
                or int(row["a_seat"]) != i % 2):
            raise ValueError(f"seed, seat or index mismatch at game {i}")
        margin = int(row["margin_a"])
        margins.append(margin)
        seats[i % 2].append(margin)
    summary = summarize(margins)
    for key, field in [("wins", "wins_a"), ("losses", "wins_b"), ("draws", "draws")]:
        if summary[key] != report[field]:
            raise ValueError(f"aggregate mismatch: {field}")
    if abs(summary["score"] - report["score_a"]) > 1e-12:
        raise ValueError("score mismatch")
    if abs(summary["avg_margin"] - report["avg_margin_a"]) > 1e-8:
        raise ValueError("margin mismatch")
    summary.update({"report": str(args.report), "a": report["a"], "b": report["b"],
                    "seat0": summarize(seats[0]), "seat1": summarize(seats[1]),
                    "seed_start": report["seed_start"],
                    "seed_end_exclusive": report["seed_end_exclusive"],
                    "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                    "report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
                    "interval_method": "normal approximation using empirical game-score variance",
                    "selection_caveat": "Significance is confirmatory only for a preselected candidate and fresh fixed sample."})
    if args.lock is not None:
        lock = json.loads(args.lock.read_text())
        expected = {"a": [lock["candidate"]], "b": [lock["baseline"]],
                    "games": lock["confirmation_games"],
                    "seed_start": lock["confirmation_seed_start"],
                    "device": lock["device"], "workers": lock["workers"],
                    "cohort": lock["cohort"], "lucky_yams": True, "dp_mode": "real"}
        for key, value in expected.items():
            if report[key] != value:
                raise ValueError(f"confirmation differs from lock: {key}")
        root = Path(__file__).resolve().parents[1]
        artifacts = [(lock["candidate"] + ".model", lock["candidate_sha256"]),
                     (lock["baseline"] + ".model", lock["baseline_sha256"]),
                     ("build/src/tools/policy_match_1v1", lock["binary_sha256"])]
        for path, expected_hash in artifacts:
            actual = hashlib.sha256((root / path).read_bytes()).hexdigest()
            if actual != expected_hash:
                raise ValueError(f"artifact changed since confirmation lock: {path}")
        summary["confirmation_lock_sha256"] = hashlib.sha256(args.lock.read_bytes()).hexdigest()
        summary["confirmation_lock_verified"] = True
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
