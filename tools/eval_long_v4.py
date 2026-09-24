"""Paired-seed, turn-coupled match of a candidate against frozen Sweep-v1.

Usage: python3 tools/eval_long_v4.py NAME CANDIDATE_STEM GAMES SEED [BASELINE_STEM]
Writes logs/exploration_1v1/long_v4/eval_NAME.json and prints score with 95%/99% intervals.
Refuses to overwrite an existing report, so every seed block is used once.
"""
import json
import subprocess
import sys
from pathlib import Path

BIN = 'build-long-v4/src/tools/policy_match_paired_1v1'
BASELINE = 'checkpoints/endgame_pilot/sweep_v1/shell_155'
OUT = Path('logs/exploration_1v1/long_v4')


def main():
    name, candidate, games, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    baseline = sys.argv[5] if len(sys.argv) > 5 else BASELINE
    report = OUT / f'eval_{name}.json'
    if report.exists():
        raise SystemExit(f'refusing to overwrite {report}')
    command = [BIN, '--a', candidate, '--b', baseline, '--games', str(games), '--seed', str(seed),
               '--device', 'cuda', '--workers', '12', '--cohort', '16', '--verify-reference', '16',
               '--turn-coupling', '1', '--out', str(report)]
    with (OUT / f'eval_{name}.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    d = json.loads(report.read_text())
    if d['reference_margin_mismatches']:
        print('WARNING: reference margin mismatches:', d['reference_margin_mismatches'])
    score = d['score_a']
    se = (d['ci95'][1] - d['ci95'][0]) / (2 * 1.959964)
    summary = {'name': name, 'candidate': candidate, 'baseline': baseline, 'games': games, 'seed': seed, 'score': score,
               'se': se, 'ci95': [score - 1.959964 * se, score + 1.959964 * se],
               'ci99': [score - 2.575829 * se, score + 2.575829 * se],
               'wins': d['wins_a'], 'losses': d['wins_b'], 'draws': d['draws'],
               'elapsed_seconds': d['elapsed_seconds']}
    (OUT / f'eval_{name}.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f"{name}: {100*score:.3f}%  95% [{100*summary['ci95'][0]:.2f}, {100*summary['ci95'][1]:.2f}]"
          f"  99% [{100*summary['ci99'][0]:.2f}, {100*summary['ci99'][1]:.2f}]  ({games} games,"
          f" {d['elapsed_seconds']:.0f}s)")


if __name__ == '__main__':
    main()
