#!/usr/bin/env python3
"""Run one phase of the registered, frozen-policy historical-target pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_target_ab_data import audit

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'logs/exploration_1v1'
PARENT = 'checkpoints/endgame_pilot/sweep_v1/shell_155'
HISTORY = [f'checkpoints/mlp-256/selfplay10/checkpoint_step_{step}'
           for step in (400000, 425000, 450000, 475000, 500000)]
DATA = 'logs/exploration_1v1/target_ab_data'
OUTPUT = 'checkpoints/exploration_1v1/target_ab'
BINARY = 'build/src/tools/target_ab_1v1'


def digest(path):
    with (ROOT / path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(name, args):
    command = LOG / f'{name}.command.json'
    if command.exists():
        raise RuntimeError(f'already launched; inspect existing process/artifacts first: {name}')
    command.write_text(json.dumps(args, indent=2) + '\n')
    print(f'Starting {name}', flush=True)
    with (LOG / f'{name}.log').open('w') as f:
        subprocess.run(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f'Completed {name}', flush=True)


def generate(data, games, workers, seed, verify):
    cmd = [BINARY, '--mode', 'generate', '--parent', PARENT, '--data', data,
           '--games', str(games), '--workers', str(workers), '--seed', str(seed),
           '--verify-reference', str(verify)]
    for path in HISTORY:
        cmd.extend(['--history', path])
    return cmd


def train(data, output, steps, batch, device):
    return [BINARY, '--mode', 'train', '--parent', PARENT, '--data', data,
            '--out', output, '--steps', str(steps), '--batch', str(batch),
            '--lr', '0.00001', '--batch-seed', '1820000000', '--device', device]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', required=True, choices=['smoke', 'collect', 'train', 'screen'])
    args = p.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    # Freeze model and executable identities before any data or training.
    identities = {path: digest(path) for path in
                  [f'{s}.model' for s in [PARENT] + HISTORY] + [BINARY]}
    lock = LOG / 'target_ab_artifact_lock.json'
    if lock.exists():
        assert json.loads(lock.read_text()) == identities, 'pilot artifacts changed'
    else:
        lock.write_text(json.dumps(identities, indent=2) + '\n')
    if args.phase == 'smoke':
        reports = []
        for workers in (3, 1):
            data = f'logs/exploration_1v1/target_ab_smoke_w{workers}'
            run(f'target_ab_smoke_w{workers}', generate(data, 50, workers, 1800000000, 50))
            report = audit(ROOT / data)
            (ROOT / data / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
            reports.append(report)
        for file in ('states.f32', 'targets.f64', 'margins.i32', 'audits.json'):
            assert reports[0]['file_sha256'][file] == reports[1]['file_sha256'][file], file
        run('target_ab_smoke_train', train('logs/exploration_1v1/target_ab_smoke_w3',
                                         'checkpoints/exploration_1v1/target_ab_smoke', 2, 32, 'cpu'))
        (LOG / 'target_ab_smoke_passed.json').write_text(json.dumps(
            {'complete': True, 'reports': reports}, indent=2) + '\n')
    elif args.phase == 'collect':
        assert json.loads((LOG / 'target_ab_smoke_passed.json').read_text())['complete']
        run('target_ab_collect', generate(DATA, 8000, 12, 1810000000, 16))
        report = audit(ROOT / DATA)
        (ROOT / DATA / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2), flush=True)
    elif args.phase == 'train':
        # Re-hash retained inputs before GPU work; do not trust a stale audit flag.
        assert audit(ROOT / DATA) == json.loads((ROOT / DATA / 'audit.json').read_text())
        run('target_ab_train', train(DATA, OUTPUT, 1000, 4096, 'cuda'))
        hashes = {f'{OUTPUT}/{arm}_{step}.model': digest(f'{OUTPUT}/{arm}_{step}.model')
                  for arm in ('tdlambda', 'mc_historical') for step in (250, 1000)}
        (LOG / 'target_ab_candidate_hashes.json').write_text(json.dumps(hashes, indent=2) + '\n')
    else:
        assert json.loads((ROOT / OUTPUT / 'complete.json').read_text())['complete']
        hashes = json.loads((LOG / 'target_ab_candidate_hashes.json').read_text())
        assert all(digest(path) == expected for path, expected in hashes.items())
        cases = [('tdlambda', 250, 1840000000), ('tdlambda', 1000, 1850000000),
                 ('mc_historical', 250, 1860000000), ('mc_historical', 1000, 1870000000)]
        for arm, step, seed in cases:
            name = f'target_ab_screen_{arm}_{step}'
            output = f'logs/exploration_1v1/{name}.json'
            run(name, ['build/src/tools/policy_match_1v1', '--a', f'{OUTPUT}/{arm}_{step}',
                       '--b', PARENT, '--games', '8192', '--workers', '12', '--cohort', '1',
                       '--device', 'cpu', '--seed', str(seed), '--out', output])
            with (LOG / f'{name}.analysis.json').open('w') as f:
                subprocess.run(['python3', 'tools/analyze_policy_match.py', output],
                               cwd=ROOT, stdout=f, check=True)
            r = json.loads((LOG / f'{name}.analysis.json').read_text())
            print(f"{arm} {step}: score {r['score']:.6f}, 95% CI {r['ci95']}", flush=True)


if __name__ == '__main__':
    main()
