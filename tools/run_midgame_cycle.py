#!/usr/bin/env python3
"""Run the registered outcome-grounded midgame training cycle and fresh screens."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'logs/exploration_1v1'
PARENT = 'checkpoints/endgame_pilot/sweep_v1/shell_155'
DATA = 'logs/exploration_1v1/midgame_training_labels.json'
ANCHORS = 'logs/exploration_1v1/target_ab_data'
OUTPUT = 'checkpoints/exploration_1v1/midgame_branch_v1'
TRAINER = 'build/src/tools/train_midgame_branches_1v1'
MATCH = 'build/src/tools/policy_match_1v1'


def digest(path):
    with (ROOT / path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_new(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def run(name, command):
    write_new(LOG / f'{name}.command.json', command)
    print(f'Starting {name}', flush=True)
    with (LOG / f'{name}.log').open('x') as f:
        subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f'Completed {name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['train', 'screen'], required=True)
    args = parser.parse_args()
    if args.phase == 'train':
        # Audit the raw continuations and their original collection lock first.
        audit = subprocess.check_output([
            'python3', 'tools/audit_branch_rollouts.py', DATA, '--lock',
            'logs/exploration_1v1/midgame_training_labels_lock.json'], cwd=ROOT, text=True)
        write_new(LOG / 'midgame_training_labels.analysis.json', json.loads(audit))
        files = [PARENT + '.model', DATA, DATA + '.afterstates.f32', DATA + '.samples.csv',
                 ANCHORS + '/manifest.json', ANCHORS + '/states.f32', TRAINER, MATCH,
                 'src/tools/train_midgame_branches_1v1.cc', 'tools/run_midgame_cycle.py']
        hashes = {path: digest(path) for path in files}
        # Ordinary positions were independently audited during the earlier pilot.
        old_audit = json.loads((ROOT / ANCHORS / 'audit.json').read_text())
        if hashes[ANCHORS + '/states.f32'] != old_audit['file_sha256']['states.f32']:
            raise ValueError('ordinary positions changed since their audit')
        command = [TRAINER, '--branch-report', DATA, '--anchor-data', ANCHORS,
                   '--parent', PARENT, '--out', OUTPUT, '--device', 'cuda',
                   '--steps', '2000', '--roots-per-batch', '64', '--anchor-batch', '4096',
                   '--lr', '0.00001', '--seed', '2320000000']
        write_new(LOG / 'midgame_training_artifact_lock.json', {
            'file_sha256': hashes, 'command': command,
            'screens': [{'step': 500, 'games': 16384, 'seed': 2410000000},
                        {'step': 2000, 'games': 16384, 'seed': 2420000000}]})
        run('midgame_branch_v1_train', command)
        write_new(LOG / 'midgame_branch_v1_candidate_hashes.json', {
            f'{OUTPUT}/checkpoint_step_{step}.model': digest(f'{OUTPUT}/checkpoint_step_{step}.model')
            for step in (500, 2000)})
    else:
        if not json.loads((ROOT / OUTPUT / 'complete.json').read_text())['complete']:
            raise ValueError('training incomplete')
        lock = json.loads((LOG / 'midgame_training_artifact_lock.json').read_text())
        candidates = json.loads((LOG / 'midgame_branch_v1_candidate_hashes.json').read_text())
        for path, expected in {**candidates, **{p: lock['file_sha256'][p]
                                              for p in (PARENT + '.model', MATCH)}}.items():
            if digest(path) != expected:
                raise ValueError(f'artifact changed: {path}')
        for case in lock['screens']:
            step = case['step']
            name = f'midgame_branch_v1_screen_{step}'
            report = f'logs/exploration_1v1/{name}.json'
            run(name, [MATCH, '--a', f'{OUTPUT}/checkpoint_step_{step}', '--b', PARENT,
                       '--games', str(case['games']), '--seed', str(case['seed']),
                       '--workers', '12', '--cohort', '1', '--device', 'cpu', '--out', report])
            audit = json.loads(subprocess.check_output([
                'python3', 'tools/analyze_policy_match.py', report], cwd=ROOT, text=True))
            write_new(LOG / f'{name}.analysis.json', audit)
            print(f"Step {step}: score {audit['score']:.6f}, 95% CI {audit['ci95']}", flush=True)


if __name__ == '__main__':
    main()
