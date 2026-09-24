#!/usr/bin/env python3
"""Evaluate fixed checkpoints produced by the standard self-play structured column/duel residual experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

LOG = Path('logs/exploration_1v1')
OUTPUT = Path('checkpoints/exploration_1v1/column_residual_selfplay_v1')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_once(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError('existing artifact differs: '+str(path))
        return
    with path.open('x') as f:
        json.dump(data, f, indent=2); f.write('\n')


def verify_files(hashes):
    for path, expected in hashes.items():
        if digest(path) != expected:
            raise ValueError('locked artifact changed: '+path)


def evaluate(name, candidate, games, seed, device, workers, cohort, execution):
    report_path = LOG / (name+'.json')
    lock_path = LOG / (name+'.lock.json')
    lock = {'candidate': candidate, 'baseline': execution['baseline'], 'games': games,
            'seed_start': seed, 'device': device, 'workers': workers, 'cohort': cohort,
            'verify_reference': 32, 'evaluator': execution['evaluator'],
            'file_sha256': {path: digest(path) for path in
                [candidate+'.model', execution['baseline']+'.model', execution['evaluator'],
                 'tools/analyze_policy_match.py', 'tools/evaluate_column_residual_selfplay.py',
                 str(LOG / 'column_residual_evaluation_protocol.json')]}}
    write_once(lock_path, lock)
    verify_files(lock['file_sha256'])
    if not report_path.exists():
        command = [lock['evaluator'], '--a', candidate, '--b', lock['baseline'],
                   '--games', str(games), '--seed', str(seed), '--device', device,
                   '--workers', str(workers), '--cohort', str(cohort),
                   '--verify-reference', '32', '--out', str(report_path)]
        write_once(LOG / (name+'.command.json'), command)
        with (LOG / (name+'.log')).open('x') as f:
            subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
    verify_files(lock['file_sha256'])
    report = read(report_path)
    expected = {'a': [candidate], 'b': [lock['baseline']], 'games': games,
                'seed_start': seed, 'device': device, 'workers': workers, 'cohort': cohort,
                'lucky_yams': True, 'dp_mode': 'real', 'verified_reference_games': 32}
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError('match protocol differs: '+key)
    result = json.loads(subprocess.check_output(
        ['python3', 'tools/analyze_policy_match.py', str(report_path)], text=True))
    result['evaluation_lock_sha256'] = digest(lock_path)
    write_once(LOG / (name+'.analysis.json'), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=['screen', 'confirm'])
    parser.add_argument('--step', type=int)
    args = parser.parse_args()
    plan = read(LOG / 'column_residual_selfplay_plan.json')
    execution = read(LOG / 'column_residual_selfplay_execution_lock.json')
    verify_files(plan['file_sha256'])
    verify_files(execution['file_sha256'])
    protocol = read(LOG / 'column_residual_evaluation_protocol.json')
    if digest(__file__) != protocol['script_sha256']:
        raise ValueError('evaluation driver changed')
    execution['baseline'] = plan['parent']
    steps = plan['checkpoints_to_screen']
    with (LOG / 'column_residual_selfplay_v1/training_log.csv').open() as f:
        completed_step = max(int(row['step']) for row in csv.DictReader(f))
    if args.phase == 'screen':
        if args.step not in steps or completed_step < args.step:
            raise ValueError('requested checkpoint has not completed its save')
        i = steps.index(args.step)
        result = evaluate(f'column_residual_screen_step_{args.step}', str(OUTPUT / f'checkpoint_step_{args.step}'),
            plan['screen_games_each'], plan['screen_seeds'][i], execution['screen_device'],
            execution['screen_workers'], execution['screen_cohort'], execution)
        print('Screen:', args.step, 'score:', result['score'], '95% CI:', result['ci95'])
    else:
        if completed_step < plan['steps']:
            raise ValueError('registered training run has not completed all planned updates')
        results = []
        for i, step in enumerate(steps):
            if not (LOG / f'column_residual_screen_step_{step}.analysis.json').exists():
                raise ValueError('both registered screens must complete before selection')
            result = evaluate(f'column_residual_screen_step_{step}', str(OUTPUT / f'checkpoint_step_{step}'),
                plan['screen_games_each'], plan['screen_seeds'][i], execution['screen_device'],
                execution['screen_workers'], execution['screen_cohort'], execution)
            results.append((step, result))
        step, result = max(results, key=lambda pair: (pair[1]['score'], -pair[0]))
        selected = {'step': step, 'candidate': str(OUTPUT / f'checkpoint_step_{step}'),
                    'screen_score': result['score'], 'screen_ci95': result['ci95'],
                    'confirmation_gate_passed': result['ci95'][0] > .5}
        write_once(LOG / 'column_residual_selected_candidate.json', selected)
        if not selected['confirmation_gate_passed']:
            print('No screen passed the predeclared confirmation gate.')
            return
        result = evaluate('column_residual_confirmation', selected['candidate'], plan['confirmation_games'],
            plan['confirmation_seed'], execution['confirmation_device'],
            execution['confirmation_workers'], execution['confirmation_cohort'], execution)
        print('Confirmation score:', result['score'], '99% CI:', result['ci99'],
              'passed:', result['ci99'][0] > .5)


if __name__ == '__main__':
    main()
