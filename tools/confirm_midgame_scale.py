#!/usr/bin/env python3
"""Run the predeclared independent CPU confirmation after a positive screen."""
import hashlib
import json
from pathlib import Path
import subprocess

LOG = Path('logs/exploration_1v1')
MATCH = 'build/src/tools/policy_match_1v1'


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2); f.write('\n')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    candidate = read(LOG / 'midgame_scale_candidate.json')
    plan_path = LOG / 'midgame_scale_training_plan.json'
    frozen = read(LOG / 'midgame_scale_pipeline_tools.json')
    for path, expected in frozen.items():
        if digest(path) != expected:
            raise ValueError('frozen pipeline artifact changed: '+path)
    plan = read(plan_path)
    screen_path = LOG / 'midgame_scale_screen.json'
    screen = read(screen_path)
    for key, value in {'a': [candidate['candidate']], 'b': [candidate['baseline']],
                       'games': plan['screen']['games'], 'seed_start': plan['screen']['seed'],
                       'device': 'cuda', 'workers': 12, 'cohort': 16,
                       'lucky_yams': True, 'dp_mode': 'real'}.items():
        if screen[key] != value:
            raise ValueError('screen protocol mismatch: '+key)
    analysis = json.loads(subprocess.check_output([
        'python3', 'tools/analyze_policy_match.py', str(screen_path)], text=True))
    if analysis['ci95'][0] <= .5:
        print('Registered confirmation gate not met; no confirmation run.')
        return
    for path, h in [(candidate['candidate']+'.model', candidate['candidate_sha256']),
                    (candidate['baseline']+'.model', candidate['baseline_sha256']),
                    (MATCH, candidate['binary_sha256'])]:
        if digest(path) != h:
            raise ValueError('candidate or evaluator changed: '+path)
    confirm = plan['confirmation']
    lock = {k: candidate[k] for k in ('candidate', 'baseline', 'candidate_sha256',
                                      'baseline_sha256', 'binary_sha256')}
    lock.update({'confirmation_games': confirm['games'], 'confirmation_seed_start': confirm['seed'],
                 'device': confirm['device'], 'workers': confirm['workers'], 'cohort': confirm['cohort'],
                 'success': confirm['success'], 'screen_report_sha256': digest(screen_path),
                 'plan_sha256': digest(plan_path)})
    lock_path = LOG / 'midgame_scale_confirmation_lock.json'
    output = LOG / 'midgame_scale_confirmation.json'
    write_new(lock_path, lock)
    command = [MATCH, '--a', lock['candidate'], '--b', lock['baseline'], '--games', str(confirm['games']),
               '--seed', str(confirm['seed']), '--device', confirm['device'],
               '--workers', str(confirm['workers']), '--cohort', str(confirm['cohort']), '--out', str(output)]
    write_new(LOG / 'midgame_scale_confirmation.command.json', command)
    with (LOG / 'midgame_scale_confirmation.log').open('x') as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
    result = json.loads(subprocess.check_output([
        'python3', 'tools/analyze_policy_match.py', str(output), '--lock', str(lock_path)], text=True))
    write_new(LOG / 'midgame_scale_confirmation.analysis.json', result)
    print('Confirmed improvement:', result['ci99'][0] > .5, 'score:', result['score'], '99% CI:', result['ci99'])


if __name__ == '__main__':
    main()
