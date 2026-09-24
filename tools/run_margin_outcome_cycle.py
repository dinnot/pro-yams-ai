#!/usr/bin/env python3
"""Execute the registered two-arm experiment serially on the local GPU."""
import csv
import json
import os
from pathlib import Path
import subprocess
import shutil
import time
import traceback
import yaml
from evaluate_long_trace_selfplay import digest, read, write_once, verify_files

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'margin_outcome_experiment_plan.json'


def refresh():
    subprocess.run(['python3', 'tools/update_exploration_report.py'], check=True,
                   stdout=subprocess.DEVNULL)


def run_logged(command, stem, pid_path=None):
    write_once(LOG/(stem+'.command.json'), command)
    with (LOG/(stem+'.log')).open('x') as f:
        process = subprocess.Popen(command, stdout=f, stderr=subprocess.STDOUT)
        if pid_path:
            with pid_path.open('x') as pf:
                pf.write(str(process.pid)+'\n')
        while process.poll() is None:
            refresh()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    refresh()


def evaluate(plan, name, candidate, games, seed):
    report_path = LOG/(name+'.json')
    command = [plan['evaluator'], '--a', candidate, '--b', plan['baseline'],
        '--games', str(games), '--seed', str(seed), '--device', 'cuda',
        '--workers', '12', '--cohort', '16', '--verify-reference', '32', '--out', str(report_path)]
    lock = {'command':command, 'file_sha256':{p:digest(p) for p in
        [candidate+'.model', plan['baseline']+'.model', plan['evaluator'], str(PLAN),
         __file__, 'tools/analyze_policy_match.py']}}
    write_once(LOG/(name+'.lock.json'), lock)
    run_logged(command, name)
    verify_files(lock['file_sha256'])
    report = read(report_path)
    expected = {'a':[candidate], 'b':[plan['baseline']], 'games':games, 'seed_start':seed,
        'device':'cuda', 'workers':12, 'cohort':16, 'lucky_yams':True, 'dp_mode':'real',
        'verified_reference_games':32}
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError('match protocol differs: '+key)
    result = json.loads(subprocess.check_output(
        ['python3', 'tools/analyze_policy_match.py', str(report_path)], text=True))
    result['evaluation_lock_sha256'] = digest(LOG/(name+'.lock.json'))
    write_once(LOG/(name+'.analysis.json'), result)
    refresh()
    print(name, 'score', result['score'], '99% CI', result['ci99'], flush=True)
    return result


def main():
    plan = read(PLAN)
    verify_files(plan['file_sha256'])
    write_once(LOG/'margin_outcome_cycle.lock.json', {'pid':os.getpid(),
        'plan_sha256':digest(PLAN), 'driver_sha256':digest(__file__)})
    results = []
    for arm in plan['arms']:
        prefix = arm['prefix']
        verify_files(plan['file_sha256'])
        print('Starting standard training:', prefix, flush=True)
        run_logged(arm['command'], prefix+'_selfplay_train', LOG/(prefix+'_selfplay_train.pid'))
        with (LOG/(prefix+'_selfplay_v1/training_log.csv')).open() as f:
            rows = list(csv.DictReader(f))
        last = max(rows, key=lambda row:int(row['step']))
        if int(last['step']) != plan['steps'] or 'Training complete.' not in (LOG/(prefix+'_selfplay_train.log')).read_text():
            raise ValueError('training did not finish normally')
        saved = yaml.safe_load((LOG/(prefix+'_selfplay_v1/config.yaml')).read_text())['training']
        assert saved['seed'] == arm['seed'] and saved['td_mode'] == arm['td_mode']
        assert saved['model']['architecture'] == arm['architecture']
        assert saved['model']['loss_function'] == arm['loss']
        for step, seed in zip(plan['checkpoints_to_screen'], arm['screen_seeds']):
            candidate = f'checkpoints/exploration_1v1/{prefix}_selfplay_v1/checkpoint_step_{step}'
            audit = ['python3', 'tools/audit_margin_outcome_checkpoint.py', '--checkpoint', candidate,
                '--initial', arm['initial'], '--step', str(step), '--out', str(LOG/f'{prefix}_step_{step}_audit.json')]
            if arm['architecture'] == 'margin_distribution':
                audit.append('--distribution')
            run_logged(audit, f'{prefix}_step_{step}_audit')
            result = evaluate(plan, f'{prefix}_screen_step_{step}', candidate, plan['screen_games_each'], seed)
            results.append({'prefix':prefix, 'step':step, 'candidate':candidate, 'result':result})
        write_once(LOG/(prefix+'_training_and_screens.complete.json'), {'training':last, 'screens_completed':True})
    # One selected candidate across both arms avoids multiple confirmation attempts.
    selected = max(results, key=lambda item:(item['result']['score'], -item['step'], item['prefix']=='outcome_mc'))
    gate = selected['result']['ci95'][0] > .5
    write_once(LOG/'margin_outcome_selected_candidate.json', {**selected, 'confirmation_gate_passed':gate})
    confirmation = None
    if gate:
        confirmation = evaluate(plan, 'margin_outcome_confirmation', selected['candidate'],
            plan['confirmation_games'], plan['confirmation_seed'])
    verify_files(plan['file_sha256'])
    complete = {'selected':selected, 'confirmation_ran':gate,
        'confirmed_improvement':bool(confirmation and confirmation['ci99'][0] > .5)}
    archive = LOG/'frozen_margin_outcome_artifacts'
    hashes = dict(plan['file_sha256'])
    for item in results:
        for suffix in ('.model', '.optimizer'):
            path = item['candidate']+suffix
            hashes[path] = digest(path)
    for path in sorted(LOG.glob('margin_outcome*.json')):
        hashes[str(path)] = digest(path)
    for source, expected in hashes.items():
        destination = archive/source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if digest(destination) != expected:
            raise ValueError('archive mismatch: '+source)
    write_once(LOG/'margin_outcome_frozen_archive.json', {'root':str(archive),
        'verified_artifacts':len(hashes), 'file_sha256':hashes})
    write_once(LOG/'margin_outcome_cycle.complete.json', complete)
    for arm in plan['arms']:
        write_once(LOG/(arm['prefix']+'_cycle.complete.json'), complete)
    refresh()
    print('Completed matched outcome experiment.', json.dumps(complete), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (LOG/'margin_outcome_cycle.failure.txt').open('a') as f:
            traceback.print_exc(file=f)
        refresh()
        raise
