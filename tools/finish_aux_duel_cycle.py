#!/usr/bin/env python3
"""Wait for the specific live standard training process, then run fixed evals."""
import csv
import json
import subprocess
import time
from pathlib import Path

from evaluate_aux_duel_selfplay import digest, read, verify_files, write_once

LOG = Path('logs/exploration_1v1')


def main():
    plan = read(LOG / 'aux_duel_selfplay_plan.json')
    execution = read(LOG / 'aux_duel_selfplay_execution_lock.json')
    protocol = read(LOG / 'aux_duel_evaluation_protocol.json')
    verify_files(plan['file_sha256'])
    verify_files(execution['file_sha256'])
    if digest('tools/evaluate_aux_duel_selfplay.py') != protocol['script_sha256']:
        raise ValueError('evaluation script differs from registered protocol')
    pid = int((LOG / 'aux_duel_selfplay_train.pid').read_text())
    command_file = Path(f'/proc/{pid}/cmdline')
    expected = execution['command']
    if not command_file.exists():
        raise ValueError('training process is already missing; inspect state before starting watcher')
    actual = command_file.read_bytes().split(b'\0')
    if [x.decode() for x in actual if x] != expected:
        raise ValueError('PID does not identify the expected training command')
    write_once(LOG / 'aux_duel_cycle.lock.json', {
        'training_pid': pid, 'command': expected,
        'plan_sha256': digest(LOG / 'aux_duel_selfplay_plan.json'),
        'driver_sha256': digest(__file__),
        'sequence': 'wait for existing training to finish; screen 2000; screen 10000; conditional confirmation'})
    print('Watching verified training PID', pid, flush=True)
    while command_file.exists():
        try:
            actual = [x.decode() for x in command_file.read_bytes().split(b'\0') if x]
        except FileNotFoundError:
            break
        if not actual:  # Exited/zombie: require completion artifacts below.
            break
        if actual != expected:
            raise ValueError('training PID was reused; refusing to infer completion')
        time.sleep(5)
    with (LOG / 'aux_duel_selfplay_v1/training_log.csv').open() as f:
        completed = max(int(row['step']) for row in csv.DictReader(f))
    if completed != plan['steps'] or 'Training complete.' not in (
            LOG / 'aux_duel_selfplay_train.log').read_text():
        raise ValueError('training process stopped without completing the registered run')
    print('Training completed; running serial evaluations.', flush=True)
    for step in plan['checkpoints_to_screen']:
        with (LOG / f'aux_duel_step_{step}_audit.log').open('x') as f:
            subprocess.run(['python3', 'tools/audit_aux_duel_checkpoint.py', '--checkpoint',
                            f'checkpoints/exploration_1v1/aux_duel_selfplay_v1/checkpoint_step_{step}',
                            '--step', str(step), '--out', str(LOG / f'aux_duel_step_{step}_audit.json')],
                           stdout=f, stderr=subprocess.STDOUT, check=True)
        with (LOG / f'aux_duel_screen_step_{step}.driver.log').open('x') as f:
            subprocess.run(['python3', 'tools/evaluate_aux_duel_selfplay.py', '--phase',
                            'screen', '--step', str(step)], stdout=f, stderr=subprocess.STDOUT, check=True)
        print('Completed screen', step, flush=True)
    with (LOG / 'aux_duel_confirmation.driver.log').open('x') as f:
        subprocess.run(['python3', 'tools/evaluate_aux_duel_selfplay.py', '--phase', 'confirm'],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    selected = read(LOG / 'aux_duel_selected_candidate.json')
    write_once(LOG / 'aux_duel_cycle.complete.json', {
        'training_steps': completed, 'selected': selected,
        'confirmation_ran': selected['confirmation_gate_passed']})
    print('Auxiliary terminal column experiment completed; inspect audited match results for strength.', flush=True)


if __name__ == '__main__':
    main()
