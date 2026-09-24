#!/usr/bin/env python3
"""Validate isolated standard-trainer changes after earlier GPU work ends."""
import os
from pathlib import Path
import shutil
import time
import traceback
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once
from run_margin_outcome_cycle import run_logged, refresh

LOG=Path('logs/exploration_1v1')


def main():
    plan_path=LOG/'fixed_opponent_gpu_validation_plan.json';plan=read(plan_path)
    verify_files(plan['file_sha256'])
    cmdline=Path(f"/proc/{plan['wait_for_pid']}/cmdline")
    def command():
        try:
            return [x.decode() for x in cmdline.read_bytes().split(b'\0') if x]
        except FileNotFoundError:
            return None
    if command()!=plan['wait_for_command']:
        raise ValueError('preceding ablation driver is not verified live')
    write_once(LOG/'fixed_opponent_validation_cycle.lock.json',dict(pid=os.getpid(),
        plan_sha256=digest(plan_path),driver_sha256=digest(__file__)))
    print('Waiting for verified ablation driver',plan['wait_for_pid'],flush=True)
    while True:
        actual=command()
        if not actual:
            break
        if actual!=plan['wait_for_command']:
            raise ValueError('preceding PID reused')
        time.sleep(5)
    prior=read(LOG/'margin_flat_ablation_cycle.complete.json')
    main_result=read(LOG/'margin_outcome_cycle.complete.json')
    if prior.get('confirmed_improvement') or main_result.get('confirmed_improvement'):
        write_once(LOG/'fixed_opponent_validation_cycle.complete.json',
            {'skipped':'A preceding experiment already independently confirmed an improvement.'})
        refresh();return
    verify_files(plan['file_sha256'])
    for entry in plan['checks']:
        if entry['name']=='fixed_opponent_smoke':
            directory=Path('checkpoints/exploration_1v1/fixed_opponent_smoke');directory.mkdir()
            shutil.copyfile(plan['incompatible_history_fixture'],directory/'checkpoint_step_0.model')
        run_logged(entry['command'],entry['name'])
        if entry['name']=='fixed_opponent_initial_identity':
            if digest(LOG/'fixed_opponent_initial_identity.json.games.csv')!=plan['expected_identity_csv_sha256']:
                raise ValueError('native GPU initial gameplay identity changed')
    verify_files(plan['file_sha256'])
    write_once(LOG/'fixed_opponent_validation_cycle.complete.json',dict(
        identity_games=512,exact_native_gameplay_identity=True,
        fixed_opponent_smoke=read(LOG/'fixed_opponent_smoke_audit.json'),
        fixed_opponent_resume=read(LOG/'fixed_opponent_resume_smoke_audit.json'),
        scope='Correctness and compatibility only. No full fixed-opponent training experiment started.'))
    refresh();print('Isolated fixed-opponent GPU validation completed.',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        with (LOG/'fixed_opponent_validation_cycle.failure.txt').open('a') as f:
            traceback.print_exc(file=f)
        refresh();raise
