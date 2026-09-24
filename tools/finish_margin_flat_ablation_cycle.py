#!/usr/bin/env python3
"""Wait for the matched outcome cycle, then evaluate one frozen head ablation."""
from pathlib import Path
import os
import time
import traceback
from run_margin_outcome_cycle import evaluate, refresh
from evaluate_long_trace_selfplay import read, digest, write_once, verify_files

LOG=Path('logs/exploration_1v1')


def main():
    plan_path=LOG/'margin_flat_ablation_plan.json'
    plan=read(plan_path)
    verify_files(plan['file_sha256'])
    cmdline=Path(f"/proc/{plan['wait_for_pid']}/cmdline")
    def command():
        try:
            return [x.decode() for x in cmdline.read_bytes().split(b'\0') if x]
        except FileNotFoundError:
            return None
    if command()!=plan['wait_for_command']:
        raise ValueError('registered preceding driver is not verified live')
    write_once(LOG/'margin_flat_ablation_cycle.lock.json',dict(pid=os.getpid(),
        plan_sha256=digest(plan_path),driver_sha256=digest(__file__)))
    print('Waiting for verified matched-outcome driver',plan['wait_for_pid'],flush=True)
    while True:
        actual=command()
        if not actual:
            break
        if actual!=plan['wait_for_command']:
            raise ValueError('preceding PID reused; refusing to infer completion')
        time.sleep(5)
    prior_path=LOG/'margin_outcome_cycle.complete.json'
    if not prior_path.exists():
        raise ValueError('preceding experiment did not finish normally; no ablation started')
    prior=read(prior_path)
    if prior['confirmed_improvement']:
        write_once(LOG/'margin_flat_ablation_cycle.complete.json',
            {'skipped':'Preceding experiment already confirmed an improvement; no further GPU work started.'})
        refresh()
        return
    verify_files(plan['file_sha256'])
    result=evaluate(plan,'margin_flat_ablation_screen',plan['candidate'],plan['screen_games'],plan['screen_seed'])
    passed=result['ci95'][0]>.5
    write_once(LOG/'margin_flat_ablation_selected_candidate.json',dict(candidate=plan['candidate'],
        screen_score=result['score'],screen_ci95=result['ci95'],confirmation_gate_passed=passed))
    confirmation=None
    if passed:
        confirmation=evaluate(plan,'margin_flat_ablation_confirmation',plan['candidate'],
            plan['confirmation_games'],plan['confirmation_seed'])
    verify_files(plan['file_sha256'])
    write_once(LOG/'margin_flat_ablation_cycle.complete.json',dict(screen=result,
        confirmation_ran=passed,confirmed_improvement=bool(confirmation and confirmation['ci99'][0]>.5)))
    refresh()
    print('Completed frozen distribution-head ablation.',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        with (LOG/'margin_flat_ablation_cycle.failure.txt').open('a') as f:
            traceback.print_exc(file=f)
        refresh()
        raise
