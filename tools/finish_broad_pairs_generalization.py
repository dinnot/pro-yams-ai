#!/usr/bin/env python3
"""Wait for fully saved fixed checkpoints, then run the registered CPU audit."""
import json
import os
from pathlib import Path
import time
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once
from run_margin_outcome_cycle import run_logged, refresh

LOG = Path('logs/exploration_1v1')


def main():
    plan_path = LOG/'broad_pairs_generalization_plan.json'
    plan = read(plan_path)
    verify_files(plan['file_sha256'])
    driver_pid = read(LOG/'broad_pairs_cycle.lock.json')['pid']
    expected = ['python3','tools/run_broad_pairs_cycle.py']
    write_once(LOG/'broad_pairs_generalization_driver.json', dict(pid=os.getpid(),
        dependency_pid=driver_pid, dependency_command=expected,
        plan_sha256=digest(plan_path), driver_sha256=digest(__file__)))
    pending = list(plan['steps'])
    while pending:
        try:
            curve = read(Path(plan['output'])/'validation_curve.json')
        except (FileNotFoundError, json.JSONDecodeError):
            curve = []
        ready = {row['step'] for row in curve}
        for step in pending.copy():
            if step in ready:
                run_logged(['python3','tools/audit_broad_pairs_generalization.py','--step',str(step)],
                           f'broad_pairs_generalization_step_{step}')
                pending.remove(step)
        if not pending:
            break
        try:
            args = [x.decode() for x in Path(f'/proc/{driver_pid}/cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError, ProcessLookupError):
            args = []
        if args != expected:
            # Recheck saved evidence once on the next iteration only if the
            # normal completion artifact exists; it must contain every save.
            if (LOG/'broad_pairs_cycle.complete.json').exists():
                curve = read(Path(plan['output'])/'validation_curve.json')
                assert set(pending) <= {row['step'] for row in curve}
                continue
            write_once(LOG/'broad_pairs_generalization.stopped.json', dict(
                missing_steps=pending, reason='Primary driver is terminal/missing before required saves. Inspect original cycle failure; nothing restarted.'))
            return
        time.sleep(30)
    verify_files(plan['file_sha256'])
    write_once(LOG/'broad_pairs_generalization.complete.json', dict(steps=plan['steps'],
        scope='Both preregistered held-out diagnostics completed; not a strength result.'))
    refresh()


if __name__ == '__main__':
    main()
