#!/usr/bin/env python3
"""Run the final result audit after the existing strength driver has completed."""
import os
from pathlib import Path
import time
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once
from run_margin_outcome_cycle import run_logged, refresh

LOG = Path('logs/exploration_1v1')


def main():
    plan_path = LOG/'broad_pairs_completion_audit_plan.json'
    plan = read(plan_path)
    verify_files(plan['file_sha256'])
    write_once(LOG/'broad_pairs_completion_audit_driver.json',dict(pid=os.getpid(),plan_sha256=digest(plan_path)))
    while True:
        try:
            args = [x.decode() for x in Path(f"/proc/{plan['dependency_pid']}/cmdline").read_bytes().split(b'\0') if x]
        except (FileNotFoundError,ProcessLookupError):
            args = []
        if args != plan['dependency_command']:
            break
        time.sleep(30)
    if not (LOG/'broad_pairs_cycle.complete.json').exists():
        write_once(LOG/'broad_pairs_completion_audit.stopped.json',dict(
            reason='Dependency became terminal/missing without a completed cycle. No experiment restarted.'))
        return
    verify_files(plan['file_sha256'])
    run_logged(['python3','tools/audit_broad_pairs_completion.py'],'broad_pairs_completion_audit')
    verify_files(plan['file_sha256'])
    refresh()


if __name__ == '__main__':
    main()
