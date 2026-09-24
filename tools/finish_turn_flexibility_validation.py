#!/usr/bin/env python3
"""Run the frozen V5 GPU identity, standard training and resume validation."""
import json
from pathlib import Path
from evaluate_long_trace_selfplay import digest, read, write_once, verify_files
from run_margin_outcome_cycle import run_logged, refresh

LOG=Path('logs/exploration_1v1')
def main():
    path=LOG/'turn_flexibility_validation_plan.json';plan=read(path)
    verify_files(plan['file_sha256'])
    assert (LOG/'counterfactual_cycle.complete.json').exists()
    run_logged(plan['identity_command'],'turn_flexibility_initial_identity')
    identity=read(LOG/'turn_flexibility_initial_identity.json')
    assert digest(LOG/'turn_flexibility_initial_identity.json.games.csv')==plan['identity_csv_sha256']
    assert identity['games']==512 and identity['device']=='cuda' and identity['verified_reference_games']==32
    print('Initial CUDA playing identity passed.',flush=True)
    for name,command in plan['smokes']:
        run_logged(command,name)
        audit=['python3','tools/audit_turn_flexibility_smoke.py']
        if 'resume' in name:audit.append('--resume')
        run_logged(audit,name+'_audit')
    verify_files(plan['file_sha256'])
    write_once(LOG/'turn_flexibility_validation_cycle.complete.json',dict(
        plan_sha256=digest(path),identity_csv_sha256=plan['identity_csv_sha256'],
        smoke=read(LOG/'turn_flexibility_smoke_audit.json'),
        resume=read(LOG/'turn_flexibility_resume_smoke_audit.json'),
        scope='GPU integration and resume checks only; no V5 strength result or full training run.'))
    refresh();print('V5 GPU validation complete.',flush=True)
if __name__=='__main__':main()
