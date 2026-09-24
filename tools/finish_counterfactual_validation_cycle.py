#!/usr/bin/env python3
"""Wait for the existing fixed-opponent cycle, then validate the isolated build."""
import json
import os
from pathlib import Path
import shutil
import time
import traceback
from evaluate_long_trace_selfplay import read,digest,write_once,verify_files
from run_margin_outcome_cycle import run_logged,refresh

ROOT=Path(__file__).resolve().parents[1]
LOG=Path('logs/exploration_1v1')
PLAN=LOG/'counterfactual_validation_plan.json'

def live(pid,expected):
    try:
        return [s.decode() for s in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if s]==expected
    except (FileNotFoundError,ProcessLookupError):return False

def main():
    plan=read(PLAN);verify_files(plan['file_sha256'])
    write_once(LOG/'counterfactual_validation_cycle.lock.json',dict(pid=os.getpid(),plan_sha256=digest(PLAN)))
    waiting=plan['wait_for']
    while live(waiting['pid'],waiting['command']):
        refresh();time.sleep(30)
    if not Path(waiting['completion']).exists():
        raise RuntimeError('Fixed-opponent driver is terminal without completion; inspect its failure before using GPU.')
    verify_files(plan['file_sha256'])
    print('Prior strength experiment complete; validating isolated counterfactual build.',flush=True)
    run_logged(plan['identity_command'],'counterfactual_initial_identity')
    identity=read(LOG/'counterfactual_initial_identity.json')
    for key,value in dict(games=512,seed_start=3190000000,device='cuda',workers=12,cohort=16,
                          lucky_yams=True,dp_mode='real',verified_reference_games=32).items():
        assert identity[key]==value,key
    assert identity['a']==['checkpoints/exploration_1v1/dp_duel_init/parent']
    assert identity['b']==['checkpoints/endgame_pilot/sweep_v1/shell_155']
    assert digest(LOG/'counterfactual_initial_identity.json.games.csv')==plan['identity_csv_sha256']
    audits=[]
    for name,command in plan['smokes']:
        run_logged(command,name)
        audit=['python3','tools/audit_counterfactual_smoke.py']
        if name=='counterfactual_resume_smoke':audit.append('--resume')
        run_logged(audit,name+'_audit')
        audits.append(read(LOG/(name+'_audit.json')))
    verify_files(plan['file_sha256'])
    archive=LOG/'frozen_counterfactual_validation';hashes=dict(plan['file_sha256'])
    for path in LOG.glob('counterfactual*.json'):hashes[str(path)]=digest(path)
    for name,_ in plan['smokes']:
        for root in (LOG/name,Path('checkpoints/exploration_1v1')/name):
            for path in root.rglob('*'):
                if path.is_file():hashes[str(path)]=digest(path)
    for name,h in hashes.items():
        source=Path(name).resolve()
        relative=(source.relative_to(ROOT) if source.is_relative_to(ROOT) else
                  Path('isolated_source')/source.relative_to(Path(plan['isolated_source'])))
        dest=archive/relative;assert dest.resolve().is_relative_to(archive.resolve())
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert digest(dest)==h
        else:shutil.copyfile(source,dest)
        assert digest(dest)==h
    write_once(LOG/'counterfactual_validation_frozen_archive.json',dict(root=str(archive),file_sha256=hashes,verified_artifacts=len(hashes)))
    write_once(LOG/'counterfactual_validation_cycle.complete.json',dict(exact_initial_gpu_identity_games=512,
        gpu_smoke=audits[0],gpu_resume=audits[1],isolated_source=plan['isolated_source'],
        scope='Integration and numeric validation only; no full counterfactual training or strength claim.'))
    refresh();print('Counterfactual integration validation complete.',flush=True)

if __name__=='__main__':
    try:main()
    except Exception:
        with (LOG/'counterfactual_validation_cycle.failure.txt').open('a') as f:traceback.print_exc(file=f)
        refresh();raise
