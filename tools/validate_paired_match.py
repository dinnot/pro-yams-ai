#!/usr/bin/env python3
"""Validate paired-game sampling; benchmark variance only after the active cycle."""
import csv
import json
import os
from pathlib import Path
import shutil
import time
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once
from run_margin_outcome_cycle import run_logged, refresh
from audit_paired_policy_match import audit

LOG = Path('logs/exploration_1v1')


def paired(plan,stem,candidate,games,seed,device,coupled):
    workers,cohort,verify = (2,1,16) if device=='cpu' else (12,16,32)
    output = LOG/(stem+'.json')
    command = [plan['binary'],'--a',candidate,'--b',plan['parent'],'--games',str(games),
        '--seed',str(seed),'--device',device,'--workers',str(workers),'--cohort',str(cohort),
        '--verify-reference',str(verify),'--turn-coupling',str(int(coupled)),'--out',str(output)]
    lock_path = LOG/(stem+'.lock.json')
    lock = dict(command=command,expected=dict(a=[candidate],b=[plan['parent']],games=games,seed_start=seed,
        device=device,workers=workers,cohort=cohort,verified_reference_games=verify,turn_coupling=coupled),
        file_sha256={p:digest(p) for p in [plan['binary'],candidate+'.model',plan['parent']+'.model',
            'tools/audit_paired_policy_match.py','tools/validate_paired_match.py',str(LOG/'paired_match_validation_plan.json')]})
    write_once(lock_path,lock)
    run_logged(command,stem)
    result = audit(output,lock_path)
    write_once(LOG/(stem+'.analysis.json'),result)
    return result


def main():
    plan_path = LOG/'paired_match_validation_plan.json'
    plan = read(plan_path);verify_files(plan['file_sha256'])
    write_once(LOG/'paired_match_validation_driver.json',dict(pid=os.getpid(),plan_sha256=digest(plan_path)))
    original = LOG/'paired_match_cpu_native_reference.json'
    run_logged([plan['native_binary'],'--a',plan['parent'],'--b',plan['parent'],'--games','64',
        '--seed',str(plan['cpu_seed']),'--device','cpu','--workers','2','--cohort','1',
        '--verify-reference','16','--out',str(original)],'paired_match_cpu_native_reference')
    for coupled in [False,True]:
        result = paired(plan,'paired_match_cpu_identity_'+str(int(coupled)),plan['parent'],128,
            plan['cpu_seed'],'cpu',coupled)
        assert result['exact_complementary_game_margins'] and result['score_se']==0
    with Path(str(original)+'.games.csv').open() as f: native=list(csv.DictReader(f))
    path = LOG/'paired_match_cpu_identity_0.json'
    with Path(str(path)+'.games.csv').open() as f: duplicates=list(csv.DictReader(f))
    for i,row in enumerate(native):
        physical = int(row['margin_a'])*(1 if i%2==0 else -1)
        assert int(duplicates[2*i]['margin_a'])==physical
        assert int(duplicates[2*i+1]['margin_a'])==-physical
    # Deliberately malformed copies test pair grouping and interval accounting.
    temporary = Path('/tmp/pro_yams_paired_match_negative');temporary.mkdir(exist_ok=True)
    rejected = []
    for test in ['second_seed','individual_game_interval']:
        target = temporary/(test+'.json');report=read(path);rows=[dict(row) for row in duplicates]
        report['synthetic_test_fixture']='Deliberately invalid copy for auditor rejection; not an empirical result.'
        if test=='second_seed': rows[1]['seed']=str(int(rows[1]['seed'])+1)
        else: report['ci95']=[.4,.6]
        target.write_text(json.dumps(report))
        with Path(str(target)+'.games.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        try: audit(target)
        except AssertionError: rejected.append(test)
        else: raise AssertionError('Invalid fixture accepted: '+test)
    write_once(LOG/'paired_match_cpu_validation.complete.json',dict(native_games_exactly_reproduced=64,
        paired_identity_games_each_mode=128,rejected_fixtures=rejected,scope='CPU implementation checks only.'))
    while True:
        try:
            args=[x.decode() for x in Path(f"/proc/{plan['wait_pid']}/cmdline").read_bytes().split(b'\0') if x]
        except (FileNotFoundError,ProcessLookupError): args=[]
        if args != plan['wait_command']: break
        time.sleep(30)
    completion = Path(plan['wait_completion'])
    if not completion.exists():
        write_once(LOG/'paired_match_gpu_validation.stopped.json',dict(reason='Active strength driver ended without a normal completed cycle. Nothing restarted.'))
        return
    if read(completion)['confirmed_improvement']:
        write_once(LOG/'paired_match_gpu_validation.skipped.json',dict(reason='The active model passed its independent primary confirmation. Defer new GPU work.'))
        return
    for coupled in [False,True]:
        result=paired(plan,'paired_match_gpu_identity_'+str(int(coupled)),plan['parent'],512,
            plan['gpu_seed'],'cuda',coupled)
        assert result['exact_complementary_game_margins'] and result['score_se']==0
    benchmarks = []
    for coupled in [False,True]:
        result=paired(plan,'paired_match_variance_'+str(int(coupled)),plan['benchmark_candidate'],4096,
            plan['benchmark_seed'],'cuda',coupled)
        benchmarks.append(result)
    verify_files(plan['file_sha256'])
    archive=LOG/'frozen_paired_match_validation';hashes=dict(plan['file_sha256']);mapping={}
    for p in LOG.glob('paired_match*'):
        if p.is_file() and p.name!='paired_match_validation.log':hashes[str(p)]=digest(p)
    for source,expected in hashes.items():
        destination=archive/('absolute/'+source.lstrip('/') if Path(source).is_absolute() else source)
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
        assert digest(destination)==expected;mapping[source]=str(destination)
    write_once(LOG/'paired_match_validation_archive.json',dict(root=str(archive),verified_artifacts=len(hashes),
        file_sha256=hashes,archive_paths=mapping))
    write_once(LOG/'paired_match_validation.complete.json',dict(benchmarks=benchmarks,
        scope='Validated duplicate-seed estimator and measured variance on an already-tested candidate. No new strength claim or promotion; active test protocols were unchanged.'))
    refresh()


if __name__ == '__main__':
    main()
