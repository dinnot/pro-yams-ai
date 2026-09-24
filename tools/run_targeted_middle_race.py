#!/usr/bin/env python3
"""Execute the fixed targeted SS/LS continuation diagnostic, with CUDA."""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from statistics import mean, variance, NormalDist

from audit_broad_pair_rollouts import audit

LOG=Path('logs/exploration_1v1')
OUT=LOG/'midgame_middle_race_targeted'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path,value):
    assert not Path(path).exists(),path
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def main():
    plan=read(OUT/'plan.json')
    for path,h in plan['file_sha256'].items(): assert sha(path)==h,path
    inherited={str(Path(p).resolve()):h for p,h in read(LOG/'broad_pairs_frozen_archive.json')['file_sha256'].items()}
    for path,h in plan['file_sha256'].items():
        if 'broad_pairs_capture_' in path or 'broad_pairs_full_' in path:assert inherited[path]==h,path
    pool=read(OUT/'pool.json');assert len(pool)==plan['pool_roots']
    features={}
    with (OUT/'pool_features.csv').open() as f:
        for r in csv.DictReader(f):
            k=(int(r['root']),int(r['action']));assert k not in features
            features[k]=float(r['mean_raw_correction'])+float(r['mean_eligible_clean_correction'])
    assert len(features)==sum(len(r['alternatives']) for r in pool)
    excluded={r['game_seed'] for split in ['train','validation'] for r in read(LOG/f'broad_pairs_full_{split}_positions.json')}
    choices=[]
    for i,r in enumerate(pool):
        assert r['game_seed'] not in excluded
        native=r['alternatives'][0];assert native['request_index']==r['native_request']
        options=[]
        for j,a in enumerate(r['alternatives'][1:],1):
            delta=features[i,j]-features[i,0];gap=native['nn_value']-a['nn_value']
            assert -1e-6<=gap<=plan['max_nn_gap']+1e-12
            if delta>=plan['min_forecast_delta']:options.append((delta,-a['request_index'],j))
        if options:
            delta,_,j=max(options)
            selected={**r,'alternatives':[native,r['alternatives'][j]]}
            choices.append((delta,r['game_seed'],i,j,selected))
    choices.sort(key=lambda x:(-x[0],x[1]));qualifying=len(choices);choices=choices[:plan['max_roots']]
    selection=dict(pool_roots=len(pool),qualifying_roots=qualifying,selected_roots=len(choices),
        items=[dict(forecast_delta=x[0],game_seed=x[1],pool_index=x[2],pool_action=x[3]) for x in choices])
    write(OUT/'selection.json',selection)
    if len(choices)<plan['min_roots']:
        write(OUT/'skipped.json',dict(reason='Too few qualifying roots at the frozen threshold; no outcomes generated.',selection=selection));return
    positions=OUT/'positions.json';write(positions,[x[4] for x in choices])
    assert len({x[1] for x in choices})==len(choices)
    report=OUT/'labels.json'
    command=[plan['rollout_binary'],'--positions',str(positions),'--parent',plan['parent'],
             '--rollouts',str(plan['rollouts_per_action']),'--seed',str(plan['seed_start']),
             '--workers','12','--device','cuda','--cohort','16','--max-batch','4096','--out',str(report)]
    frozen=[positions,OUT/'plan.json',OUT/'selection.json',OUT/'pool_features.csv',OUT/'pool_features.log',
            Path(__file__).resolve(),Path('tools/audit_broad_pair_rollouts.py'),Path(plan['rollout_binary']),Path(plan['parent']+'.model')]
    lock=dict(parent=plan['parent'],positions=str(positions),rollouts_per_action=plan['rollouts_per_action'],
              seed_start=plan['seed_start'],workers=12,device='cuda',cohort=16,max_batch=4096,control_coefficient=1,
              file_sha256={str(p):sha(p) for p in frozen})
    write(OUT/'labels_lock.json',lock);write(OUT/'command.json',dict(command=command,driver_pid=os.getpid()))
    print('Launching',len(choices),'roots;',len(choices)*2*plan['rollouts_per_action'],'CUDA continuations',flush=True)
    with (OUT/'rollouts.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    checked=audit(report,OUT/'labels_lock.json');write(OUT/'labels.analysis.json',checked)
    delta=[r['comparisons'][1]['adjusted_delta'] for r in checked['results']]
    raw=[r['comparisons'][1]['delta_vs_native'] for r in checked['results']]
    conditional_se=math.sqrt(sum(r['comparisons'][1]['adjusted_paired_se']**2 for r in checked['results']))/len(delta)
    source_se=math.sqrt(variance(delta)/len(delta));z=NormalDist().inv_cdf(.995);average=mean(delta)
    conditional_ci=[average-z*conditional_se,average+z*conditional_se]
    result=dict(scope=plan['scope'],selected_roots=len(delta),rollouts_per_action=plan['rollouts_per_action'],
        mean_adjusted_local_gain=average,mean_raw_local_gain=mean(raw),conditional_rollout_se=conditional_se,
        fixed_selected_roots_ci99=conditional_ci,empirical_source_game_se=source_se,
        empirical_source_game_ci99=[average-z*source_se,average+z*source_se],
        positive_for_fixed_selected_roots=conditional_ci[0]>0,
        reference_margin_mismatches=checked['reference_margin_mismatches'],
        max_reference_value_error=checked['max_reference_value_error'],
        seed_start=plan['seed_start'],seed_end_exclusive=plan['seed_start']+len(delta)*plan['rollouts_per_action'],
        limitation='One targeted selection rule on fixed roots under frozen Sweep continuation. Conditional interval covers rollout uncertainty on this finite root set; source-game interval includes empirical heterogeneity. Neither proves a whole-game or trainable-feature gain.')
    write(OUT/'complete.json',result)
    files=[Path(p) for p in plan['file_sha256']]+frozen+[OUT/n for n in ['labels_lock.json','command.json','rollouts.log','labels.json','labels.json.samples.csv','labels.json.afterstates.f32','labels.analysis.json','complete.json']]
    archive=OUT/'frozen';archive.mkdir(exist_ok=True);records={}
    for i,p in enumerate(dict.fromkeys(files)):
        target=archive/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    write(OUT/'archive.json',dict(verified_artifacts=len(records),files=records))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
