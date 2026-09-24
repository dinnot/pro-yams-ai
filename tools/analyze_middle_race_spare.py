#!/usr/bin/env python3
"""Audit optional-opportunity DP and reused-data feature associations."""
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LOG=ROOT/'logs/exploration_1v1'
OUT=LOG/'midgame_middle_race_spare'
KERNEL=LOG/'middle_race_spare'


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fields(p): return {k:float(v) for k,v in re.findall(r'(\w+)=([0-9.e+\-]+)',Path(p).read_text())}


def feature_rows(path,names):
    with Path(path).open() as f: rows=list(csv.DictReader(f))
    data=np.array([[float(r[k]) for k in names] for r in rows])
    assert len(rows)%2==0 and np.isfinite(data).all()
    assert all((int(r['root']),int(r['action']))==(i//2,i%2) for i,r in enumerate(rows))
    return data.reshape(-1,2,len(names))


def main():
    plan=read(OUT/'plan.json');kernel_plan=read(KERNEL/'plan.json')
    for p,h in {**plan['file_sha256'],**kernel_plan['file_sha256']}.items():assert sha(p)==h,p
    with (KERNEL/'results.csv').open() as f: grid=list(csv.DictReader(f))
    assert len(grid)==144
    lookup={tuple(int(r[k]) for k in ['column','bonus0','bonus1','coupled','spare0','spare1']):r for r in grid}
    assert len(lookup)==144
    for key,r in lookup.items():
        col,b0,b1,coupled,a,b=key;v=float(r['joint_margin'])
        if a:assert v>=float(lookup[col,b0,b1,coupled,a-1,b]['joint_margin'])-1e-8
        if b:assert v<=float(lookup[col,b0,b1,coupled,a,b-1]['joint_margin'])+1e-8
        if not coupled:assert abs(v-float(r['independent_margin']))<1e-8
    checks=fields(KERNEL/'run.log');oracle=fields(OUT/'oracle.log')
    for k in ['zero_spare_max_error','symmetry_max_error','no_opponent_control_max_error']:assert checks[k]<1e-8
    assert oracle['ordered_optional_pass_cases']==96 and oracle['max_error']<1e-8
    names=plan['features'];zero=feature_rows(OUT/'targeted_0.csv',names)
    selection=read(LOG/'midgame_middle_race_targeted/selection.json')['items']
    with (LOG/'midgame_middle_race_targeted/pool_features.csv').open() as f:
        old={(int(r['root']),int(r['action'])):np.array([float(r[k]) for k in names]) for r in csv.DictReader(f)}
    expected=np.array([[old[r['pool_index'],0],old[r['pool_index'],r['pool_action']]] for r in selection])
    identity_error=float(np.max(np.abs(zero-expected)));assert identity_error<1e-8
    z=NormalDist().inv_cdf(1-.01/(2*16));results={}
    for split in plan['datasets']:
        positions=read(LOG/'broad_pairs_full_validation_positions.json' if split=='validation' else LOG/'midgame_middle_race_targeted/positions.json')
        labels=read(LOG/'broad_pairs_full_validation_labels.analysis.json' if split=='validation' else LOG/'midgame_middle_race_targeted/labels.analysis.json')
        n=len(positions);assert len({r['game_seed'] for r in positions})==n
        gap=np.array([r['alternatives'][1]['nn_value']-r['alternatives'][0]['nn_value'] for r in positions])
        for i,r in enumerate(labels['results']):assert r['source_game_seed']==positions[i]['game_seed'] and r['root']==i
        residual=np.array([r['comparisons'][1]['adjusted_delta'] for r in labels['results']])-gap
        base=feature_rows(LOG/'midgame_middle_race/validation.csv',names) if split=='validation' else zero
        base_delta=base[:,1]-base[:,0]
        output={}
        for budget in plan['budgets']:
            f=feature_rows(OUT/f'{split}_{budget}.csv',names);assert f.shape==(n,2,4)
            delta=f[:,1]-f[:,0];associations={}
            for j,name in enumerate(names):
                x=delta[:,j];sd=float(x.std(ddof=1));products=(x-x.mean())*(residual-residual.mean())/sd if sd else np.zeros(n)
                mean=float(products.mean());se=float(products.std(ddof=1)/np.sqrt(n))
                associations[name]=dict(changed_roots=int((np.abs(x)>1e-8).sum()),delta_std_points=sd,
                    residual_covariance_per_feature_sd=mean,source_game_se=se,family_ci99=[mean-z*se,mean+z*se],
                    delta_change_rms_points=float(np.sqrt(np.mean((x-base_delta[:,j])**2))))
            total=delta[:,0]+delta[:,1];old_total=base_delta[:,0]+base_delta[:,1]
            log=fields(OUT/f'{split}_{budget}.log');assert log['roots']==n and log['spare_opportunities']==budget
            assert log['symmetry_and_finished_opponent_max_error']<1e-8
            output[str(budget)]=dict(roots=n,features=associations,
                mean_forecast_prefers_alternative_roots=int((total>1e-8).sum()),
                mean_forecast_direction_changes_from_zero=int(((total>1e-8)!=(old_total>1e-8)).sum()),checks=log)
        results[split]=output
    selected=[r for r in grid if r['coupled']=='1' and r['bonus0']==r['bonus1']=='200' and r['spare0']==r['spare1']]
    result=dict(scope=plan['scope'],kernel_checks=checks,ordered_pass_oracle=oracle,zero_export_max_error=identity_error,
        symmetric_clean_race=selected,results=results,trained_model=False,new_rollouts=False,
        inference_limit='All association outcomes have already been used in development. Spare-opportunity sensitivity is proven only within the restricted recurrence; feature utility and full-game improvement remain unproven.')
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    files=[Path(p) for p in {**plan['file_sha256'],**kernel_plan['file_sha256']}]
    files += [Path(__file__).resolve(),OUT/'plan.json',OUT/'analysis.json',OUT/'oracle.log',OUT/'export_midgame_middle_race_spare',OUT/'verify_middle_race_spare',KERNEL/'plan.json',KERNEL/'probe',KERNEL/'results.csv',KERNEL/'run.log']
    for split,budgets in [('targeted',[0,1,2]),('validation',[1,2])]:
        for b in budgets:files += [OUT/f'{split}_{b}.csv',OUT/f'{split}_{b}.log']
    folder=OUT/'frozen';folder.mkdir(exist_ok=True);records={}
    for i,p in enumerate(dict.fromkeys(files)):
        target=folder/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    (OUT/'archive.json').write_text(json.dumps(dict(verified_artifacts=len(records),files=records),indent=2)+'\n')
    print(json.dumps(dict(results=results,archived=len(records)),indent=2))


if __name__=='__main__':main()
