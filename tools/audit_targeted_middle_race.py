#!/usr/bin/env python3
"""Independently reconcile selected roots and raw paired samples after completion."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

OUT=Path('logs/exploration_1v1/midgame_middle_race_targeted')


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    plan=read(OUT/'plan.json');lock=read(OUT/'labels_lock.json');result=read(OUT/'complete.json')
    for p,h in {**plan['file_sha256'],**lock['file_sha256']}.items(): assert sha(p)==h,p
    pool=read(OUT/'pool.json');positions=read(OUT/'positions.json');selection=read(OUT/'selection.json')
    with (OUT/'pool_features.csv').open() as f:
        features={(int(r['root']),int(r['action'])):float(r['mean_raw_correction'])+float(r['mean_eligible_clean_correction']) for r in csv.DictReader(f)}
    options=[]
    for i,r in enumerate(pool):
        native=r['alternatives'][0];best=None
        for j,a in enumerate(r['alternatives'][1:],1):
            change=features[i,j]-features[i,0]
            assert native['nn_value']-a['nn_value']<=plan['max_nn_gap']+1e-12
            if change<plan['min_forecast_delta']:continue
            candidate=(change,-a['request_index'],j)
            if best is None or candidate>best:best=candidate
        if best is not None:options.append((best[0],r['game_seed'],i,best[2]))
    options=sorted(options,key=lambda a:(-a[0],a[1]))[:plan['max_roots']]
    assert len(options)==len(positions)==result['selected_roots']==selection['selected_roots']
    excluded={r['game_seed'] for s in ['train','validation'] for r in read(OUT.parent/f'broad_pairs_full_{s}_positions.json')}
    for (gain,seed,i,j),r,item in zip(options,positions,selection['items']):
        assert seed not in excluded
        expected={**pool[i],'alternatives':[pool[i]['alternatives'][0],pool[i]['alternatives'][j]]}
        assert expected==r
        assert item==dict(forecast_delta=gain,game_seed=seed,pool_index=i,pool_action=j)
    n=len(positions);trials=plan['rollouts_per_action'];scores=np.zeros((n,2,trials));adjusted=np.zeros_like(scores)
    with (OUT/'labels.json.samples.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==n*2*trials
    for index,r in enumerate(rows):
        root=index//(2*trials);action=index//trials%2;trial=index%trials
        assert (int(r['root']),int(r['action']),int(r['trial']),int(r['seed']))==(root,action,trial,plan['seed_start']+root*trials+trial)
        score=float(r['score']);control=float(r['control']);y=float(r['adjusted_score'])
        assert score in [0,.5,1] and math.isfinite(control) and abs(y-(score-control))<1e-12
        scores[root,action,trial]=score;adjusted[root,action,trial]=y
    paired=adjusted[:,1]-adjusted[:,0];root_means=paired.mean(axis=1)
    conditional_se=float(np.sqrt(np.sum(paired.var(axis=1,ddof=1)/trials))/n)
    source_se=float(root_means.std(ddof=1)/np.sqrt(n));gain=float(root_means.mean());z=NormalDist().inv_cdf(.995)
    checks=dict(mean_adjusted_local_gain=gain,mean_raw_local_gain=float((scores[:,1]-scores[:,0]).mean()),
        conditional_rollout_se=conditional_se,empirical_source_game_se=source_se,
        fixed_selected_roots_ci99=[gain-z*conditional_se,gain+z*conditional_se],
        empirical_source_game_ci99=[gain-z*source_se,gain+z*source_se])
    for k,v in checks.items():assert np.max(np.abs(np.array(v)-result[k]))<1e-12,k
    assert result['positive_for_fixed_selected_roots']==(checks['fixed_selected_roots_ci99'][0]>0)
    assert result['seed_end_exclusive']==plan['seed_start']+n*trials
    archive=read(OUT/'archive.json')
    for p,record in archive['files'].items():assert sha(record['archive_path'])==record['sha256'],p
    audited=dict(selected_roots=n,continuations=len(rows),selection_reproduced=True,
        prior_label_source_games_disjoint=True,raw_paired_statistics_recomputed=checks,
        verified_archive_artifacts=len(archive['files']),whole_game_strength_demonstrated=False,
        file_sha256={str(p):sha(p) for p in [Path(__file__),OUT/'plan.json',OUT/'complete.json',OUT/'archive.json']})
    (OUT/'completion_audit.json').write_text(json.dumps(audited,indent=2)+'\n')
    print(json.dumps(audited,indent=2))


if __name__=='__main__':main()
