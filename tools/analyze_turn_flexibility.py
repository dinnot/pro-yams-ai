#!/usr/bin/env python3
"""Describe the frozen one-turn DP probe without using rollout outcomes."""
import hashlib
import json
from pathlib import Path
import numpy as np

LOG=Path('logs/exploration_1v1')
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def summary(x):
    x=np.asarray(x,dtype=float)
    assert np.isfinite(x).all()
    return dict(mean=float(x.mean()),quantiles=dict(zip(['min','q25','median','q75','q95','max'],
        map(float,np.quantile(x,[0,.25,.5,.75,.95,1])))))
def main():
    plan_path=LOG/'turn_flexibility_plan.json'
    plan=json.loads(plan_path.read_text())
    for p,h in plan['file_sha256'].items():assert digest(p)==h,p
    result={}
    paths=[str(plan_path),__file__]
    for split,selection in plan['sets'].items():
        path=LOG/f'turn_flexibility_{split}.csv'
        x=np.genfromtxt(path,delimiter=',',names=True)
        assert len(x)==selection['rows']*4
        out={}
        for p in range(2):
            for goal in range(2):
                a=x[(x['player']==p)&(x['goal']==goal)]
                assert np.array_equal(a['row'],np.arange(selection['rows']))
                assert np.all(a['premium']>=-1e-12)
                spans={key:np.array([np.ptp(a[key][g['begin']:g['end']]) for g in selection['groups']])
                       for key in ['all','premium']}
                out[f'player_{p}_goal_{goal}']=dict(probability=summary(a['all']),premium=summary(a['premium']),
                    root_probability_span=summary(spans['all']),root_premium_span=summary(spans['premium']),
                    roots_probability_span_over_001=float(np.mean(spans['all']>.01)),
                    roots_premium_span_over_001=float(np.mean(spans['premium']>.01)))
        out['seconds_for_28_dp_solves_per_board']=summary(x['seconds'].reshape(-1,4).sum(axis=1))
        result[split]=out
        paths += [str(path),str(LOG/f'turn_flexibility_{split}.log')]
    output=LOG/'turn_flexibility_analysis.json'
    with output.open('x') as f:json.dump(dict(scope=__doc__,results=result,
        file_sha256={p:digest(p) for p in paths}),f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
