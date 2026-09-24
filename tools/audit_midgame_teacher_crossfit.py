#!/usr/bin/env python3
"""Evaluate rollout move selection on trials not used to choose the move.

All actions retain their shared chance seeds. The two directions of each
split form one source-game cluster. This is a retrospective diagnostic of
local policy improvement on the saved candidate sets, not full-game strength.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'midgame_teacher_crossfit_plan.json'
OUTPUT = LOG/'midgame_teacher_crossfit.json'

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    assert not PLAN.exists() and not OUTPUT.exists(), 'do not overwrite prior diagnostic'
    files = [str(Path(__file__).resolve())]
    for split in ('train','validation'):
        files += [str(LOG/f'midgame_scale_{split}_positions.json'),
                  str(LOG/f'midgame_scale_{split}_labels.json'),
                  str(LOG/f'midgame_scale_{split}_labels.json.samples.csv'),
                  str(LOG/f'midgame_scale_{split}_labels.analysis.json')]
    plan = dict(scope=__doc__,
        budgets=dict(train=[8,16,32],validation=[8,16,32,64]),
        rules=['argmax_corrected_mean','selected_paired_95_lower_positive'],
        splitting='Even and odd trial indices form two disjoint folds. Select on the first budget trials of one fold; evaluate on all trials of the other fold, then swap. Average both directions within source game.',
        tie_break='Native first, then lower action index.',
        confidence='Normal source-game cluster intervals with 99% Bonferroni coverage over 14 displayed performance means. Repeated budgets and two folds are never counted as independent games.',
        caveat='Both datasets were used in earlier exploration. A positive local effect under frozen continuation is not a fresh independent policy-strength confirmation, nor an estimate for all gameplay decisions.',
        file_sha256={p:digest(p) for p in files})
    with PLAN.open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    results = {};z=NormalDist().inv_cdf(1-.01/(2*14))
    for split,budgets in plan['budgets'].items():
        roots=json.loads((LOG/f'midgame_scale_{split}_positions.json').read_text())
        report=json.loads((LOG/f'midgame_scale_{split}_labels.json').read_text())
        audit=json.loads((LOG/f'midgame_scale_{split}_labels.analysis.json').read_text())
        for path,expected in audit['file_sha256'].items():
            assert digest(path)==expected,path
        n=report['rollouts_per_action']; assert n==2*max(budgets)
        collected={(b,r):[] for b in budgets for r in plan['rules']}
        with (LOG/f'midgame_scale_{split}_labels.json.samples.csv').open() as f:
            rows=iter(csv.DictReader(f))
            seen=set()
            for ri,root in enumerate(roots):
                assert root['game_seed'] not in seen;seen.add(root['game_seed'])
                native=audit['results'][ri]['native_action']
                count=len(root['alternatives'])
                x=np.empty((count,n))
                for ai in range(count):
                    for trial in range(n):
                        row=next(rows)
                        assert (int(row['root']),int(row['action']),int(row['trial']))==(ri,ai,trial)
                        assert int(row['seed'])==report['seed_start']+ri*n+trial
                        x[ai,trial]=float(row['adjusted_score'])
                        assert abs(float(row['score'])-float(row['control'])-x[ai,trial])<1e-12
                assert np.isfinite(x).all()
                folds=[np.arange(0,n,2),np.arange(1,n,2)]
                for b in budgets:
                    local={r:[] for r in plan['rules']}
                    for direction in range(2):
                        train=x[:,folds[direction][:b]];test=x[:,folds[1-direction]]
                        means=train.mean(axis=1)
                        selected=max(range(count),key=lambda a:(means[a],a==native,-a))
                        delta=train[selected]-train[native]
                        se=delta.std(ddof=1)/np.sqrt(b)
                        for rule in plan['rules']:
                            choice=selected
                            if rule=='selected_paired_95_lower_positive' and delta.mean()-1.96*se<=0:
                                choice=native
                            gain=float((test[choice]-test[native]).mean())
                            selection_gain=float((train[choice]-train[native]).mean())
                            local[rule].append([gain,choice!=native,selection_gain])
                    for rule in plan['rules']:
                        collected[b,rule].append(np.mean(local[rule],axis=0))
            assert next(rows,None) is None
        results[split]=[]
        for (budget,rule),rows in collected.items():
            x=np.array(rows);mean=float(x[:,0].mean());se=float(x[:,0].std(ddof=1)/np.sqrt(len(x)))
            result=dict(selection_rollouts_per_action=budget,evaluation_rollouts_per_action=n//2,
                rule=rule,source_games=len(x),local_gain=mean,se=se,family_ci99=[mean-z*se,mean+z*se],
                changed_fraction=float(x[:,1].mean()),same_sample_apparent_gain=float(x[:,2].mean()))
            results[split].append(result)
            print(split,budget,rule,'gain',mean,'family CI',result['family_ci99'],flush=True)
    for path,expected in plan['file_sha256'].items():assert digest(path)==expected
    with OUTPUT.open('x') as f:
        json.dump(dict(plan_sha256=digest(PLAN),z=z,results=results,scope=plan['caveat']),f,indent=2);f.write('\n')

if __name__=='__main__':main()
