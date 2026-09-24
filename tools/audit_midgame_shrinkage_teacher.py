#!/usr/bin/env python3
"""Test one covariance-aware NN/rollout teacher on the old validation roots.

Estimate a spherical prior error variance in decision-centered value space
from the separate training roots, subtracting finite-rollout sampling noise.
Combine this prior with the full paired rollout covariance. The posterior
mean is a regularized estimator, not a claim that errors are truly Gaussian.
Select on 64 even trials, evaluate on 64 odd trials, then reverse. The two
directions are one source-game cluster. No settings are fitted on validation.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np

LOG=Path('logs/exploration_1v1')
PLAN=LOG/'midgame_shrinkage_teacher_plan.json'
OUTPUT=LOG/'midgame_shrinkage_teacher.json'

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def load(split):
    roots=json.loads((LOG/f'midgame_scale_{split}_positions.json').read_text())
    report=json.loads((LOG/f'midgame_scale_{split}_labels.json').read_text())
    audit=json.loads((LOG/f'midgame_scale_{split}_labels.analysis.json').read_text())
    assert audit['complete']
    for path,h in audit['file_sha256'].items():assert digest(path)==h,path
    result=[];n=report['rollouts_per_action']
    with (LOG/f'midgame_scale_{split}_labels.json.samples.csv').open() as f:
        rows=iter(csv.DictReader(f))
        for ri,root in enumerate(roots):
            native=audit['results'][ri]['native_action'];count=len(root['alternatives'])
            assert root['alternatives'][native]['request_index']==root['native_request']
            x=np.empty((count,n))
            for ai in range(count):
                for trial in range(n):
                    row=next(rows)
                    assert (int(row['root']),int(row['action']),int(row['trial']))==(ri,ai,trial)
                    assert int(row['seed'])==report['seed_start']+ri*n+trial
                    x[ai,trial]=float(row['adjusted_score'])
                    assert abs(x[ai,trial]-float(row['score'])+float(row['control']))<1e-12
            nn=np.array([a['nn_value'] for a in root['alternatives']])
            assert np.isfinite(x).all() and np.isfinite(nn).all()
            result.append(dict(seed=root['game_seed'],x=x,nn=nn,native=native))
        assert next(rows,None) is None
    assert len({r['seed'] for r in result})==len(result)
    return result

def centered_covariance(x):
    centered=x-x.mean(axis=0,keepdims=True)
    return np.cov(centered,ddof=1)/x.shape[1]

def posterior(nn,x,tau):
    prior=nn-nn.mean();observed=x.mean(axis=1);observed-=observed.mean()
    if tau<=0:return prior
    covariance=centered_covariance(x)
    return prior+tau*np.linalg.solve(tau*np.eye(len(nn))+covariance,observed-prior)

def main():
    assert not PLAN.exists() and not OUTPUT.exists()
    files=[str(Path(__file__).resolve())]
    for split in ('train','validation'):
        files += [str(LOG/f'midgame_scale_{split}_positions.json'),
                  str(LOG/f'midgame_scale_{split}_labels.json'),
                  str(LOG/f'midgame_scale_{split}_labels.json.samples.csv'),
                  str(LOG/f'midgame_scale_{split}_labels.analysis.json')]
    plan=dict(scope=__doc__,selection_rollouts_per_action=64,
        prior='tau2 = max(0, mean_root((squared norm of centered rollout-mean minus centered NN prediction - trace(centered sampling covariance))/(number of actions-1))). Training split only.',
        estimator='centered NN + tau2 * inverse(tau2 I + paired centered rollout-mean covariance) * (centered rollout mean - centered NN).',
        rule='Choose largest estimated value, native then smaller action index breaks ties. One fixed estimator, one fixed budget; no validation tuning.',
        confidence='Two-sided 99% normal interval over 256 independent source-game cluster averages, conditional on the fixed training-derived prior.',
        caveat='Retrospective old validation data, previously used in other exploration. This is a local one-decision effect under frozen continuation, not independent confirmation of full-policy strength.',
        file_sha256={p:digest(p) for p in files})
    with PLAN.open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    train=load('train');validation=load('validation')
    assert not {r['seed'] for r in train}&{r['seed'] for r in validation}
    estimates=[]
    for r in train:
        nn=r['nn'];x=r['x'];d=x.mean(axis=1)-nn;d-=d.mean()
        estimates.append((float(d@d)-float(np.trace(centered_covariance(x))))/(len(nn)-1))
    untruncated_tau=float(np.mean(estimates));tau=max(0,untruncated_tau)
    assert np.isfinite(tau)
    rows=[];identities=[]
    for root in validation:
        nn=root['nn'];x=root['x'];native=root['native'];assert x.shape[1]==128
        local=[]
        for direction in (0,1):
            selection=x[:,direction::2];evaluation=x[:,1-direction::2]
            q=posterior(nn,selection,tau)
            assert np.isfinite(q).all() and abs(q.sum())<1e-10
            assert np.max(np.abs(q-posterior(nn+2,selection+3,tau)))<1e-10
            assert np.max(np.abs(posterior(nn,selection,0)-(nn-nn.mean())))<1e-12
            constant=np.repeat(selection.mean(axis=1)[:,None],64,axis=1)
            assert np.max(np.abs(posterior(nn,constant,tau)-(constant[:,0]-constant[:,0].mean())))<1e-10
            chosen=max(range(len(nn)),key=lambda a:(q[a],a==native,-a))
            gain=float((evaluation[chosen]-evaluation[native]).mean())
            local.append([gain,chosen!=native])
            identities.append(dict(seed=root['seed'],fold=direction,chosen=chosen,native=native,gain=gain))
        rows.append(np.mean(local,axis=0))
    x=np.array(rows);mean=float(x[:,0].mean());se=float(x[:,0].std(ddof=1)/np.sqrt(len(x)))
    z=NormalDist().inv_cdf(.995)
    result=dict(plan_sha256=digest(PLAN),prior_source_games=len(train),tau2_untruncated=untruncated_tau,tau2=tau,
        source_games=len(validation),local_gain=mean,se=se,ci99=[mean-z*se,mean+z*se],
        changed_fraction=float(x[:,1].mean()),checks='Finite estimates; centered outputs; common-offset invariance; zero-prior-variance recovers NN; zero rollout covariance recovers sample mean.',
        scope=plan['caveat'],decisions=identities)
    for path,h in plan['file_sha256'].items():assert digest(path)==h
    with OUTPUT.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='decisions'},indent=2))

if __name__=='__main__':main()
