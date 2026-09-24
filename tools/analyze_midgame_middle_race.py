#!/usr/bin/env python3
"""Read-only association check for joint-race descriptors; does not fit a policy."""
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
OUT=LOG/'midgame_middle_race'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan=json.loads((OUT/'plan.json').read_text())
    archive=json.loads((LOG/'broad_pairs_frozen_archive.json').read_text())
    archived={str(Path(p).resolve()):h for p,h in archive['file_sha256'].items()}
    for p,h in plan['file_sha256'].items():
        assert sha(p)==h,p
        if 'broad_pairs_full_' in p: assert archived[p]==h,p
    results={}; seed_sets=[]; z=NormalDist().inv_cdf(1-.01/(2*8))
    for split,n in [('train',16384),('validation',1024)]:
        positions=json.loads((LOG/f'broad_pairs_full_{split}_positions.json').read_text())
        outcomes=json.loads((LOG/f'broad_pairs_full_{split}_labels.analysis.json').read_text())
        assert len(positions)==len(outcomes['results'])==n
        seeds={r['game_seed'] for r in positions};assert len(seeds)==n;seed_sets.append(seeds)
        with (OUT/f'{split}.csv').open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==2*n
        for i,r in enumerate(rows): assert (int(r['root']),int(r['action']))==(i//2,i%2)
        features=np.array([[float(r[k]) for k in plan['features']] for r in rows]).reshape(n,2,4)
        assert np.isfinite(features).all()
        delta=features[:,1]-features[:,0]
        gap=np.array([r['alternatives'][1]['nn_value']-r['alternatives'][0]['nn_value'] for r in positions])
        measured=[]
        for i,r in enumerate(outcomes['results']):
            assert r['root']==i and r['source_game_seed']==positions[i]['game_seed']
            measured.append(r['comparisons'][1]['adjusted_delta'])
        residual=np.array(measured)-gap
        relevant=np.max(np.abs(delta),axis=1)>1e-8
        columns={}
        for j,name in enumerate(plan['features']):
            f=delta[:,j];std=float(f.std(ddof=1)); centered=f-f.mean()
            product=centered*(residual-residual.mean())/std if std else np.zeros(n)
            mean=float(product.mean());se=float(product.std(ddof=1)/np.sqrt(n))
            columns[name]=dict(changed_roots=int((np.abs(f)>1e-8).sum()),delta_std_points=std,
                residual_covariance_per_feature_sd=mean,source_game_se=se,
                family_ci99=[mean-z*se,mean+z*se],
                pearson_residual_correlation=float(np.corrcoef(f,residual)[0,1]) if std else None,
                interpretation='Positive covariance suggests feature direction aligns with paired residuals; no model fit or decision-improvement claim.')
        checks={k:float(v) for k,v in re.findall(r'(\w+)=([0-9.e+\-]+)',(OUT/f'{split}.log').read_text())}
        assert checks['symmetry_and_finished_opponent_max_error']<1e-8 and checks['roots']==n
        results[split]=dict(roots=n,feature_changed_roots=int(relevant.sum()),features=columns,checks=checks,
            mean_recorded_nn_gap=float(gap.mean()),paired_residual_rms=float(np.sqrt(np.mean(residual**2))))
    assert not seed_sets[0]&seed_sets[1]
    result=dict(scope=plan['scope'],definition=plan['definition'],diagnostic=plan['diagnostic'],results=results,
        labels_reused=True,trained_model=False,split_source_games_disjoint=True,
        caveats=['Both splits have prior development use; these are exploratory associations.',
                 'Only the two recorded candidate actions are represented.',
                 'Small local feature effects can be hidden by rollout noise.',
                 'Restricted section-turn timing and optimistic clean eligibility are approximations.'])
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    files=[Path(p) for p in plan['file_sha256']]+[Path(__file__).resolve(),OUT/'plan.json',OUT/'export',OUT/'analysis.json']
    files += [OUT/f'{split}.{extension}' for split in ['train','validation'] for extension in ['csv','log']]
    frozen=OUT/'frozen';frozen.mkdir(exist_ok=True);records={}
    for i,p in enumerate(dict.fromkeys(files)):
        target=frozen/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    (OUT/'archive.json').write_text(json.dumps(dict(verified_artifacts=len(records),files=records),indent=2)+'\n')
    print(json.dumps(dict(results=results,archived=len(records)),indent=2))


if __name__=='__main__': main()
