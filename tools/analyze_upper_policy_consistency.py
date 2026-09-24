#!/usr/bin/env python3
"""Audit exact restricted section-policy tradeoffs; no training or games."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stats(x):
    return dict(mean=float(np.mean(x)), quantiles=np.quantile(x,[0,.5,.9,.99,1]).tolist(),
                fraction_above_0_01=float(np.mean(np.array(x)>.01)))


def summarize(rows):
    out = {'rows':len(rows),
        'max_raw_ev_reference_error':max(abs(r['dp_ev']-r['raw_policy_ev']) for r in rows),
        'max_clean_reference_error':max(abs(r['dp_clean']-r['clean_policy_clean']) for r in rows)}
    assert out['max_raw_ev_reference_error'] < 5e-4 and out['max_clean_reference_error'] < 5e-5
    for r in rows:
        assert all(np.isfinite(v) for v in r.values())
        for policy in ('raw_policy','clean_policy','bonus100','bonus200'):
            assert -1e-9 <= r[policy+'_clean'] <= 1+1e-9
            assert r['raw_policy_ev'] >= r[policy+'_ev']-1e-7
            assert r['clean_policy_clean'] >= r[policy+'_clean']-1e-7
        assert r['bonus200_clean'] >= r['bonus100_clean']-1e-7
    for bonus in (100,200):
        gap = [r['raw_policy_ev']+bonus*r['clean_policy_clean']-r[f'bonus{bonus}_ev']-bonus*r[f'bonus{bonus}_clean'] for r in rows]
        gain = [r[f'bonus{bonus}_ev']+bonus*r[f'bonus{bonus}_clean']-r['raw_policy_ev']-bonus*r['raw_policy_clean'] for r in rows]
        assert min(gap)>-1e-7 and min(gain)>-1e-7
        for r in rows:
            optimum = r[f'bonus{bonus}_ev']+bonus*r[f'bonus{bonus}_clean']
            for policy in ('raw_policy','clean_policy','bonus100','bonus200'):
                assert optimum >= r[policy+'_ev']+bonus*r[policy+'_clean']-1e-7
        out[str(bonus)] = dict(unattainable_envelope_gap=stats(gap),
            joint_policy_utility_gain_over_raw_EV_policy=stats(gain),
            maximum_gap_example=rows[int(np.argmax(gap))])
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--section',required=True,choices=['upper'])
    args=ap.parse_args()
    log=Path('logs/exploration_1v1');prefix=args.section+'_policy_consistency'
    path=log/(prefix+'.csv')
    plan_path=log/(prefix+'_plan.json');plan=json.loads(plan_path.read_text())
    for p,h in plan['file_sha256'].items():
        assert digest(p)==h
    rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(path.open())]
    unique={}
    for r in rows:
        key=(r['variant'],r['sc'],r['upper_sum'])
        if key in unique:
            assert all(r[k]==unique[key][k] for k in r if k not in ('state_row','player','column'))
        unique[key]=r
    result=dict(sampled_sections=summarize(rows),unique_section_states=summarize(list(unique.values())),
        independent_objective_and_monotonicity_checks=True,scope=plan['scope'],
        file_sha256={str(p):digest(p) for p in [path,plan_path,Path(__file__)]})
    output=log/(prefix+'_analysis.json')
    if output.exists():
        previous=json.loads(output.read_text())
        assert all(previous[k]==result[k] for k in ('sampled_sections','unique_section_states'))
        output=log/(prefix+'_analysis_validation.json')
    with output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
