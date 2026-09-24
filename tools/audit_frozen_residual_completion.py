#!/usr/bin/env python3
"""Read-only audit of frozen-residual checkpoints, selection and raw games."""
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
import torch

OUT=Path('logs/exploration_1v1/frozen_residual_v2');LOG=OUT.parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def params(stem):return dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())

def match(plan,name,candidate,opponent,games,seed):
    report=LOG/(name+'.json');lock=read(OUT/(name+'.lock.json'))
    expected=[plan['evaluator'],'--a',candidate,'--b',opponent,'--games',str(games),'--seed',str(seed),
              '--device','cuda','--workers','12','--cohort','16','--verify-reference','32','--out',str(report)]
    assert lock['command']==expected==read(OUT/(name+'.command.json'))
    for p,h in lock['file_sha256'].items():assert sha(p)==h,p
    native=read(report)
    for k,v in dict(complete=True,a=[candidate],b=[opponent],games=games,seed_start=seed,
                    seed_end_exclusive=seed+games,device='cuda',workers=12,cohort=16,
                    lucky_yams=True,dp_mode='real',verified_reference_games=32).items():assert native[k]==v,k
    assert native['max_reference_value_error']<=1e-5
    actual=json.loads(subprocess.check_output(['python3','tools/analyze_policy_match.py',str(report)],text=True))
    assert actual==read(LOG/(name+'.analysis.json'))
    return actual

def main():
    torch.set_num_threads(2)
    plan=read(OUT/'experiment_plan.json');complete=read(OUT/'complete.json')
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    assert read(OUT/'training.command.json')==plan['training_command']
    with Path(plan['training_csv']).open() as f:curve=list(csv.DictReader(f))
    assert int(curve[-1]['step'])==plan['steps'] and all(math.isfinite(float(r['loss'])) for r in curve)
    assert curve[-1]==complete['last_training_row']
    parent=params(plan['parent']);initial=params(plan['initial_parent'])
    incumbent=[k for k in parent if k.startswith(('hidden_blocks.','output.'))]
    assert len(incumbent)==8 and sum(parent[k].numel() for k in incumbent)==384513
    screens=[];ranges=[]
    for step,seed in zip(plan['save_steps'],plan['screen_seeds']):
        candidate=plan['output']+f'/checkpoint_step_{step}';w=params(candidate)
        assert int(w['training_step'])==step and int(w['input_size'])==1010 and int(w['tensor_version'])==2
        assert bytes(w['architecture'].tolist()).decode()=='frozen_residual'
        assert all(torch.isfinite(v).all() for v in w.values())
        assert all(torch.equal(parent[k],w[k]) for k in incumbent)
        assert all(not torch.equal(initial[k],w[k]) for k in initial if k.startswith('frozen_correction.'))
        audit=read(OUT/f'checkpoint_{step}.audit.json');assert audit['model_sha256']==sha(candidate+'.model')
        result=match(plan,f'frozen_residual_v2_screen_step_{step}',candidate,plan['parent'],plan['screen_games'],seed)
        screens.append(dict(step=step,candidate=candidate,result=result));ranges.append((seed,seed+plan['screen_games']))
    selected=max(screens,key=lambda s:(s['result']['score'],-s['step']))
    gate=selected['result']['ci95'][0]>.5
    selected=dict(**selected,confirmation_gate_passed=gate)
    # The frozen driver annotates the selected entry in its screens list too.
    expected_screens=[selected if s['step']==selected['step'] else s for s in screens]
    assert expected_screens==complete['screens']
    assert selected==read(OUT/'selected.json')==complete['selected']
    confirmation=None;fields=[]
    if gate:
        confirmation=match(plan,'frozen_residual_v2_confirmation',selected['candidate'],plan['parent'],plan['confirmation_games'],plan['confirmation_seed'])
        ranges.append((plan['confirmation_seed'],plan['confirmation_seed']+plan['confirmation_games']))
        if confirmation['ci99'][0]>.5:
            for field in plan['fields']:
                result=match(plan,'frozen_residual_v2_field_'+field['name'],selected['candidate'],field['opponent'],plan['screen_games'],field['seed'])
                fields.append(dict(**field,result=result));ranges.append((field['seed'],field['seed']+plan['screen_games']))
    assert confirmation==complete['confirmation'] and fields==complete['fields']
    primary=confirmation is not None and confirmation['ci99'][0]>.5
    success=primary and len(fields)==2 and all(f['result']['ci99'][1]>=.5 for f in fields)
    assert primary==complete['primary_confirmed'] and success==complete['registered_strength_requirements_met']
    ranges.sort();assert all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:]))
    archive=read(OUT/'experiment_archive.json');assert len(archive['files'])==archive['verified_artifacts']
    for source,item in archive['files'].items():assert sha(source)==sha(item['archive_path'])==item['sha256'],source
    result=dict(verified_artifacts=archive['verified_artifacts'],incumbent_tensors_exact=8,incumbent_elements_exact=384513,
                independently_recomputed_screens=screens,confirmation=confirmation,fields=fields,
                registered_strength_requirements_met=success,seed_ranges=ranges,
                scope='Original registered inputs, checkpoint tensors, fresh raw-game statistics, fixed selection and conditional gates independently reconciled. No deployment.')
    target=OUT/'completion_audit.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(verified_artifacts=result['verified_artifacts'],registered_strength_requirements_met=success)))

if __name__=='__main__':main()
