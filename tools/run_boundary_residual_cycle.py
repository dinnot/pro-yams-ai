#!/usr/bin/env python3
"""Registered standard self-play experiment with additive directional DP features."""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import torch

OUT=Path('logs/exploration_1v1/boundary_residual_v1')
LOG=OUT.parent


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    assert not Path(p).exists(),p
    Path(p).write_text(json.dumps(d,indent=2)+'\n')
def status(phase,**details):
    (OUT/'status.json').write_text(json.dumps(dict(phase=phase,**details),indent=2)+'\n')
    print(phase,json.dumps(details),flush=True)
def run(command,name):
    write(OUT/f'{name}.command.json',command)
    with (OUT/f'{name}.log').open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
def weights(stem):return {k:v.detach() for k,v in torch.jit.load(stem+'.model',map_location='cpu').named_parameters()}


def checkpoint(plan,step):
    stem=plan['output']+f'/checkpoint_step_{step}';w=weights(stem);parent=weights(plan['parent']);initial=weights(plan['initial_parent'])
    assert int(w['training_step'])==step and int(w['input_size'])==1082 and int(w['tensor_version'])==6
    assert bytes(w['architecture'].tolist()).decode()=='boundary_residual'
    assert all(torch.isfinite(v).all() for v in w.values())
    keys=[k for k in parent if k.startswith(('hidden_blocks.','output.'))]
    assert all(torch.equal(w[k],parent[k]) for k in keys)
    changes={k:float((w[k]-initial[k]).abs().max()) for k in initial if k.startswith('boundary_gate.')}
    assert changes['boundary_gate.0.weight']>0 and changes['boundary_gate.2.weight']>0
    write(OUT/f'checkpoint_{step}.audit.json',dict(checkpoint=stem,step=step,incumbent_exact=True,
        residual_max_parameter_changes=changes,model_sha256=sha(stem+'.model')))
    return stem


def match(plan,candidate,opponent,games,seed,name):
    report=LOG/(name+'.json')
    command=[plan['evaluator'],'--a',candidate,'--b',opponent,'--games',str(games),'--seed',str(seed),
             '--device','cuda','--workers','12','--cohort','16','--verify-reference','32','--out',str(report)]
    locked=dict(command=command,expected=dict(a=[candidate],b=[opponent],games=games,seed_start=seed,device='cuda',workers=12,cohort=16),
                file_sha256={candidate+'.model':sha(candidate+'.model'),opponent+'.model':sha(opponent+'.model'),plan['evaluator']:sha(plan['evaluator'])})
    write(OUT/(name+'.lock.json'),locked);run(command,name)
    native=read(report)
    for k,v in locked['expected'].items():assert native[k]==v,k
    assert native['complete'] and native['max_reference_value_error']<=1e-5
    assert native['lucky_yams'] is True and native['dp_mode']=='real'
    for p,h in locked['file_sha256'].items():assert sha(p)==h,p
    result=json.loads(subprocess.check_output(['python3','tools/analyze_policy_match.py',str(report)],text=True))
    write(LOG/(name+'.analysis.json'),result);return result


def main():
    torch.set_num_threads(2);plan=read(OUT/'experiment_plan.json')
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    write(OUT/'execution.json',dict(pid=os.getpid(),command=['python3','tools/run_boundary_residual_cycle.py']))
    status('training',steps=plan['steps'])
    run(plan['training_command'],'training')
    with Path(plan['training_csv']).open() as f:curve=list(csv.DictReader(f))
    assert max(int(r['step']) for r in curve)==plan['steps'] and all(math.isfinite(float(r['loss'])) for r in curve)
    screens=[]
    for step,seed in zip(plan['save_steps'],plan['screen_seeds']):
        candidate=checkpoint(plan,step);status('screening',step=step)
        result=match(plan,candidate,plan['parent'],plan['screen_games'],seed,f'boundary_residual_v1_screen_step_{step}')
        screens.append(dict(step=step,candidate=candidate,result=result))
    selected=dict(max(screens,key=lambda x:(x['result']['score'],-x['step'])))
    selected['confirmation_gate_passed']=selected['result']['ci95'][0]>.5;write(OUT/'selected.json',selected)
    confirmation=None;fields=[]
    if selected['confirmation_gate_passed']:
        status('confirming',step=selected['step'])
        confirmation=match(plan,selected['candidate'],plan['parent'],100000,plan['confirmation_seed'],'boundary_residual_v1_confirmation')
        if confirmation['ci99'][0]>.5:
            for field in plan['fields']:
                status('field_check',name=field['name'])
                result=match(plan,selected['candidate'],field['opponent'],plan['screen_games'],field['seed'],'boundary_residual_v1_field_'+field['name'])
                fields.append(dict(**field,result=result))
    primary=confirmation is not None and confirmation['ci99'][0]>.5
    result=dict(screens=screens,selected=selected,confirmation=confirmation,fields=fields,
        primary_confirmed=primary,registered_strength_requirements_met=primary and len(fields)==2 and all(f['result']['ci99'][1]>=.5 for f in fields),
        last_training_row=curve[-1],scope='Registered standard historical-opponent self-play with frozen Sweep and boundary-only correction. Exact incumbent tensors and learned branch checked at each screened save. No deployment.')
    write(OUT/'complete.json',result)
    files=[Path(p) for p in plan['file_sha256']]
    files += [p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.log'] and p.name not in ('driver.log','status.json')]
    files += list(LOG.glob('boundary_residual_v1_screen_step_*.*'))+list(LOG.glob('boundary_residual_v1_confirmation.*'))+list(LOG.glob('boundary_residual_v1_field_*.*'))
    files += [Path(plan['training_csv'])]
    for step in plan['save_steps']:files.append(Path(plan['output']+f'/checkpoint_step_{step}.model'))
    folder=OUT/'frozen_experiment';folder.mkdir(exist_ok=True);records={}
    for i,p in enumerate(dict.fromkeys(files)):
        target=folder/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    write(OUT/'experiment_archive.json',dict(verified_artifacts=len(records),files=records))
    status('complete',registered_strength_requirements_met=result['registered_strength_requirements_met'])


if __name__=='__main__':main()
