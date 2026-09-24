#!/usr/bin/env python3
"""Validate a frozen incumbent and trainable correction using standard self-play."""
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


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    assert not Path(p).exists(),p
    Path(p).write_text(json.dumps(d,indent=2)+'\n')
def run(command,name):
    write(OUT/f'{name}.command.json',command)
    print('Starting',name,flush=True)
    with (OUT/f'{name}.log').open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Completed',name,flush=True)
def weights(stem):return {k:v.detach() for k,v in torch.jit.load(stem+'.model',map_location='cpu').named_parameters()}


def main():
    torch.set_num_threads(2);plan=read(OUT/'validation_plan.json')
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    write(OUT/'validation_execution.json',dict(pid=os.getpid(),command=['python3','tools/validate_boundary_residual_v1.py'],source_sha256=sha(__file__)))
    migrated=[]
    for i,parent in enumerate(plan['models']):
        target=plan['initial_parent'] if i==0 else plan['smoke_output']+f'/checkpoint_step_{i-1}'
        run([plan['migration_binary'],'--parent',parent,'--out',target,'--states',str(OUT/'identity_states.f32'),
             '--seed',str(plan['initialization_seed']+i)],f'migrate_{i}')
        report=read(target+'.migration.json');assert report['maximum_probability_delta']==0 and report['copied_parent_exactly'] and report['initial_correction_zero'] and report['parent_parameters']==384513 and report['added_parameters']==9608
        original,added=weights(parent),weights(target)
        keys=[k for k in original if k.startswith(('hidden_blocks.','output.'))]
        assert all(torch.equal(original[k],added[k]) for k in keys)
        assert all(torch.isfinite(v).all() for v in added.values())
        assert added['boundary_gate.2.weight'].count_nonzero()==0 and added['boundary_gate.2.bias'].count_nonzero()==0
        migrated.append(target)
    reports=[]
    for name,binary,candidate in [('identity_new',plan['evaluator'],plan['initial_parent']),('identity_legacy',plan['legacy_evaluator'],plan['models'][0])]:
        output=OUT/(name+'.json')
        run([binary,'--a',candidate,'--b',plan['models'][0],'--games','512','--seed',str(plan['identity_seed']),
             '--device','cuda','--workers','12','--cohort','16','--verify-reference','32','--out',str(output)],name)
        r=read(output);assert r['complete'] and r['games']==512 and r['device']=='cuda'
        assert r['max_reference_value_error']<=1e-5
        reports.append(output)
    assert Path(str(reports[0])+'.games.csv').read_bytes()==Path(str(reports[1])+'.games.csv').read_bytes()
    for key in ['reference_margin_mismatches','max_reference_value_error','verified_reference_games']:
        assert read(reports[0])[key]==read(reports[1])[key],key
    cpu_reports=[]
    for name,binary,candidate in [('identity_cpu_new',plan['evaluator'],plan['initial_parent']),('identity_cpu_legacy',plan['legacy_evaluator'],plan['models'][0])]:
        output=OUT/(name+'.json')
        run([binary,'--a',candidate,'--b',plan['models'][0],'--games','32','--seed',str(plan['identity_seed']),
             '--device','cpu','--workers','1','--cohort','1','--out',str(output)],name)
        cpu_reports.append(output)
    assert Path(str(cpu_reports[0])+'.games.csv').read_bytes()==Path(str(cpu_reports[1])+'.games.csv').read_bytes()
    run([plan['training_binary'],'--mode','train','--config',plan['smoke_config'],'--checkpoint',plan['initial_parent'],
         '--seed',str(plan['smoke_seed'])],'standard_smoke')
    original=weights(plan['models'][0]);initial=weights(plan['initial_parent']);snapshots=[]
    base_keys=[k for k in original if k.startswith(('hidden_blocks.','output.'))]
    correction_keys=[k for k in initial if k.startswith('boundary_gate.')]
    for step in [64,128]:
        stem=plan['smoke_output']+f'/checkpoint_step_{step}';w=weights(stem)
        assert int(w['training_step'])==step and int(w['input_size'])==1082 and int(w['tensor_version'])==6
        assert all(torch.isfinite(v).all() for v in w.values())
        assert all(torch.equal(w[k],original[k]) for k in base_keys)
        movement={k:float((w[k]-initial[k]).abs().max()) for k in correction_keys}
        assert movement['boundary_gate.0.weight']>0 and movement['boundary_gate.2.weight']>0
        snapshots.append(dict(step=step,parent_exact=True,residual_max_updates=movement,model_sha256=sha(stem+'.model')))
    with Path('logs/exploration_1v1/boundary_residual_v1_smoke/training_log.csv').open() as f:curve=list(csv.DictReader(f))
    assert max(int(r['step']) for r in curve)==128 and all(math.isfinite(float(r['loss'])) for r in curve)
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    result=dict(scope=plan['scope'],migrated_models=migrated,identity_games=512,
        identity_csv_sha256=sha(str(reports[0])+'.games.csv'),smoke_snapshots=snapshots,
        trained_steps=128,last_training_row=curve[-1],playing_strength_demonstrated=False)
    write(OUT/'validation.complete.json',result)
    files=[Path(p) for p in plan['file_sha256']]+[Path(__file__).resolve()]
    files += [p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.log','.csv'] and p.name!='validation_driver.log']
    for stem in migrated+[plan['smoke_output']+'/checkpoint_step_64',plan['smoke_output']+'/checkpoint_step_128']:
        files += [Path(stem+suffix) for suffix in ['.model','.optimizer'] if Path(stem+suffix).exists()]
        if Path(stem+'.migration.json').exists():files.append(Path(stem+'.migration.json'))
    folder=OUT/'frozen_validation';folder.mkdir(exist_ok=True);records={}
    for i,p in enumerate(dict.fromkeys(files)):
        target=folder/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    write(OUT/'validation_archive.json',dict(verified_artifacts=len(records),files=records))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
