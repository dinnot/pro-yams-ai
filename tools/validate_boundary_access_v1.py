#!/usr/bin/env python3
"""Migration, CUDA identity and standard-training validation for boundary DP inputs."""
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
import torch

OUT=Path('logs/exploration_1v1/boundary_access_v1')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    assert not Path(p).exists(),p
    Path(p).write_text(json.dumps(d,indent=2)+'\n')
def run(command,name):
    write(OUT/f'{name}.command.json',command);print('Starting',name,flush=True)
    with (OUT/f'{name}.log').open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Completed',name,flush=True)
def weights(stem):return dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())

def main():
    torch.set_num_threads(2);plan=read(OUT/'validation_plan.json')
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    write(OUT/'validation_execution.json',dict(pid=os.getpid(),command=['python3','tools/validate_boundary_access_v1.py']))
    migrated=[]
    for i,parent in enumerate(plan['models']):
        target=plan['initial_parent'] if i==0 else plan['smoke_output']+f'/checkpoint_step_{i-1}'
        run([plan['migration_binary'],'--parent',parent,'--out',target,'--width','256','--zero-branch',
             '--calibration',str(OUT/'identity_states.f32'),'--verification',str(OUT/'identity_states.f32'),
             '--seed',str(plan['initialization_seed']+i)],f'migrate_{i}')
        r=read(target+'.migration.json')
        assert r['max_cpu_fp32_probability_difference']<=1e-5 and r['max_cpu_fp64_probability_difference']<=1e-10 and r['reload_max_difference']==0
        old,w=weights(parent),weights(target)
        assert int(w['input_size'])==1082 and int(w['tensor_version'])==6 and int(w['hidden_width'])==256
        assert torch.equal(old['hidden_blocks.0.weight'],w['hidden_blocks.0.weight'][:,:986])
        assert w['hidden_blocks.0.weight'][:,986:].count_nonzero()==0
        for k,v in old.items():
            if k.startswith(('hidden_blocks.','output.')) and k!='hidden_blocks.0.weight':assert torch.equal(v,w[k]),k
        migrated.append(target)
    gpu=[];cpu=[]
    for device,games,collection in [('cuda',512,gpu),('cpu',32,cpu)]:
        for kind,binary,candidate in [('new',plan['evaluator'],plan['initial_parent']),('legacy',plan['legacy_evaluator'],plan['models'][0])]:
            name=f'identity_{device}_{kind}';report=OUT/(name+'.json')
            command=[binary,'--a',candidate,'--b',plan['models'][0],'--games',str(games),'--seed',str(plan['identity_seed']),
                     '--device',device,'--workers','12' if device=='cuda' else '1','--cohort','16' if device=='cuda' else '1']
            if device=='cuda':command+=['--verify-reference','32']
            command+=['--out',str(report)];run(command,name)
            r=read(report);assert r['complete'] and r['games']==games and r['device']==device
            if device=='cuda':assert r['max_reference_value_error']<=1e-5 and r['verified_reference_games']==32
            collection.append(report)
        assert Path(str(collection[0])+'.games.csv').read_bytes()==Path(str(collection[1])+'.games.csv').read_bytes(),device
    run([plan['training_binary'],'--mode','train','--config',plan['smoke_config'],'--checkpoint',plan['initial_parent'],
         '--seed',str(plan['smoke_seed'])],'standard_smoke')
    snapshots=[];initial=weights(plan['initial_parent'])
    for step in (64,128):
        stem=plan['smoke_output']+f'/checkpoint_step_{step}';w=weights(stem)
        assert int(w['training_step'])==step and int(w['input_size'])==1082 and int(w['tensor_version'])==6
        assert all(torch.isfinite(v).all() for v in w.values())
        change=float((w['hidden_blocks.0.weight'][:,1010:]-initial['hidden_blocks.0.weight'][:,1010:]).abs().max())
        assert change>0
        snapshots.append(dict(step=step,boundary_weight_max_change=change,
            nonzero_boundary_weights=int(w['hidden_blocks.0.weight'][:,1010:].count_nonzero()),model_sha256=sha(stem+'.model')))
    with Path(plan['smoke_csv']).open() as f:curve=list(csv.DictReader(f))
    assert int(curve[-1]['step'])==128 and all(math.isfinite(float(r['loss'])) for r in curve)
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    result=dict(scope=plan['scope'],migrated_models=migrated,cuda_identity_games=512,cpu_identity_games=32,
        cuda_identity_csv_sha256=sha(str(gpu[0])+'.games.csv'),smoke_snapshots=snapshots,last_training_row=curve[-1],playing_strength_demonstrated=False)
    write(OUT/'validation.complete.json',result)
    paths=[Path(p) for p in plan['file_sha256']]
    paths += [p for p in OUT.iterdir() if p.is_file() and p.suffix in ('.json','.log','.csv') and p.name!='validation_driver.log']
    for stem in migrated+[plan['smoke_output']+'/checkpoint_step_64',plan['smoke_output']+'/checkpoint_step_128']:
        paths += [Path(stem+s) for s in ('.model','.optimizer','.migration.json') if Path(stem+s).exists()]
    paths.append(Path(plan['smoke_csv']))
    folder=OUT/'frozen_validation';folder.mkdir();records={}
    for i,p in enumerate(dict.fromkeys(paths)):
        target=folder/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    write(OUT/'validation_archive.json',dict(verified_artifacts=len(records),files=records))
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
