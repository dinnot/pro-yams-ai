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

OUT=Path('logs/exploration_1v1/frozen_residual')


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
    recovery=read(OUT/'identity_recovery.complete.json')
    for p,h in recovery['file_sha256'].items():assert sha(p)==h,p
    assert recovery['exact_gpu_records']==512 and recovery['exact_cpu_records']==32
    write(OUT/'validation_recovery_execution.json',dict(pid=os.getpid(),command=['python3','tools/finish_frozen_residual_validation.py'],source_sha256=sha(__file__)))
    migrated=[plan['initial_parent']]+[plan['smoke_output']+f'/checkpoint_step_{i}' for i in range(5)]
    for parent,target in zip(plan['models'],migrated):
        original,added=weights(parent),weights(target)
        assert read(target+'.migration.json')['maximum_probability_delta']==0
        assert all(torch.equal(v,added[k]) for k,v in original.items() if k.startswith(('hidden_blocks.','output.')))
        assert added['frozen_correction.4.weight'].count_nonzero()==0 and added['frozen_correction.4.bias'].count_nonzero()==0
    reports=[OUT/'identity_new.json',OUT/'identity_legacy.json']
    run([plan['training_binary'],'--mode','train','--config',plan['smoke_config'],'--checkpoint',plan['initial_parent'],
         '--seed',str(plan['smoke_seed'])],'standard_smoke')
    original=weights(plan['models'][0]);initial=weights(plan['initial_parent']);snapshots=[]
    base_keys=[k for k in original if k.startswith(('hidden_blocks.','output.'))]
    correction_keys=[k for k in initial if k.startswith('frozen_correction.')]
    for step in [64,128]:
        stem=plan['smoke_output']+f'/checkpoint_step_{step}';w=weights(stem)
        assert int(w['training_step'])==step and int(w['input_size'])==986 and int(w['tensor_version'])==1
        assert all(torch.isfinite(v).all() for v in w.values())
        assert all(torch.equal(w[k],original[k]) for k in base_keys)
        movement={k:float((w[k]-initial[k]).abs().max()) for k in correction_keys}
        assert movement['frozen_correction.0.weight']>0 and movement['frozen_correction.4.weight']>0
        snapshots.append(dict(step=step,parent_exact=True,residual_max_updates=movement,model_sha256=sha(stem+'.model')))
    with Path('logs/exploration_1v1/frozen_residual_smoke/training_log.csv').open() as f:curve=list(csv.DictReader(f))
    assert max(int(r['step']) for r in curve)==128 and all(math.isfinite(float(r['loss'])) for r in curve)
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    result=dict(scope=plan['scope'],migrated_models=migrated,identity_games=512,
        identity_csv_sha256=sha(str(reports[0])+'.games.csv'),smoke_snapshots=snapshots,
        trained_steps=128,last_training_row=curve[-1],playing_strength_demonstrated=False)
    write(OUT/'validation.complete.json',result)
    files=[Path(p) for p in plan['file_sha256']]+[Path(__file__).resolve()]
    files += [p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.log','.csv'] and p.name not in ['validation_driver.log','validation_recovery_driver.log']]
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
