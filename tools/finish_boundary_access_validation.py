#!/usr/bin/env python3
"""Finish validation after explicitly diagnosing non-bit-exact GPU padding."""
import csv
import json
import math
import os
import shutil
from pathlib import Path
import torch
from validate_boundary_access_v1 import OUT,read,sha,write,run,weights

def main():
    torch.set_num_threads(2);plan=read(OUT/'validation_plan.json');recovery=read(OUT/'validation_recovery_plan.json')
    for mapping in (plan['file_sha256'],recovery['file_sha256']):
        for p,h in mapping.items():assert sha(p)==h,p
    write(OUT/'validation_recovery_execution.json',dict(pid=os.getpid(),command=['python3','tools/finish_boundary_access_validation.py']))
    # Numerical acceptance replaces the failed trajectory-bit-identity gate;
    # the original failure and every compared record remain immutable.
    for a,b in [('diagnostic_original_in_new','identity_cuda_legacy'),('diagnostic_expanded_all_reference','identity_cuda_new'),('diagnostic_cpu_new','diagnostic_cpu_legacy')]:
        assert (OUT/(a+'.json.games.csv')).read_bytes()==(OUT/(b+'.json.games.csv')).read_bytes()
    with (OUT/'identity_cuda_new.json.games.csv').open() as f:new=list(csv.DictReader(f))
    with (OUT/'identity_cuda_legacy.json.games.csv').open() as f:old=list(csv.DictReader(f))
    differences=[i for i,(a,b) in enumerate(zip(new,old)) if a!=b];assert len(new)==len(old)==512
    numerical=read(OUT/'gpu_migration_probe.json');assert numerical['device']=='cuda' and numerical['rows']==4096
    assert [r['batch'] for r in numerical['fp32']]==[1,16,64,256,1024]
    assert all(r['max_probability_difference']<=1e-5 and r['zero_tail_difference']==0 for r in numerical['fp32'])
    assert numerical['fp64_max_probability_difference']<=1e-10
    migrated=[]
    for i,parent in enumerate(plan['models']):
        target=plan['initial_parent'] if i==0 else plan['smoke_output']+f'/checkpoint_step_{i-1}'
        r=read(target+'.migration.json');assert r['max_cpu_fp32_probability_difference']<=1e-5 and r['max_cpu_fp64_probability_difference']<=1e-10 and r['reload_max_difference']==0
        original,w=weights(parent),weights(target)
        assert int(w['input_size'])==1082 and int(w['tensor_version'])==6
        assert torch.equal(original['hidden_blocks.0.weight'],w['hidden_blocks.0.weight'][:,:986])
        assert w['hidden_blocks.0.weight'][:,986:].count_nonzero()==0
        for k,v in original.items():
            if k.startswith(('hidden_blocks.','output.')) and k!='hidden_blocks.0.weight':assert torch.equal(v,w[k]),k
        migrated.append(target)
    run([plan['training_binary'],'--mode','train','--config',plan['smoke_config'],'--checkpoint',plan['initial_parent'],'--seed',str(plan['smoke_seed'])],'standard_smoke')
    snapshots=[]
    for step in (64,128):
        stem=plan['smoke_output']+f'/checkpoint_step_{step}';w=weights(stem)
        assert int(w['training_step'])==step and int(w['tensor_version'])==6 and int(w['input_size'])==1082
        assert all(torch.isfinite(v).all() for v in w.values())
        extra=w['hidden_blocks.0.weight'][:,1010:];assert extra.count_nonzero()>0
        snapshots.append(dict(step=step,boundary_weight_max_change=float(extra.abs().max()),nonzero_boundary_weights=int(extra.count_nonzero()),model_sha256=sha(stem+'.model')))
    with Path(plan['smoke_csv']).open() as f:curve=list(csv.DictReader(f))
    assert int(curve[-1]['step'])==128 and all(math.isfinite(float(r['loss'])) for r in curve)
    for mapping in (plan['file_sha256'],recovery['file_sha256']):
        for p,h in mapping.items():assert sha(p)==h,p
    result=dict(scope=recovery['scope'],original_exact_gpu_record_gate_passed=False,gpu_record_difference_indices=differences,
        original_model_new_binary_records_exact=True,expanded_gpu_run_reproduced=True,cpu32_records_exact=True,
        native_gpu_numerical_audit=numerical,migrated_models=migrated,smoke_snapshots=snapshots,last_training_row=curve[-1],
        playing_strength_demonstrated=False,validation_recovery_plan_sha256=sha(OUT/'validation_recovery_plan.json'))
    write(OUT/'validation_recovery.complete.json',result)
    paths=[Path(p) for mapping in (plan['file_sha256'],recovery['file_sha256']) for p in mapping]
    paths += [p for p in OUT.iterdir() if p.is_file() and p.suffix in ('.json','.log','.csv') and p.name!='validation_recovery_driver.log']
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
