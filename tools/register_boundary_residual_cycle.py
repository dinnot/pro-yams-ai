#!/usr/bin/env python3
"""Freeze the validated frozen-incumbent architecture's first strength recipe."""
import hashlib
import json
import shutil
from pathlib import Path

OUT=Path('logs/exploration_1v1/boundary_residual_v1')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

assert not (OUT/'experiment_plan.json').exists()
validation=read(OUT/'validation_audit.json')
assert validation['exact_incumbent_parameter_tensors']==8
for p,item in read(OUT/'validation_archive.json')['files'].items():
    assert sha(p)==item['sha256'] and sha(item['archive_path'])==item['sha256'],p
snapshot=read(OUT/'source_snapshot_manifest.json')['files']
for p,item in snapshot.items():assert sha(p)==sha(item['archive_path'])==item['sha256'],p
output=Path('checkpoints/exploration_1v1/boundary_residual_v1_selfplay')
assert not output.exists();output.mkdir()
history=[]
for i in range(5):
    source=Path(f'checkpoints/exploration_1v1/boundary_residual_v1_smoke/checkpoint_step_{i}.model')
    target=output/source.name;shutil.copy2(source,target);assert sha(source)==sha(target);history.append(str(target))
parent='checkpoints/endgame_pilot/sweep_v1/shell_155'
initial='checkpoints/exploration_1v1/boundary_residual_v1_init/parent'
config='config/exploration/boundary_residual_v1_selfplay.yaml'
binary='build-boundary-residual-v1/pro_yams_ai'
evaluator='build-boundary-residual-v1/src/tools/policy_match_1v1'
fields=[dict(name='sp10_500k',opponent='checkpoints/mlp-256/selfplay10/checkpoint_step_500000',seed=4380000000),
        dict(name='sweep_v2',opponent='checkpoints/endgame_pilot/sweep_v2_s3/shell_155',seed=4390000000)]
paths=[binary,evaluator,'build-boundary-residual-v1/CMakeCache.txt',config,parent+'.model',initial+'.model',
       'tools/register_boundary_residual_cycle.py','tools/run_boundary_residual_cycle.py','tools/analyze_policy_match.py']
paths+=history+[f['opponent']+'.model' for f in fields]
paths += [str(OUT/p) for p in ('validation_audit.json','validation_archive.json','validation.complete.json','validation_plan.json','build_plan.json','source_snapshot_manifest.json')]
paths += [item['archive_path'] for item in snapshot.values()]
plan=dict(parent=parent,initial_parent=initial,output=str(output),evaluator=evaluator,
    training_command=[binary,'--mode','train','--config',config,'--checkpoint',initial,'--seed','4340000000'],
    training_csv='logs/exploration_1v1/boundary_residual_v1_selfplay/training_log.csv',
    steps=10000,save_steps=[2000,10000],screen_games=16384,screen_seeds=[4350000000,4360000000],
    confirmation_games=100000,confirmation_seed=4370000000,fields=fields,
    selection='Highest score of two fixed screens; earlier save breaks ties. Selected two-sided95% lower>50% triggers fresh100k confirmation.',
    success='Fresh fixed100k primary99% lower>50% versus Sweep-v1, then both fixed16384 field checks without a99% upper<50%. Field gate is not proof of noninferiority.',
    hypothesis='Dedicated trainable capacity for boundary DP information may overcome weak use in ordinary dense finetuning. Exact zero correction without boundary features restricts unrelated drift. Combined outputs can still regress.',
    recipe='Standard TD-lambda .95/BCE, temperature .001, past opponents .2, five late SP10 models, fresh Adam1e-3, replay1M/batch8192/.041 updates per game,24 workers/3 coordinators/2048 slots. Frozen986x256x256x256x1 parent; trainable76x64x72 coefficient network dotted withDP72, zero final layer. V6native1082 interface, GroupG24 ignored, phase and parent logit and Mid/UpDown coefficients provide4 context scalars.9608 trainable parameters.',
    scope='One architecture and seed; not a matched causal comparison against the prior dense V6 arm. Same validated DP72. Original Sweep initialization, no smoke warm-start. Standard self-play pipeline. No deployment.',
    file_sha256={p:sha(p) for p in sorted(set(paths))})
(OUT/'experiment_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps(dict(registered_inputs=len(plan['file_sha256']),steps=plan['steps'],seed=4340000000)))
