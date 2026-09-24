#!/usr/bin/env python3
"""Resume validated capture after correcting the original identity reference configuration."""
import copy
import json
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from evaluate_long_trace_selfplay import read, write_once, digest, verify_files
from run_margin_outcome_cycle import run_logged, refresh

ROOT=Path(__file__).resolve().parents[1];LOG=Path('logs/exploration_1v1')
def main():
    path=LOG/'broad_pairs_validation_plan.json';plan=read(path);verify_files(plan['file_sha256'])
    correction=read(LOG/'broad_pairs_identity_correction.json');verify_files(correction['file_sha256'])
    fix=read(LOG/'broad_pairs_rollout_verifier_fix.json');verify_files(fix['file_sha256'])
    plan['rollout_binary']=fix['rollout_binary']
    write_once(LOG/'broad_pairs_validation_recovery_driver_v3.json',dict(pid=os.getpid(),plan_sha256=digest(path)))
    reference=read(LOG/'broad_pairs_same_model_reference.json')
    assert reference['a']==reference['b']==[plan['parent']] and reference['device']=='cuda'
    assert reference['games']==512 and reference['seed_start']==3190000000 and reference['cohort']==16
    assert digest(LOG/'broad_pairs_same_model_reference.json.games.csv')==correction['matching_csv_sha256']
    report=read(LOG/'broad_pairs_validation_capture.json')
    assert report['capture_only'] and report['device']=='cuda' and report['verified_reference_games']==32
    assert digest(LOG/'broad_pairs_validation_capture.json.games.csv')==correction['matching_csv_sha256']
    roots=read(LOG/'broad_pairs_validation_capture.json.decisions.json')
    assert len(roots)>=16 and len({r['game_seed'] for r in roots})==len(roots)
    rng=random.Random(plan['selection_seed']);selected=[]
    for root in sorted(roots,key=lambda r:r['game_seed']):
        assert root['selection']=='first_eligible_at_or_after_stratified_turn' and root['changed'] is False
        native=[a for a in root['alternatives'] if a['request_index']==root['native_request']]
        others=[a for a in root['alternatives'] if a['request_index']!=root['native_request']]
        assert len(native)==1 and others
        selected.append({**root,'alternatives':[native[0],rng.choice(others)]})
    positions=LOG/'broad_pairs_validation_positions.json';write_once(positions,selected)
    labels=LOG/'broad_pairs_validation_labels_v2.json'
    lock=dict(parent=plan['parent'],positions=str(positions),rollouts_per_action=4,seed_start=plan['rollout_seed'],
        workers=12,device='cuda',cohort=16,max_batch=4096,control_coefficient=1.,
        file_sha256={str(positions):digest(positions),plan['parent']+'.model':digest(plan['parent']+'.model'),
                     plan['rollout_binary']:digest(plan['rollout_binary'])})
    lock_path=LOG/'broad_pairs_validation_labels_v2_lock.json';write_once(lock_path,lock)
    run_logged([plan['rollout_binary'],'--positions',str(positions),'--parent',plan['parent'],
        '--rollouts','4','--seed',str(plan['rollout_seed']),'--workers','12','--device','cuda',
        '--cohort','16','--max-batch','4096','--out',str(labels)],'broad_pairs_validation_labels_v2')
    run_logged(['python3','tools/audit_broad_pair_rollouts.py',str(labels),'--lock',str(lock_path)],'broad_pairs_validation_labels_v2_audit')
    data=read(labels)
    # Synthetic metamorphic fixture: common label shifts must not change a
    # paired-only loss when each root mean is anchored to the frozen parent.
    shifted=copy.deepcopy(data)
    for i,root in enumerate(shifted['results']):
        for action in root['actions']:action['adjusted_score']+=.25 if i%2 else -.25
    shifted['synthetic_test_fixture']='Per-root common label shifts; not empirical rollout estimates.'
    shifted_path=LOG/'broad_pairs_shifted_fixture.json';write_once(shifted_path,shifted)
    shutil.copyfile(str(labels)+'.afterstates.f32',str(shifted_path)+'.afterstates.f32')
    outputs=[]
    for name,source in [('broad_pairs_smoke',labels),('broad_pairs_shifted_smoke',shifted_path)]:
        out='checkpoints/exploration_1v1/'+name;outputs.append(out)
        run_logged([plan['trainer_binary'],'--branch-report',str(source),'--anchor-data',plan['anchor_fixture'],
            '--parent',plan['parent'],'--out',out,'--device','cuda','--steps','2','--roots-per-batch','8',
            '--anchor-batch','128','--lr','.00001','--seed',str(plan['training_seed']),'--save-steps','1,2'],name)
        assert read(Path(out)/'training_protocol.json')['root_mean_target']=='frozen_parent'
        assert read(Path(out)/'complete.json')['complete']
    torch.set_num_threads(2)
    def parameters(stem):return dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
    parent=parameters(plan['parent']);models=[parameters(out+'/checkpoint_step_2') for out in outputs]
    differences=[];movement=[]
    for key,value in models[0].items():
        assert torch.isfinite(value).all() and torch.isfinite(models[1][key]).all()
        if key.startswith(('hidden_blocks.','output.')):
            differences.append(float((value-models[1][key]).abs().max()))
            movement.append(float((value-parent[key]).abs().max()))
    assert max(differences)<2e-6 and max(movement)>1e-7
    result=dict(captured_roots=len(roots),paired_roots=len(selected),continuations=data['continuations'],
        engine_tape_replays=data['source_games_verified'],reference_continuations=data['reference_continuations_verified'],
        identity_csv_sha256=correction['matching_csv_sha256'],identity_reference='ordinary evaluator with original Sweep-v1 on both sides',max_parameter_difference_under_common_label_shift=max(differences),
        max_parameter_update=max(movement),label_report=str(labels),verifier_fix_sha256=digest(LOG/'broad_pairs_rollout_verifier_fix.json'),scope='Implementation/identity/metamorphic checks only; no broad-data training or strength result.')
    verify_files(plan['file_sha256']);verify_files(correction['file_sha256']);verify_files(fix['file_sha256']);write_once(LOG/'broad_pairs_validation_cycle.complete.json',result)
    refresh();print(json.dumps(result),flush=True)
if __name__=='__main__':main()
