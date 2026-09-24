#!/usr/bin/env python3
"""Resume fixed strength screens after allowing three disabled save-metadata fields."""
import json
import os
from pathlib import Path
import shutil
import traceback
import numpy as np
import torch
from evaluate_long_trace_selfplay import digest, read, verify_files, write_once
from run_broad_pairs_cycle import LOG, PLAN, status, evaluate


def audit(plan, step):
    torch.set_num_threads(2)
    candidate = plan['output']+f'/checkpoint_step_{step}'
    def params(stem):
        return {k:v.detach() for k,v in torch.jit.load(stem+'.model',map_location='cpu').named_parameters()}
    p, old = params(candidate), params(plan['parent'])
    additions = {'auxiliary_duel_weight','margin_distribution_targets','unclipped_regression_targets'}
    assert p.keys()-old.keys() == additions and not old.keys()-p.keys()
    assert all(float(p[key]) == 0 for key in additions)
    assert all(torch.isfinite(value).all() for value in p.values())
    assert int(p['training_step']) == step and int(p['input_size']) == 986 and int(p['tensor_version']) == 1
    keys = {k for k in p if k.startswith(('hidden_blocks.','output.'))}
    assert keys == {k for k in old if k.startswith(('hidden_blocks.','output.'))}
    assert all(p[key].shape == old[key].shape for key in keys)
    movement = max(float((p[key]-old[key]).abs().max()) for key in keys)
    assert movement > 0
    x = torch.from_numpy(np.fromfile(plan['anchors']+'/states.f32',dtype='<f4',count=512*986).reshape(512,986))
    def forward(weights):
        h = x
        for i in range(int(weights['hidden_layers'])):
            h = torch.nn.functional.linear(h,weights[f'hidden_blocks.{2*i}.weight'],weights[f'hidden_blocks.{2*i}.bias']).relu()
        return torch.nn.functional.linear(h,weights['output.weight'],weights['output.bias']).sigmoid()
    current, initial = forward(p), forward(old)
    assert torch.isfinite(current).all() and ((current >= 0) & (current <= 1)).all()
    result = dict(candidate=candidate, step=step, max_weight_update=movement,
        sampled_preservation_rms=float((current-initial).square().mean().sqrt()),
        added_disabled_metadata=sorted(additions),
        file_sha256={candidate+s:digest(candidate+s) for s in ('.model','.optimizer')},
        correction_sha256=digest(LOG/'broad_pairs_evaluation_recovery_plan.json'),
        scope='Numerical health on 512 fixed ordinary positions; not strength evidence.')
    write_once(LOG/f'broad_pairs_step_{step}_audit.json', result)
    return candidate


def main():
    plan = read(PLAN)
    verify_files(plan['file_sha256'])
    recovery = read(LOG/'broad_pairs_evaluation_recovery_plan.json')
    verify_files(recovery['file_sha256'])
    write_once(LOG/'broad_pairs_evaluation_recovery_driver.json',dict(pid=os.getpid(),
        recovery_plan_sha256=digest(LOG/'broad_pairs_evaluation_recovery_plan.json')))
    protocol = read(Path(plan['output'])/'training_protocol.json')
    for key,value in dict(root_mean_target='frozen_parent',steps=10000,roots=16384,
            roots_per_batch=64,anchor_batch=4096,seed=plan['training_seed'],
            learning_rate=plan['learning_rate'],save_steps=plan['save_steps'],device='cuda',
            parent=plan['parent'],fresh_optimizer=True).items():
        assert protocol[key] == value, key
    assert read(Path(plan['output'])/'complete.json')['complete']
    assert {r['step'] for r in read(Path(plan['output'])/'validation_curve.json')} == {0,2000,10000}
    data_hashes = read(LOG/'broad_pairs_training_lock.json')['file_sha256']
    verify_files(data_hashes)
    results = []
    for step,seed in zip(plan['save_steps'],plan['screen_seeds']):
        candidate = audit(plan,step)
        result = evaluate(plan,f'broad_pairs_screen_step_{step}',candidate,plan['parent'],plan['screen_games'],seed)
        results.append(dict(step=step,candidate=candidate,result=result))
    selected = max(results,key=lambda r:(r['result']['score'],-r['step']))
    gate = selected['result']['ci95'][0] > .5
    write_once(LOG/'broad_pairs_selected_candidate.json',dict(**selected,confirmation_gate_passed=gate))
    confirmation = None
    fields = []
    if gate:
        confirmation = evaluate(plan,'broad_pairs_confirmation',selected['candidate'],plan['parent'],
            plan['confirmation_games'],plan['confirmation_seed'])
        if confirmation['ci99'][0] > .5:
            for field in plan['fields']:
                fields.append(evaluate(plan,field['name'],selected['candidate'],field['opponent'],plan['screen_games'],field['seed']))
    verify_files(plan['file_sha256']); verify_files(recovery['file_sha256']); verify_files(data_hashes)
    hashes = {**plan['file_sha256'],**recovery['file_sha256']}
    for p in LOG.glob('broad_pairs*'):
        if p.is_file() and p.name not in ('broad_pairs_status.json','broad_pairs_evaluation_recovery.log'):
            hashes[str(p)] = digest(p)
    for p in Path(plan['output']).glob('*'):
        if p.is_file(): hashes[str(p)] = digest(p)
    archive = LOG/'frozen_broad_pairs_artifacts'
    mapping = {}
    for source,expected in hashes.items():
        destination = archive/('absolute/'+source.lstrip('/') if Path(source).is_absolute() else source)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
        assert digest(destination) == expected
        mapping[source] = str(destination)
    write_once(LOG/'broad_pairs_frozen_archive.json',dict(root=str(archive),verified_artifacts=len(hashes),
        file_sha256=hashes,archive_paths=mapping))
    complete = dict(selected=selected,confirmation_ran=gate,
        confirmed_improvement=bool(confirmation and confirmation['ci99'][0] > .5),
        field_checks_passed=bool(len(fields)==2 and all(r['ci99'][1] >= .5 for r in fields)),
        evaluation_recovery_plan_sha256=digest(LOG/'broad_pairs_evaluation_recovery_plan.json'))
    write_once(LOG/'broad_pairs_cycle.complete.json',complete)
    status('complete',**complete)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (LOG/'broad_pairs_evaluation_recovery.failure.txt').open('a') as f:
            traceback.print_exc(file=f)
        status('failed',diagnostic=str(LOG/'broad_pairs_evaluation_recovery.failure.txt'))
        raise
