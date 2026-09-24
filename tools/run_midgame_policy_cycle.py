#!/usr/bin/env python3
"""Run the registered direct paired-policy fit and fresh fixed strength tests."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback
import numpy as np
import torch
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once
from run_margin_outcome_cycle import run_logged, refresh
from audit_broad_pairs_generalization import predict

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'midgame_policy_experiment_plan.json'


def status(phase, **details):
    path = LOG/'midgame_policy_status.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(phase=phase,**details),indent=2)+'\n')
    temporary.replace(path)
    print(phase,json.dumps(details),flush=True)
    refresh()


def audit_checkpoint(plan,step):
    torch.set_num_threads(2)
    candidate = plan['output']+f'/checkpoint_step_{step}'
    def params(stem):
        return {k:v.detach() for k,v in torch.jit.load(stem+'.model',map_location='cpu').named_parameters()}
    p, old = params(candidate), params(plan['parent'])
    additions = {'auxiliary_duel_weight','margin_distribution_targets','unclipped_regression_targets'}
    assert p.keys()-old.keys() == additions and not old.keys()-p.keys()
    assert all(float(p[k]) == 0 for k in additions)
    assert int(p['training_step']) == step and int(p['input_size']) == 986 and int(p['tensor_version']) == 1
    assert all(torch.isfinite(v).all() for v in p.values())
    keys = [k for k in old if k.startswith(('hidden_blocks.','output.'))]
    assert all(p[k].shape == old[k].shape for k in keys)
    movement = max(float((p[k]-old[k]).abs().max()) for k in keys)
    assert movement > 0
    x = np.fromfile(plan['anchors']+'/states.f32',dtype='<f4',count=512*986).reshape(512,986)
    current,initial = predict(candidate,x),predict(plan['parent'],x)
    assert np.isfinite(current).all() and ((current >= 0)&(current <= 1)).all()
    result = dict(candidate=candidate,step=step,max_weight_update=movement,
        sampled_preservation_rms=float(np.sqrt(np.mean((current-initial)**2))),
        added_disabled_metadata=sorted(additions),
        file_sha256={candidate+s:digest(candidate+s) for s in ('.model','.optimizer')},
        scope='Numerical health only; no strength claim.')
    write_once(LOG/f'midgame_policy_step_{step}_audit.json',result)
    return candidate


def evaluate(plan,stem,candidate,opponent,games,seed):
    status('evaluating',match=stem,games=games)
    report_path = LOG/(stem+'.json')
    command = [plan['evaluator'],'--a',candidate,'--b',opponent,'--games',str(games),
        '--seed',str(seed),'--device','cuda','--workers','12','--cohort','16',
        '--verify-reference','32','--out',str(report_path)]
    paths = [candidate+'.model',opponent+'.model',plan['evaluator'],str(PLAN),__file__,'tools/analyze_policy_match.py']
    lock = dict(command=command,file_sha256={p:digest(p) for p in paths})
    write_once(LOG/(stem+'.lock.json'),lock)
    run_logged(command,stem)
    verify_files(lock['file_sha256'])
    report = read(report_path)
    for key,value in dict(a=[candidate],b=[opponent],games=games,seed_start=seed,device='cuda',
            workers=12,cohort=16,lucky_yams=True,dp_mode='real',verified_reference_games=32).items():
        assert report[key] == value,key
    result = json.loads(subprocess.check_output(['python3','tools/analyze_policy_match.py',str(report_path)],text=True))
    write_once(LOG/(stem+'.analysis.json'),result)
    print(stem,'score',result['score'],'99% CI',result['ci99'],flush=True)
    refresh()
    return result


def main():
    plan = read(PLAN)
    verify_files(plan['file_sha256'])
    write_once(LOG/'midgame_policy_cycle.lock.json',dict(pid=os.getpid(),plan_sha256=digest(PLAN)))
    status('training',steps=plan['steps'])
    command = [plan['trainer'],'--branch-report',plan['train_labels'],
        '--validation-report',plan['development_labels'],'--anchor-data',plan['anchors'],
        '--parent',plan['parent'],'--out',plan['output'],'--device','cuda','--steps',str(plan['steps']),
        '--roots-per-batch',str(plan['roots_per_batch']),'--anchor-batch',str(plan['anchor_batch']),
        '--lr',str(plan['learning_rate']),'--seed',str(plan['training_seed']),
        '--save-steps',','.join(map(str,plan['save_steps']))]
    run_logged(command,'midgame_policy_train',LOG/'midgame_policy_train.pid')
    protocol = read(Path(plan['output'])/'training_protocol.json')
    expected = dict(objective='paired_policy_reward_with_parent_kl',policy_temperature=.01,
        policy_reward_weight=1.,policy_kl_weight=.005,relative_weight=0.,root_mean_target='frozen_parent',
        root_mean_weight=2.5,preservation_weight=10.,parent=plan['parent'],steps=plan['steps'],
        roots=16384,roots_per_batch=plan['roots_per_batch'],anchor_batch=plan['anchor_batch'],
        learning_rate=plan['learning_rate'],seed=plan['training_seed'],save_steps=plan['save_steps'],
        fresh_optimizer=True,device='cuda')
    for key,value in expected.items(): assert protocol[key] == value,key
    assert read(Path(plan['output'])/'complete.json')['complete']
    curve = read(Path(plan['output'])/'training_curve.json')
    assert curve[-1]['step'] == plan['steps']
    assert all(row['policy_kl'] >= -1e-6 and all(np.isfinite(v) for v in row.values()) for row in curve)
    results = []
    for step,seed in zip(plan['save_steps'],plan['screen_seeds']):
        candidate = audit_checkpoint(plan,step)
        result = evaluate(plan,f'midgame_policy_screen_step_{step}',candidate,plan['parent'],plan['screen_games'],seed)
        results.append(dict(step=step,candidate=candidate,result=result))
    selected = max(results,key=lambda r:(r['result']['score'],-r['step']))
    gate = selected['result']['ci95'][0] > .5
    write_once(LOG/'midgame_policy_selected_candidate.json',dict(**selected,confirmation_gate_passed=gate))
    confirmation = None
    fields = []
    if gate:
        confirmation = evaluate(plan,'midgame_policy_confirmation',selected['candidate'],plan['parent'],
            plan['confirmation_games'],plan['confirmation_seed'])
        if confirmation['ci99'][0] > .5:
            for field in plan['fields']:
                fields.append(evaluate(plan,field['name'],selected['candidate'],field['opponent'],plan['screen_games'],field['seed']))
    verify_files(plan['file_sha256'])
    hashes = dict(plan['file_sha256'])
    for p in LOG.glob('midgame_policy*'):
        if p.is_file() and p.name not in ('midgame_policy_status.json','midgame_policy_cycle.log'):
            hashes[str(p)] = digest(p)
    for p in Path(plan['output']).glob('*'):
        if p.is_file(): hashes[str(p)] = digest(p)
    archive = LOG/'frozen_midgame_policy_artifacts'
    mapping = {}
    for source,expected in hashes.items():
        destination = archive/('absolute/'+source.lstrip('/') if Path(source).is_absolute() else source)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
        assert digest(destination) == expected,source
        mapping[source] = str(destination)
    write_once(LOG/'midgame_policy_frozen_archive.json',dict(root=str(archive),verified_artifacts=len(hashes),
        file_sha256=hashes,archive_paths=mapping))
    complete = dict(selected=selected,confirmation_ran=gate,
        confirmed_improvement=bool(confirmation and confirmation['ci99'][0] > .5),
        field_checks_passed=bool(len(fields)==2 and all(r['ci99'][1] >= .5 for r in fields)))
    write_once(LOG/'midgame_policy_cycle.complete.json',complete)
    status('complete',**complete)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (LOG/'midgame_policy_cycle.failure.txt').open('a') as f:
            traceback.print_exc(file=f)
        status('failed',diagnostic=str(LOG/'midgame_policy_cycle.failure.txt'))
        raise
