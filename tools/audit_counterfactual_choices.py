#!/usr/bin/env python3
"""Read-only restricted-choice diagnostic on old frozen midgame rollouts.

The networks were trained in new games, but this corpus informed earlier
exploration. Its continuations are frozen Sweep-v1, not each new learner.
Restricted candidate changes and local one-decision effects are not complete
policy changes or fresh independent full-game strength measurements.
"""
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np
import torch

LOG=Path('logs/exploration_1v1')
PLAN=LOG/'counterfactual_early_choices_plan.json'
OUTPUT=LOG/'counterfactual_early_choices.json'
MODELS=[('parent','checkpoints/exploration_1v1/dp_duel_init/parent'),
        ('fixed_2000','checkpoints/exploration_1v1/fixed_opponent_selfplay_v1/checkpoint_step_2000'),
        ('fixed_10000','checkpoints/exploration_1v1/fixed_opponent_selfplay_v1/checkpoint_step_10000'),
        ('counterfactual_2000','checkpoints/exploration_1v1/counterfactual_selfplay_v1/checkpoint_step_2000')]

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def predict(stem,x):
    parameters=dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
    assert bytes(parameters['architecture'].tolist()).decode()=='mlp'
    assert bytes(parameters['output_activation'].tolist()).decode()=='sigmoid'
    assert int(parameters['input_size'])==1340 and int(parameters['tensor_version'])==4
    parts=[]
    with torch.no_grad():
        for begin in range(0,len(x),1024):
            h=torch.from_numpy(x[begin:begin+1024].copy())
            for layer in range(int(parameters['hidden_layers'])):
                h=torch.nn.functional.linear(h,parameters[f'hidden_blocks.{2*layer}.weight'],
                    parameters[f'hidden_blocks.{2*layer}.bias']).relu()
            h=torch.nn.functional.linear(h,parameters['output.weight'],parameters['output.bias']).sigmoid()
            parts.append(h.numpy().ravel())
    result=np.concatenate(parts).astype(float);assert np.isfinite(result).all()
    return result

def main():
    assert not PLAN.exists() and not OUTPUT.exists()
    torch.set_num_threads(2)
    paths=[str(Path(__file__).resolve())]+[p+'.model' for _,p in MODELS]
    for split in ('train','validation'):
        paths += [str(LOG/f'midgame_choices_{split}_v4.f32'),str(LOG/f'midgame_choices_{split}_v4.json'),
            str(LOG/f'midgame_scale_{split}_positions.json'),str(LOG/f'midgame_scale_{split}_labels.analysis.json')]
    plan=dict(models=MODELS,scope=__doc__,selection='Every listed model reported; no checkpoint selection or protocol changes based on these diagnostics.',
        uncertainty='99% normal intervals over source-game local-gain averages, Bonferroni adjusted over the six non-parent model/split means. Retrospective diagnostic only.',
        file_sha256={p:digest(p) for p in paths})
    with PLAN.open('x') as f:json.dump(plan,f,indent=2);f.write('\n')
    results={};z=NormalDist().inv_cdf(1-.01/12)
    for split in ('train','validation'):
        roots=json.loads((LOG/f'midgame_scale_{split}_positions.json').read_text())
        audit=json.loads((LOG/f'midgame_scale_{split}_labels.analysis.json').read_text())
        for path,h in audit['file_sha256'].items():assert digest(path)==h,path
        meta=json.loads((LOG/f'midgame_choices_{split}_v4.json').read_text())
        assert meta['prefix_error']==0 and meta['batch_error']==0 and meta['swap_error']==0 and meta['moment_error']<2e-5
        x=np.fromfile(LOG/f'midgame_choices_{split}_v4.f32',dtype='<f4').reshape(-1,1340)
        assert len(x)==sum(len(r['alternatives']) for r in roots) and np.isfinite(x).all()
        offsets=np.r_[0,np.cumsum([len(r['alternatives']) for r in roots])]
        values={name:predict(stem,x) for name,stem in MODELS}
        recorded=np.array([a['nn_value'] for r in roots for a in r['alternatives']])
        error=float(np.max(np.abs(values['parent']-recorded)));assert error<=1e-5
        result=dict(roots=len(roots),candidate_rows=len(x),parent_native_probability_max_error=error,models={})
        for name,_ in MODELS:
            gains=[];changed=[];robust=[];relative_changes=[];relative_errors=[]
            for i,root in enumerate(roots):
                start,end=offsets[i:i+2];q=values[name][start:end];p=values['parent'][start:end]
                target=np.array([a['adjusted_score'] for a in audit['results'][i]['comparisons']])
                native=audit['results'][i]['native_action']
                assert root['alternatives'][native]['request_index']==root['native_request']
                choice=max(range(len(q)),key=lambda a:(q[a],a==native,-a))
                gains.append(audit['results'][i]['comparisons'][choice]['adjusted_delta'])
                changed.append(choice!=native);robust.append(choice!=native and q[choice]-q[native]>1e-5)
                movement=q-p;relative_changes.append(float(np.mean((movement-movement.mean())**2)))
                residual=q-target;relative_errors.append(float(np.mean((residual-residual.mean())**2)))
            gain=float(np.mean(gains));se=float(np.std(gains,ddof=1)/np.sqrt(len(gains)))
            result['models'][name]=dict(restricted_choice_change_fraction=float(np.mean(changed)),
                changed_with_preference_over_1e5_fraction=float(np.mean(robust)),
                probability_change_rms=float(np.sqrt(np.mean((values[name]-values['parent'])**2))),
                root_relative_probability_change_rms=float(np.sqrt(np.mean(relative_changes))),
                root_relative_mse_to_old_rollouts=float(np.mean(relative_errors)),
                local_gain_with_frozen_sweep_continuation=gain,se=se,family_ci99=[gain-z*se,gain+z*se])
            print(split,name,json.dumps(result['models'][name]),flush=True)
        results[split]=result
    for path,h in plan['file_sha256'].items():assert digest(path)==h
    with OUTPUT.open('x') as f:json.dump(dict(plan_sha256=digest(PLAN),results=results,scope=__doc__),f,indent=2);f.write('\n')

if __name__=='__main__':main()
