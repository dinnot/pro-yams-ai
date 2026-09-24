#!/usr/bin/env python3
"""Validate the standalone policy loss before any strength experiment."""
import json
from pathlib import Path
import torch
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once
from run_margin_outcome_cycle import run_logged, refresh

LOG = Path('logs/exploration_1v1')


def main():
    plan_path = LOG/'midgame_policy_validation_plan.json'
    plan = read(plan_path)
    verify_files(plan['file_sha256'])
    torch.set_num_threads(2)
    # An independently derived two-action gradient: a better observed outcome
    # must increase that action's probability under gradient descent.
    p = torch.tensor([[.49,.51]],dtype=torch.float64,requires_grad=True)
    y = torch.tensor([[.8,.2]],dtype=torch.float64)
    pi = torch.softmax(p/.01,dim=1)
    reward = -(pi*(y-y.mean(1,keepdim=True))).sum()
    g, = torch.autograd.grad(reward,p)
    expected = -pi[0,0]*pi[0,1]*(y[0,0]-y[0,1])/.01
    assert g[0,0] < 0 and g[0,1] > 0 and abs(float(g[0,0]-expected)) < 1e-12
    assert abs(float(g.sum())) < 1e-12
    outputs = []
    for name,labels in zip(['midgame_policy_smoke','midgame_policy_shifted_smoke'],plan['fixtures']):
        output = 'checkpoints/exploration_1v1/'+name
        outputs.append(output)
        run_logged([plan['binary'],'--branch-report',labels,'--anchor-data',plan['anchors'],
            '--parent',plan['parent'],'--out',output,'--device','cuda','--steps','2',
            '--roots-per-batch','8','--anchor-batch','128','--lr','.00001',
            '--seed',str(plan['seed']),'--save-steps','1,2'],name)
        protocol = read(Path(output)/'training_protocol.json')
        for key,value in dict(objective='paired_policy_reward_with_parent_kl',policy_temperature=.01,
                policy_reward_weight=1.,policy_kl_weight=.005,relative_weight=0.,
                root_mean_target='frozen_parent',root_mean_weight=2.5,preservation_weight=10.).items():
            assert protocol[key] == value, key
        assert read(Path(output)/'complete.json')['complete']
        for row in read(Path(output)/'training_curve.json'):
            assert row['policy_kl'] >= -1e-6
            assert all(torch.isfinite(torch.tensor(v)) for v in row.values())
    def weights(stem):
        return {k:v.detach() for k,v in torch.jit.load(stem+'.model',map_location='cpu').named_parameters()}
    parent = weights(plan['parent'])
    models = [weights(output+'/checkpoint_step_2') for output in outputs]
    assert all(torch.isfinite(v).all() for model in models for v in model.values())
    keys = [k for k in parent if k.startswith(('hidden_blocks.','output.'))]
    difference = max(float((models[0][k]-models[1][k]).abs().max()) for k in keys)
    movement = max(float((models[0][k]-parent[k]).abs().max()) for k in keys)
    assert difference < 2e-6 and movement > 1e-7
    verify_files(plan['file_sha256'])
    result = dict(analytic_policy_gradient_checked=True,
        max_parameter_difference_under_common_label_shift=difference,max_parameter_update=movement,
        objective='paired_policy_reward_with_parent_kl',plan_sha256=digest(plan_path),
        scope='Loss direction, CUDA integration, finite outputs and common-label-shift invariance only. No strength result.')
    write_once(LOG/'midgame_policy_validation.complete.json',result)
    print(json.dumps(result),flush=True)
    refresh()


if __name__ == '__main__':
    main()
