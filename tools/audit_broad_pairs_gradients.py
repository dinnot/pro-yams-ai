#!/usr/bin/env python3
"""Read-only loss-gradient balance on fixed training minibatches; no updates."""
from pathlib import Path
import json
import numpy as np
import torch
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'broad_pairs_gradient_plan.json'


def main():
    plan = read(PLAN)
    verify_files(plan['file_sha256'])
    torch.set_num_threads(2)
    branch = read(LOG/'broad_pairs_full_train_labels.json')
    x = np.memmap(str(LOG/'broad_pairs_full_train_labels.json')+'.afterstates.f32',dtype='<f4',mode='r',shape=(16384,2,986))
    anchor_manifest = read(Path(plan['anchors'])/'manifest.json')
    anchors = np.memmap(Path(plan['anchors'])/'states.f32',dtype='<f4',mode='r',shape=(anchor_manifest['samples'],986))
    target = np.array([[a['adjusted_score'] for a in r['actions']] for r in branch['results']],dtype=np.float32)
    def weights(stem):
        all_weights = dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
        assert int(all_weights['input_size']) == 986 and int(all_weights['tensor_version']) == 1
        return {k:v.detach().clone().requires_grad_(True) for k,v in all_weights.items() if k.startswith(('hidden_blocks.','output.'))}
    parent = weights(plan['parent'])
    def forward(p, values):
        h = values
        for i in range(3):
            h = torch.nn.functional.linear(h,p[f'hidden_blocks.{2*i}.weight'],p[f'hidden_blocks.{2*i}.bias']).relu()
        return torch.nn.functional.linear(h,p['output.weight'],p['output.bias']).sigmoid()
    rng = np.random.default_rng(plan['seed'])
    order = rng.permutation(16384)
    batches = []
    for i in range(plan['batches']):
        ids = order[i*plan['roots_per_batch']:(i+1)*plan['roots_per_batch']]
        a = rng.integers(len(anchors),size=plan['anchor_batch'])
        batches.append((torch.from_numpy(np.array(x[ids]).reshape(-1,986)),torch.from_numpy(target[ids]),torch.from_numpy(np.array(anchors[a]))))
    results = {}
    for name,stem in plan['models']:
        p = weights(stem)
        rows = []
        for features,y,ordinary in batches:
            with torch.no_grad():
                old_mean = forward(parent,features).reshape(-1,2).mean(1)
                old_ordinary = forward(parent,ordinary)
            prediction = forward(p,features).reshape(-1,2)
            mean = prediction.mean(1)
            relative = ((prediction-mean[:,None])-(y-y.mean(1)[:,None])).square().mean()
            mean_loss = .25*(mean-old_mean).square().mean()
            preservation = (forward(p,ordinary)-old_ordinary).square().mean()
            gradients = []
            for loss in [relative,mean_loss,preservation]:
                g = torch.autograd.grad(loss,tuple(p.values()),retain_graph=True)
                gradients.append(torch.cat([v.reshape(-1) for v in g]).detach())
            g, m, a = gradients
            keep = m+a
            def cosine(left,right):
                denominator = float(left.norm()*right.norm())
                return float(left@right)/denominator if denominator else None
            assert all(torch.isfinite(v).all() for v in gradients)
            rows.append(dict(relative_loss=float(relative.detach()),weighted_mean_loss=float(mean_loss.detach()),
                preservation_loss=float(preservation.detach()),relative_grad_norm=float(g.norm()),
                weighted_mean_grad_norm=float(m.norm()),preservation_grad_norm=float(a.norm()),
                preservation_vs_relative_cosine=cosine(keep,g),total_grad_norm=float((g+keep).norm()),
                relative_gradient_fraction_below_adam_epsilon=float((g.abs()<1e-8).float().mean())))
        results[name] = dict(checkpoint=stem,batches=rows,means={
            key:float(np.mean([r[key] for r in rows])) for key in rows[0] if rows[0][key] is not None})
    verify_files(plan['file_sha256'])
    output = dict(scope=plan['scope'],results=results,file_sha256=plan['file_sha256'])
    write_once(LOG/'broad_pairs_gradient_audit.json',output)
    for name,data in results.items(): print(name,json.dumps(data['means']),flush=True)


if __name__ == '__main__':
    main()
