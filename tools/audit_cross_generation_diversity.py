#!/usr/bin/env python3
"""Compare existing historical checkpoints on fixed legal candidate groups."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    log = Path('logs/exploration_1v1')
    output = log / 'cross_generation_policy_diversity.json'
    if output.exists():
        raise ValueError('refusing overwrite')
    data = log / 'midgame_scale_train_labels.json'
    report = json.loads(data.read_text())
    x = np.fromfile(str(data) + '.afterstates.f32', dtype='<f4').reshape(-1, report['afterstate_width'])
    lengths = [len(r['actions']) for r in report['results']]
    if len(x) != sum(lengths) or not np.isfinite(x).all():
        raise ValueError('invalid candidate data')
    offsets = np.r_[0, np.cumsum(lengths)]
    checkpoints = [('sweep_v1', 'checkpoints/endgame_pilot/sweep_v1/shell_155')]
    checkpoints += [(f'sp10_{s}', f'checkpoints/mlp-256/selfplay10/checkpoint_step_{s}') for s in range(400000,500001,25000)]
    checkpoints += [(f'{generation}_{step}', f'checkpoints/mlp-256/{generation}/checkpoint_step_{step}')
                    for generation,step in [('selfplay2',300000),('selfplay4',120000),('selfplay6',50000),('selfplay8',300000)]]
    torch.set_num_threads(2)
    values = []
    for label, stem in checkpoints:
        p = dict(torch.jit.load(stem + '.model',map_location='cpu').named_parameters())
        if (bytes(p['architecture'].tolist()).decode() != 'mlp' or
                bytes(p['output_activation'].tolist()).decode() != 'sigmoid'):
            raise ValueError('expected sigmoid MLP')
        parts = []
        with torch.no_grad():
            for batch in np.array_split(x, max(1, (len(x)+1023)//1024)):
                h = torch.from_numpy(batch[:, :int(p['input_size'])].copy())
                for i in range(int(p['hidden_layers'])):
                    h = torch.nn.functional.linear(h,p[f'hidden_blocks.{2*i}.weight'],p[f'hidden_blocks.{2*i}.bias']).relu()
                z = torch.nn.functional.linear(h,p['output.weight'],p['output.bias']).sigmoid()
                parts.append(z.numpy().ravel())
        values.append(np.concatenate(parts))
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError('invalid predictions')
    choices = np.array([[int(row[offsets[i]:offsets[i+1]].argmax()) + offsets[i]
                         for i in range(len(lengths))] for row in values])
    def robust_disagreement(a,b):
        return ((choices[a] != choices[b]) &
                (values[a,choices[a]] - values[a,choices[b]] > 1e-5) &
                (values[b,choices[b]] - values[b,choices[a]] > 1e-5))
    def pool(indices):
        rates = [float(robust_disagreement(a,b).mean()) for i,a in enumerate(indices) for b in indices[i+1:]]
        return {'models':len(indices),'mean_pairwise_robust_disagreement':float(np.mean(rates)),
                'max_pairwise_robust_disagreement':max(rates),
                'mean_distinct_selected_candidates_per_root':float(np.mean([len(set(choices[indices,r])) for r in range(len(lengths))])),
                'fraction_roots_with_multiple_selected_candidates':float(np.mean([len(set(choices[indices,r]))>1 for r in range(len(lengths))]))}
    result = {'roots':len(lengths),'candidate_rows':len(x),'candidate_width':x.shape[1],
              'late_sp10_five':pool(list(range(1,6))),'five_generations':pool([6,7,8,9,5]),
              'per_model':[{'name':label,'checkpoint':stem,'robust_disagreement_with_sweep_v1':float(robust_disagreement(0,i).mean())}
                           for i,(label,stem) in enumerate(checkpoints)],
              'scope':'Equal-size pools fixed in advance: five late SP10 versus terminal SP2/SP4/SP6/SP8/SP10 snapshots. Models span differing historical recipes and forecasts. No training or strength conclusion. Read-only CPU candidate rankings on fixed Sweep-v1-selected midgame roots and limited alternative sets. Disagreement is not stronger play, complete move-policy disagreement or a causal explanation of training performance. The larger-pool union naturally grows with pool size; mean pairwise disagreement is also reported. Robust disagreement requires both models to prefer their own choice by more than 1e-5 probability.',
              'file_sha256':{p:digest(p) for p in [str(data),str(data)+'.afterstates.f32',__file__]+[s+'.model' for _,s in checkpoints]}}
    with output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
