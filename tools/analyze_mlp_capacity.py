#!/usr/bin/env python3
"""Measure sampled activity and the effect of added MLP units; never train."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--states', required=True)
    parser.add_argument('--state-width', type=int, default=1208)
    parser.add_argument('--old-width', type=int, default=256)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise ValueError('refusing to overwrite diagnostic')
    torch.set_num_threads(2)
    path = args.checkpoint + '.model'
    model = torch.jit.load(path, map_location='cpu')
    p = {name: value.detach() for name, value in model.named_parameters()}
    architecture = bytes(p['architecture'].tolist()).decode()
    activation = bytes(p['output_activation'].tolist()).decode()
    if architecture != 'mlp' or activation != 'sigmoid':
        raise ValueError('diagnostic requires a sigmoid MLP')
    width, inputs, layers = (int(p[k]) for k in ['hidden_width', 'input_size', 'hidden_layers'])
    if not 0 < args.old_width <= width or inputs > args.state_width:
        raise ValueError('incompatible input/hidden dimensions')
    states = np.fromfile(args.states, dtype='<f4').reshape(-1, args.state_width)
    if not len(states) or not np.isfinite(states).all():
        raise ValueError('empty or nonfinite states')
    active = [np.zeros(width, dtype=np.int64) for _ in range(layers)]
    gradient = [np.zeros(width, dtype=bool) for _ in range(layers)]
    deltas = []
    for rows in np.array_split(states, max(1, (len(states) + 1023) // 1024)):
        y = torch.from_numpy(rows[:, :inputs].copy()).requires_grad_(True)
        ablated = y.detach().clone()
        preactivations = []
        for i in range(layers):
            weight, bias = (p[f'hidden_blocks.{2*i}.{k}'] for k in ['weight', 'bias'])
            z = torch.nn.functional.linear(y, weight, bias)
            z.retain_grad()
            preactivations.append(z)
            y = z.relu()
            with torch.no_grad():
                ablated = torch.nn.functional.linear(ablated, weight, bias).relu()
                ablated[:, args.old_width:] = 0
        logits = torch.nn.functional.linear(y, p['output.weight'], p['output.bias'])
        with torch.no_grad():
            ablated_logits = torch.nn.functional.linear(ablated, p['output.weight'], p['output.bias'])
            deltas.append((logits.sigmoid() - ablated_logits.sigmoid()).numpy().ravel())
        logits.sum().backward()
        for i, z in enumerate(preactivations):
            active[i] += (z > 0).sum(dim=0).numpy()
            gradient[i] |= (z.grad != 0).any(dim=0).numpy()
    result = {'checkpoint': args.checkpoint, 'checkpoint_sha256': digest(path),
              'states': args.states, 'states_sha256': digest(args.states),
              'rows': len(states), 'width': width, 'old_width': args.old_width,
              'scope': 'Activity on sampled inputs; not global inactivity or a gameplay strength result.',
              'layers': []}
    for i, counts in enumerate(active):
        layer = {'layer': i}
        for name, lo, hi in [('original', 0, args.old_width), ('added', args.old_width, width)]:
            freq = counts[lo:hi] / len(states)
            layer[name] = {'units': hi-lo, 'never_active': int((freq == 0).sum()),
                           'nonzero_logit_gradient': int(gradient[i][lo:hi].sum()),
                           'activation_fraction_quantiles': np.quantile(freq, [0, .25, .5, .75, 1]).tolist()
                           if len(freq) else []}
        result['layers'].append(layer)
    delta = np.concatenate(deltas)
    result['added_units_ablation_probability_delta'] = {
        'mean': float(delta.mean()), 'rms': float(np.sqrt(np.mean(delta**2))),
        'abs_quantiles': np.quantile(np.abs(delta), [0, .5, .9, .99, 1]).tolist(),
        'meaning': 'Full prediction minus prediction with all added hidden activations zeroed.'}
    with output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
