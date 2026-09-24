#!/usr/bin/env python3
"""Read-only value accuracy on reconstructed Sweep-v1 exact position holdouts."""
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
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--data', default='logs/exploration_1v1/exact_sweep_holdout_v4')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if Path(args.out).exists():
        raise ValueError('refusing overwrite')
    torch.set_num_threads(2)
    x = np.fromfile(args.data + '.f32', dtype='<f4').reshape(-1, 1340)
    labels = np.genfromtxt(args.data + '.labels.csv', delimiter=',', names=True,
                          dtype=[('index','<i8'),('horizon','<i8'),('target','<f8'),
                                 ('origin_game_id','<u8'),('root_id','<u8'),('canonical_hash','<u8')])
    if len(x) != len(labels) or len(x) != 14336 or not np.isfinite(x).all():
        raise ValueError('incomplete holdout dataset')
    if not np.array_equal(labels['index'], np.arange(len(x))):
        raise ValueError('invalid row indices')
    if not np.array_equal(156 - np.rint(x[:, 582] * 156), labels['horizon']):
        raise ValueError('state/label horizon mismatch')
    if not np.array_equal(x[:, :312:2].sum(1), np.rint(x[:, 582] * 156)):
        raise ValueError('state occupancy mismatch')
    y = labels['target']
    if not np.isfinite(y).all() or not ((0 <= y) & (y <= 1)).all():
        raise ValueError('invalid exact labels')
    result = {'data': args.data, 'rows': len(x), 'checkpoints': [],
              'scope': 'Exact D1..D7 value accuracy on reconstructed per-position holdouts, not a full-game strength test or game-disjoint validation. Related training positions may share an origin game. KL clips probabilities to [1e-6,1-1e-6], matching the existing shell-evaluation convention.'}
    first_error = None
    for stem in args.checkpoint:
        p = dict(torch.jit.load(stem + '.model', map_location='cpu').named_parameters())
        if (bytes(p['architecture'].tolist()).decode() != 'mlp' or
                bytes(p['output_activation'].tolist()).decode() != 'sigmoid'):
            raise ValueError('expected sigmoid MLP')
        width = int(p['input_size'])
        if width > 1340:
            raise ValueError('model wider than holdout states')
        values = []
        with torch.no_grad():
            for batch in np.array_split(x, 14):
                h = torch.from_numpy(batch[:, :width].copy())
                for i in range(int(p['hidden_layers'])):
                    h = torch.nn.functional.linear(h, p[f'hidden_blocks.{2*i}.weight'], p[f'hidden_blocks.{2*i}.bias']).relu()
                z = torch.nn.functional.linear(h, p['output.weight'], p['output.bias'])
                values.append(z.sigmoid().numpy().ravel().astype(np.float64))
        pred = np.concatenate(values)
        if not np.isfinite(pred).all():
            raise ValueError('invalid predictions')
        error = np.abs(pred - y)
        if first_error is None:
            first_error = error
        bounded = np.clip(pred, 1e-6, 1 - 1e-6)
        kl = np.zeros_like(y)
        positive = y > 0
        kl[positive] += y[positive] * np.log(y[positive] / bounded[positive])
        below_one = y < 1
        kl[below_one] += (1 - y[below_one]) * np.log((1 - y[below_one]) / (1 - bounded[below_one]))
        entry = {'checkpoint': stem, 'checkpoint_sha256': digest(stem + '.model'), 'by_horizon': {}}
        for horizon in [0,1,2,3,4,5,6,7]:
            mask = np.ones(len(y), dtype=bool) if horizon == 0 else labels['horizon'] == horizon
            entry['by_horizon'][str(horizon) if horizon else 'all'] = {
                'rows': int(mask.sum()), 'mae': float(error[mask].mean()), 'mean_kl': float(kl[mask].mean()),
                'mae_change_vs_first_checkpoint': float((error[mask] - first_error[mask]).mean())}
        result['checkpoints'].append(entry)
    result['file_sha256'] = {p: digest(p) for p in [args.data + '.f32', args.data + '.labels.csv', args.data + '.json', __file__]}
    with Path(args.out).open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
