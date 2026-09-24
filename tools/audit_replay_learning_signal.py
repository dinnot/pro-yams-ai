#!/usr/bin/env python3
"""Read-only phase breakdown of V4 replay labels and MLP prediction errors."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--initial', default='checkpoints/exploration_1v1/dp_duel_init/parent')
    parser.add_argument('--rows', type=int, default=32768)
    parser.add_argument('--seed', type=int, default=3330000000)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if Path(args.out).exists():
        raise ValueError('refusing to overwrite an audit')
    torch.set_num_threads(2)
    path = Path(args.checkpoint + '.buffer')
    with path.open('rb') as f:
        magic, version, capacity, size, position, padding = struct.unpack('<IIiiii', f.read(24))
    dtype = np.dtype([('state', '<f4', (1340,)), ('target', '<f8')], align=True)
    if magic != 0x52504c42 or version != 1 or not 0 < size <= capacity or padding != 0:
        raise ValueError('expected ordinary V4 replay')
    if path.stat().st_size != 24 + size * dtype.itemsize:
        raise ValueError('incomplete replay')
    replay = np.memmap(path, mode='r', offset=24, dtype=dtype, shape=(size,))
    indices = np.random.default_rng(args.seed).choice(size, min(size, args.rows), replace=False)
    states = replay['state'][indices].copy()
    targets = replay['target'][indices].copy()
    if not np.isfinite(states).all() or not np.isfinite(targets).all() or not ((0 <= targets) & (targets <= 1)).all():
        raise ValueError('invalid sampled states or probability targets')
    filled = np.rint(states[:, 582] * 156).astype(int)
    if not ((1 <= filled) & (filled <= 156)).all():
        raise ValueError('invalid afterstate progress')
    predictions = {}
    for label, stem in [('initial', args.initial), ('updated', args.checkpoint)]:
        p = dict(torch.jit.load(stem + '.model', map_location='cpu').named_parameters())
        if (bytes(p['architecture'].tolist()).decode() != 'mlp' or
                bytes(p['output_activation'].tolist()).decode() != 'sigmoid' or
                int(p['input_size']) != 1340):
            raise ValueError('expected V4 sigmoid MLP')
        parts = []
        with torch.no_grad():
            for batch in np.array_split(states, max(1, (len(states) + 1023) // 1024)):
                h = torch.from_numpy(batch)
                for i in range(int(p['hidden_layers'])):
                    h = torch.nn.functional.linear(h, p[f'hidden_blocks.{2*i}.weight'], p[f'hidden_blocks.{2*i}.bias']).relu()
                z = torch.nn.functional.linear(h, p['output.weight'], p['output.bias']).numpy().ravel()
                parts.append(z.astype(np.float64))
        predictions[label] = np.concatenate(parts)
    entropy = np.zeros_like(targets)
    interior = (targets > 0) & (targets < 1)
    t = targets[interior]
    entropy[interior] = -t * np.log(t) - (1 - t) * np.log1p(-t)
    result = {'checkpoint': args.checkpoint, 'initial': args.initial,
              'sample_rows': len(indices), 'sample_seed': args.seed, 'replay_rows': size,
              'sample_indices_sha256': hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest(),
              'by_cells_filled': {},
              'scope': 'Descriptive fit to the saved training replay, not held-out calibration, irreducible outcome noise, causal evidence or gameplay strength. Label entropy is the minimum BCE for these soft labels. BCE logit derivative is prediction minus target, before batch averaging.'}
    for lo, hi in [(1, 156), (1, 52), (53, 104), (105, 156)]:
        mask = (filled >= lo) & (filled <= hi)
        if not mask.any():
            continue
        y = targets[mask]
        summary = {'rows': int(mask.sum()), 'fraction': float(mask.mean()),
                   'soft_label_entropy': float(entropy[mask].mean()),
                   'target_std': float(y.std()), 'models': {}}
        probs = {}
        for label, values in predictions.items():
            z = values[mask]
            prob = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
            probs[label] = prob
            bce = np.logaddexp(0, z) - y * z
            residual = prob - y
            summary['models'][label] = {
                'bce': float(bce.mean()), 'excess_bce_above_label_entropy': float((bce - entropy[mask]).mean()),
                'probability_target_rms': float(np.sqrt(np.mean(residual ** 2))),
                'mean_absolute_logit_derivative': float(np.abs(residual).mean()),
                'fraction_of_all_rows_squared_logit_derivative': float((residual ** 2).sum() /
                    np.square(1 / (1 + np.exp(-np.clip(values, -700, 700))) - targets).sum()),
                'fraction_predictions_outside_01_99': float(((prob < .01) | (prob > .99)).mean())}
        delta = probs['updated'] - probs['initial']
        summary['probability_change_rms'] = float(np.sqrt(np.mean(delta ** 2)))
        result['by_cells_filled'][f'{lo}-{hi}'] = summary
    result['file_sha256'] = {p: digest(p) for p in [args.checkpoint + '.model', args.initial + '.model', __file__]}
    result['replay_header'] = {'version': version, 'capacity': capacity, 'size': size, 'position': position,
                               'row_bytes': dtype.itemsize, 'file_bytes': path.stat().st_size}
    with Path(args.out).open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
