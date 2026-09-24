#!/usr/bin/env python3
"""Read-only numerical audit of the two standard-pipeline outcome arms."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import torch
from prototype_margin_distribution import conditional_dp_log_prior


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--initial', required=True)
    ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--distribution', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise ValueError('refusing overwrite')
    torch.set_num_threads(2)
    def params(stem):
        return dict(torch.jit.load(stem+'.model', map_location='cpu').named_parameters())
    p, initial = params(args.checkpoint), params(args.initial)
    assert int(p['training_step']) == args.step and int(p['input_size']) == 1340
    assert int(p['tensor_version']) == 4 and int(p['unclipped_regression_targets']) == 0
    assert bool(p['margin_distribution_targets']) == args.distribution
    architecture = bytes(p['architecture'].tolist()).decode()
    assert architecture == ('margin_distribution' if args.distribution else 'mlp')
    assert all(torch.isfinite(v).all() for v in p.values())
    buffer = Path(args.checkpoint+'.buffer')
    with buffer.open('rb') as f:
        magic, version, capacity, size, position, padding = struct.unpack('<IIiiii', f.read(24))
    dtype = np.dtype([('state', '<f4', (1340,)), ('target', '<f8')], align=True)
    assert magic == 0x52504c42 and version == 1 and padding == 0
    assert 0 < size <= capacity and 0 <= position < capacity
    assert buffer.stat().st_size == 24 + size*dtype.itemsize
    replay = np.memmap(buffer, mode='r', offset=24, dtype=dtype, shape=(size,))
    targets = replay['target'].copy()
    assert np.isfinite(targets).all()
    if args.distribution:
        assert (targets == np.rint(targets)).all()
        assert targets.min() < -1 and targets.max() > 1
    else:
        assert np.isin(targets, [0, .5, 1]).all()
    seed = 3450000000 + args.step + int(args.distribution)*100000
    ix = np.random.default_rng(seed).choice(size, min(8192, size), replace=False)
    assert np.isfinite(replay['state'][ix]).all()
    states = 'logs/exploration_1v1/dp_duel_verification.f32'
    x = torch.from_numpy(np.fromfile(states, dtype='<f4').reshape(-1, 1340))
    def forward(p):
        h = x
        for i in range(int(p['hidden_layers'])):
            h = torch.nn.functional.linear(h, p[f'hidden_blocks.{2*i}.weight'], p[f'hidden_blocks.{2*i}.bias']).relu()
        base = torch.nn.functional.linear(h, p['output.weight'], p['output.bias'])
        if not args.distribution:
            return base.sigmoid()
        prior = conditional_dp_log_prior(x)
        corrected = prior + torch.nn.functional.linear(h, p['margin_distribution.correction.weight'], p['margin_distribution.correction.bias'])
        z = torch.cat([corrected[:, :8], corrected[:, 8:] + base], 1)
        return z.softmax(1)[:, 8:].sum(1, keepdim=True)
    with torch.no_grad():
        prediction, before = forward(p), forward(initial)
    assert torch.isfinite(prediction).all() and (prediction >= 0).all() and (prediction <= 1.000001).all()
    delta = prediction-before
    extra = {}
    if args.distribution:
        change = p['margin_distribution.correction.weight']-initial['margin_distribution.correction.weight']
        assert change.abs().max() > 0
        extra['correction_weight_change_l2'] = float(change.norm())
    result = dict(checkpoint=args.checkpoint, step=args.step, architecture=architecture,
        replay_rows=size, target_min=float(targets.min()), target_max=float(targets.max()),
        target_quantiles=np.quantile(targets, [0, .1, .5, .9, 1]).tolist(),
        finite_parameters_and_targets=True, sampled_finite_states=len(ix), sample_seed=seed,
        probability_change_rms=float(delta.square().mean().sqrt()), **extra,
        file_sha256={path:digest(path) for path in [args.checkpoint+'.model', args.initial+'.model', states,
            __file__, 'tools/prototype_margin_distribution.py']},
        scope='Replay and checkpoint numerical health; Python reconstruction on saved states. Not strength evidence.')
    with Path(args.out).open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
