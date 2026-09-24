#!/usr/bin/env python3
"""Read-only audit of a completed standard V5 TD-lambda checkpoint/replay."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--step', required=True, type=int)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise ValueError('refusing to overwrite audit')
    torch.set_num_threads(2)
    model_path = Path(args.checkpoint + '.model')
    buffer_path = Path(args.checkpoint + '.buffer')
    parameters = dict(torch.jit.load(str(model_path), map_location='cpu').named_parameters())
    if int(parameters['training_step']) != args.step:
        raise ValueError('wrong saved model step')
    if int(parameters['unclipped_regression_targets']) != 0:
        raise ValueError('expected ordinary bounded TD targets')
    width = int(parameters['input_size'])
    if width!=1356 or int(parameters['tensor_version'])!=5 or int(parameters['margin_distribution_targets'])!=0:
        raise ValueError('expected ordinary V5 TD model')
    if bytes(parameters['architecture'].tolist()).decode()!='mlp' or abs(float(parameters['temperature'])-.001)>1e-8:
        raise ValueError('expected MLP checkpoint with training temperature .001')
    if not all(torch.isfinite(v).all() for v in parameters.values()):
        raise ValueError('nonfinite model parameters')
    with buffer_path.open('rb') as f:
        magic, version, capacity, size, write_pos, padding = struct.unpack('<IIiiii', f.read(24))
    if (magic != 0x52504C42 or version != 1 or padding != 0 or
            not 0 < size <= capacity or not 0 <= write_pos < capacity):
        raise ValueError('invalid replay header')
    dtype = np.dtype([('state', '<f4', (width,)), ('target', '<f8')], align=True)
    if buffer_path.stat().st_size != 24 + size*dtype.itemsize:
        raise ValueError('incomplete or incompatible replay file')
    replay = np.memmap(buffer_path, mode='r', offset=24, dtype=dtype, shape=(size,))
    targets = replay['target'].copy()
    if not np.isfinite(targets).all():
        raise ValueError('nonfinite target in full replay')
    if targets.min() < 0 or targets.max() > 1:
        raise ValueError('TD target outside unit interval')
    sample_count = min(size, 8192)
    sample_seed = 3770000000 + args.step
    indices = np.random.default_rng(sample_seed).choice(size, sample_count, replace=False)
    if not np.isfinite(replay['state'][indices]).all():
        raise ValueError('nonfinite sampled input feature')
    extra=replay['state'][indices,1340:]
    if np.any(extra < -1e-7) or np.any(extra > 1+1e-7):
        raise ValueError('invalid appended probability feature')
    if not parameters['hidden_blocks.0.weight'][:,1340:].count_nonzero():
        raise ValueError('new feature weights never updated')
    with model_path.open('rb') as f:
        model_hash = hashlib.file_digest(f, 'sha256').hexdigest()
    report = {'checkpoint': args.checkpoint, 'step': args.step,
              'model_sha256': model_hash, 'input_size': width,
              'replay_rows': size, 'replay_row_bytes': dtype.itemsize,
              'all_targets_finite': True, 'sampled_feature_rows_finite': sample_count,
              'sample_seed': sample_seed, 'target_mean': float(targets.mean()),
              'target_std': float(targets.std()),
              'target_quantiles': dict(zip(['min', 'p01', 'p50', 'p99', 'max'],
                                           np.quantile(targets, [0, .01, .5, .99, 1]).tolist())),
              'targets_below_zero': int((targets < 0).sum()),
              'targets_above_one': int((targets > 1).sum()),
              'scope': 'Serialization and numerical-health audit; not a strength or unbiasedness measurement.'}
    with output.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
