#!/usr/bin/env python3
"""Read-only auxiliary checkpoint/replay health audit; not gameplay strength evidence."""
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
    parser.add_argument('--step', required=True, type=int)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise ValueError('refusing to overwrite audit')
    torch.set_num_threads(2)
    p = {k:v.detach() for k,v in torch.jit.load(args.checkpoint+'.model',map_location='cpu').named_parameters()}
    a = {k:v.detach() for k,v in torch.jit.load(args.checkpoint+'.auxiliary',map_location='cpu').named_parameters()}
    if (int(p['training_step']) != args.step or int(p['input_size']) != 1340 or
            int(p['tensor_version']) != 4 or int(p['hidden_width']) != 384 or
            int(p['unclipped_regression_targets']) != 0 or float(p['auxiliary_duel_weight']) != .25):
        raise ValueError('wrong checkpoint or target scheme')
    if set(a) != {'weight','bias'} or a['weight'].shape != (6,384) or a['bias'].shape != (6,):
        raise ValueError('auxiliary sidecar shape mismatch')
    if not all(torch.isfinite(v).all() for v in list(p.values())+list(a.values())):
        raise ValueError('nonfinite saved parameters')
    if not a['weight'].count_nonzero():
        raise ValueError('auxiliary head did not train')
    buffer = Path(args.checkpoint+'.buffer')
    with buffer.open('rb') as f:
        magic, version, capacity, size, position, padding = struct.unpack('<IIiiii',f.read(24))
    dtype = np.dtype([('state','<f4',(1340,)),('target','<f8'),('auxiliary','<f4',(6,))],align=True)
    assert dtype.itemsize == 5392
    if (magic != 0x52504c42 or version != 2 or padding != 0 or not 0<size<=capacity or
            not 0<=position<capacity or buffer.stat().st_size != 24+size*dtype.itemsize):
        raise ValueError('invalid or incomplete replay')
    replay = np.memmap(buffer,mode='r',offset=24,dtype=dtype,shape=(size,))
    targets = replay['target'].copy()
    auxiliary = replay['auxiliary'].copy()
    if not np.isfinite(targets).all() or targets.min()<0 or targets.max()>1:
        raise ValueError('invalid primary probability targets')
    if not np.isfinite(auxiliary).all() or auxiliary.min()<-1 or auxiliary.max()>1:
        raise ValueError('invalid auxiliary targets')
    seed = 3150000000+args.step
    indices = np.random.default_rng(seed).choice(size,min(size,8192),replace=False)
    sample = replay['state'][indices].copy()
    if not np.isfinite(sample).all():
        raise ValueError('nonfinite sampled replay features')
    with torch.no_grad():
        x = torch.from_numpy(sample)
        for i in range(int(p['hidden_layers'])):
            x = torch.nn.functional.linear(x,p[f'hidden_blocks.{2*i}.weight'],p[f'hidden_blocks.{2*i}.bias']).relu()
        predicted_aux = torch.nn.functional.linear(x,a['weight'],a['bias']).tanh()
        observed_aux = torch.from_numpy(auxiliary[indices])
        logits = torch.nn.functional.linear(x,p['output.weight'],p['output.bias'])
        primary_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.from_numpy(targets[indices].astype('float32')).reshape(-1,1))
        auxiliary_loss = torch.nn.functional.mse_loss(predicted_aux,observed_aux)
    result = {'checkpoint':args.checkpoint,'step':args.step,'replay_rows':size,'replay_version':version,
        'replay_row_bytes':dtype.itemsize,'all_primary_targets_finite_and_in_unit_interval':True,
        'all_auxiliary_targets_finite_and_in_signed_unit_interval':True,
        'auxiliary_target_min_by_column':auxiliary.min(0).tolist(),
        'auxiliary_target_max_by_column':auxiliary.max(0).tolist(),
        'auxiliary_weight_nonzero':int(a['weight'].count_nonzero()),
        'auxiliary_weight_l2':float(a['weight'].norm()),
        'sampled_replay_states_finite':len(indices),'sample_seed':seed,
        'sampled_training_replay_primary_bce':float(primary_loss),
        'sampled_training_replay_auxiliary_mse':float(auxiliary_loss),
        'sampled_training_replay_zero_auxiliary_mse':float(observed_aux.square().mean()),
        'sampled_training_replay_combined_loss':float(primary_loss+.25*auxiliary_loss),
        'file_sha256':{path:digest(path) for path in [args.checkpoint+'.model',args.checkpoint+'.auxiliary',__file__]},
        'scope':'Numerical health and in-sample fit on saved training replay; not held-out generalization or gameplay strength.'}
    with output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
