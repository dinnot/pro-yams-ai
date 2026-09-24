#!/usr/bin/env python3
"""Read-only nearly greedy V4 checkpoint/replay audit; never trains models."""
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
    parser.add_argument('--initial', default='checkpoints/exploration_1v1/dp_duel_init/parent')
    parser.add_argument('--states', default='logs/exploration_1v1/dp_duel_verification.f32')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    output = Path(args.out)
    if output.exists():
        raise ValueError('refusing to overwrite diagnostic')
    torch.set_num_threads(2)
    def parameters(stem):
        return {k:v.detach() for k,v in torch.jit.load(stem+'.model',map_location='cpu').named_parameters()}
    current, initial = parameters(args.checkpoint), parameters(args.initial)
    if (int(current['training_step']) != args.step or int(current['input_size']) != 1340 or
            int(current['tensor_version']) != 4 or int(current['unclipped_regression_targets']) != 0):
        raise ValueError('wrong checkpoint step, feature version, or target scheme')
    if not 0 < float(current['temperature']) < 1e-8:
        raise ValueError('checkpoint temperature differs from nearly greedy recipe')
    buffer = Path(args.checkpoint+'.buffer')
    with buffer.open('rb') as f:
        magic, version, capacity, size, position, padding = struct.unpack('<IIiiii',f.read(24))
    dtype = np.dtype([('state','<f4',(1340,)),('target','<f8')],align=True)
    if (magic != 0x52504c42 or version != 1 or padding != 0 or not 0<size<=capacity or
            not 0<=position<capacity or buffer.stat().st_size != 24+size*dtype.itemsize):
        raise ValueError('invalid or incomplete replay')
    replay = np.memmap(buffer,mode='r',offset=24,dtype=dtype,shape=(size,))
    targets = replay['target'].copy()
    if not np.isfinite(targets).all() or targets.min()<0 or targets.max()>1:
        raise ValueError('invalid probability targets')
    seed = 3050000000+args.step
    indices = np.random.default_rng(seed).choice(size,min(size,8192),replace=False)
    sample = replay['state'][indices]
    if not np.isfinite(sample).all():
        raise ValueError('nonfinite sampled replay features')
    states = np.fromfile(args.states,dtype='<f4').reshape(-1,1340)
    if not len(states) or not np.isfinite(states).all():
        raise ValueError('invalid diagnostic inputs')
    x = torch.from_numpy(states)
    def forward(p, values):
        y = values
        for i in range(int(p['hidden_layers'])):
            y = torch.nn.functional.linear(y,p[f'hidden_blocks.{2*i}.weight'],p[f'hidden_blocks.{2*i}.bias']).relu()
        return torch.nn.functional.linear(y,p['output.weight'],p['output.bias']).sigmoid()
    with torch.no_grad():
        prediction = forward(current,x)
        centered = x.clone()
        centered[:,1208:] = x[:,1208:].mean(0)
        delta = (prediction-forward(current,centered)).numpy().ravel()
        initial_delta = (forward(initial,x)-forward(initial,centered)).numpy().ravel()
        feature_weight_delta = current['hidden_blocks.0.weight'][:,1208:]-initial['hidden_blocks.0.weight'][:,1208:]
    result = {'checkpoint':args.checkpoint,'step':args.step,'replay_rows':size,
        'all_targets_finite_and_in_unit_interval':True,'target_min':float(targets.min()),'target_max':float(targets.max()),
        'sampled_replay_states_finite':len(indices),'sample_seed':seed,
        'new_feature_weights_changed':int(feature_weight_delta.count_nonzero()),
        'new_feature_weight_count':feature_weight_delta.numel(),
        'new_feature_weight_delta_l2':float(feature_weight_delta.norm()),
        'new_features_replaced_with_sample_means_probability_delta':{
            'rms':float(np.sqrt(np.mean(delta**2))),
            'absolute_quantiles':np.quantile(abs(delta),[0,.5,.9,.99,1]).tolist(),
            'initial_model_rms':float(np.sqrt(np.mean(initial_delta**2)))},
        'file_sha256':{p:digest(p) for p in [args.checkpoint+'.model',args.initial+'.model',args.states,__file__]},
        'scope':'Sampled feature sensitivity and replay numerical health, not a gameplay strength result. Mean replacement can create off-distribution combinations.'}
    with output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
