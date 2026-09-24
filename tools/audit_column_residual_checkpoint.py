#!/usr/bin/env python3
"""Read-only structured residual/replay audit; sensitivity is not gameplay strength."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import torch


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--step',required=True,type=int)
    parser.add_argument('--out',required=True)
    parser.add_argument('--states',default='logs/exploration_1v1/dp_duel_verification.f32')
    args=parser.parse_args()
    if Path(args.out).exists():raise ValueError('refusing to overwrite audit')
    torch.set_num_threads(2)
    archive=torch.jit.load(args.checkpoint+'.model',map_location='cpu')
    p=dict(archive.named_parameters());buffers=dict(archive.named_buffers())
    if (int(p['training_step'])!=args.step or int(p['input_size'])!=1340 or int(p['tensor_version'])!=4 or
        bytes(p['architecture'].tolist()).decode()!='column_residual' or float(p['auxiliary_duel_weight'])!=0):
        raise ValueError('wrong architecture, tensor or target scheme')
    if not all(torch.isfinite(v).all() for v in p.values()):raise ValueError('nonfinite parameters')
    if not torch.equal(buffers['column_residual.column_identity'],torch.eye(6)):raise ValueError('bad column identities')
    replay_path=Path(args.checkpoint+'.buffer')
    with replay_path.open('rb') as f:magic,version,cap,size,pos,padding=struct.unpack('<IIiiii',f.read(24))
    dtype=np.dtype([('state','<f4',(1340,)),('target','<f8')],align=True)
    if (magic!=0x52504c42 or version!=1 or padding!=0 or not 0<size<=cap or not 0<=pos<cap or
        replay_path.stat().st_size!=24+size*dtype.itemsize):raise ValueError('invalid replay')
    replay=np.memmap(replay_path,mode='r',dtype=dtype,offset=24,shape=(size,))
    targets=replay['target'].copy()
    if not np.isfinite(targets).all() or targets.min()<0 or targets.max()>1:raise ValueError('invalid targets')
    indices=np.random.default_rng(3240000000+args.step).choice(size,min(size,8192),replace=False)
    if not np.isfinite(replay['state'][indices]).all():raise ValueError('nonfinite replay states')
    states=np.fromfile(args.states,dtype='<f4').reshape(-1,1340)
    if not len(states) or not np.isfinite(states).all():raise ValueError('invalid diagnostic states')
    def linear(x,key):return torch.nn.functional.linear(x,p[key+'.weight'],p[key+'.bias'])
    def tower(x,key):
        for i in [0,2]:x=torch.nn.functional.gelu(linear(x,'column_residual.'+key+'.'+str(i)))
        return x
    logits_delta=[];prob_delta=[]
    with torch.no_grad():
        for start in range(0,len(states),512):
            x=torch.from_numpy(states[start:start+512]);n=len(x)
            meta=torch.cat([x[:,576:582].reshape(n,6,1),torch.eye(6).expand(n,6,6)],2)
            pc=torch.cat([x[:,0:312].reshape(n,12,26),x[:,312:336].reshape(n,12,2),
                x[:,420:576].reshape(n,12,13),x[:,590:806].reshape(n,12,18),
                x[:,806:986].reshape(n,12,15),x[:,986:1010].reshape(n,12,2),meta.repeat(1,2,1)],2)
            tokens=tower(pc,'player_column').reshape(n,2,6,32)
            duel=torch.cat([tokens[:,0],tokens[:,1],x[:,336:420].reshape(n,6,14),
                x[:,1010:1208].reshape(n,6,33),x[:,1208:1334].reshape(n,6,21),meta],2)
            match=torch.cat([tower(duel,'duel').flatten(1),x[:,576:590],x[:,1334:1340]],1)
            correction=linear(torch.nn.functional.gelu(linear(match,'column_residual.match_mixer.0')),'column_residual.output')
            hidden=x
            for i in range(int(p['hidden_layers'])):hidden=linear(hidden,f'hidden_blocks.{2*i}').relu()
            base=linear(hidden,'output')
            logits_delta.extend(correction.flatten().tolist())
            prob_delta.extend(((base+correction).sigmoid()-base.sigmoid()).flatten().tolist())
    output_weight=p['column_residual.output.weight']
    if not np.isfinite(logits_delta).all() or not np.isfinite(prob_delta).all():
        raise ValueError('nonfinite diagnostic predictions')
    if not output_weight.count_nonzero():raise ValueError('structured branch has not trained')
    result={'checkpoint':args.checkpoint,'step':args.step,'replay_rows':size,'replay_version':version,
        'all_targets_finite_and_in_unit_interval':True,'sampled_replay_states_finite':len(indices),
        'diagnostic_rows':len(states),'structured_output_weight_l2':float(output_weight.norm()),
        'structured_correction_logit_rms':float(np.sqrt(np.mean(np.square(logits_delta)))),
        'structured_correction_probability_rms':float(np.sqrt(np.mean(np.square(prob_delta)))),
        'structured_correction_probability_absolute_quantiles':np.quantile(abs(np.array(prob_delta)),[0,.5,.9,.99,1]).tolist(),
        'file_sha256':{p:digest(p) for p in [args.checkpoint+'.model',args.states,__file__]},
        'scope':'Replay numerical health and removal of residual at fixed diagnostic states; not an independent strength result.'}
    with Path(args.out).open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
