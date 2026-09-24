#!/usr/bin/env python3
"""Read-only correction/ranking diagnostics; no outcome labels or selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

OUT=Path('logs/exploration_1v1/frozen_residual_v2')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def params(stem):return dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
def outputs(w,x):
    parent=[];correction=[]
    with torch.no_grad():
        for a in range(0,len(x),512):
            t=torch.from_numpy(x[a:a+512,:986].copy());h=t
            for i in range(3):h=torch.nn.functional.linear(h,w[f'hidden_blocks.{2*i}.weight'],w[f'hidden_blocks.{2*i}.bias']).relu()
            z=torch.nn.functional.linear(h,w['output.weight'],w['output.bias']).ravel()
            h=t
            for i in (0,2):h=torch.nn.functional.linear(h,w[f'frozen_correction.{i}.weight'],w[f'frozen_correction.{i}.bias']).relu()
            r=torch.nn.functional.linear(h,w['frozen_correction.4.weight'],w['frozen_correction.4.bias']).ravel()
            parent.append(z.numpy());correction.append(r.numpy())
    return np.concatenate(parent),np.concatenate(correction)
def stats(a):
    a=np.asarray(a,dtype=np.float64)
    return dict(n=a.size,mean=float(a.mean()),rms=float(np.sqrt(np.mean(a*a))),
                abs_p50=float(np.quantile(abs(a),.5)),abs_p95=float(np.quantile(abs(a),.95)),abs_max=float(max(abs(a))))
def sigmoid(a):return torch.from_numpy(a).sigmoid().numpy()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--step',type=int,required=True);args=parser.parse_args()
    target=OUT/f'outputs_step_{args.step}.json';assert not target.exists()
    torch.set_num_threads(2)
    stem=f'checkpoints/exploration_1v1/frozen_residual_v2_selfplay/checkpoint_step_{args.step}'
    w=params(stem);assert int(w['training_step'])==args.step
    ordinary=OUT/'identity_states.f32'
    pairs=Path('logs/exploration_1v1/broad_pairs_full_validation_labels.json.afterstates.f32')
    x=np.fromfile(ordinary,dtype='<f4').reshape(-1,986);assert len(x)==4096 and np.isfinite(x).all()
    z,r=outputs(w,x);assert np.isfinite(z+r).all()
    # Group A consists of 156 (filled,score) cell pairs, canonical two players.
    remaining=156-np.rint(x[:,:312:2]).sum(axis=1).astype(int)
    phase=[]
    for lo,hi in ((0,31),(32,54),(55,77),(78,100),(101,124),(125,156)):
        mask=(remaining>=lo)&(remaining<=hi)
        if mask.any():phase.append(dict(remaining=[lo,hi],logit_correction=stats(r[mask]),probability_change=stats((sigmoid(z+r)-sigmoid(z))[mask])))
    # Exactly two legal alternatives per root, in locked row order. This reads
    # only feature bytes; the reused development rollout labels stay unopened.
    y=np.fromfile(pairs,dtype='<f4').reshape(-1,986);assert len(y)==2048 and np.isfinite(y).all()
    p,c=outputs(w,y);p=p.reshape(1024,2);c=c.reshape(1024,2)
    old=p.argmax(axis=1);new=(p+c).argmax(axis=1)
    sign_changes=(old!=new)
    a=np.arange(1024)
    robust=sign_changes & ((p[a,old]-p[a,new])>1e-5) & (((p+c)[a,new]-(p+c)[a,old])>1e-5)
    result=dict(step=args.step,ordinary_logit_correction=stats(r),ordinary_probability_change=stats(sigmoid(z+r)-sigmoid(z)),phase=phase,
                legal_pair_roots=1024,ranking_changes=int(sign_changes.sum()),robust_logit_ranking_changes=int(robust.sum()),
                paired_common_logit_correction=stats(c.mean(axis=1)),paired_differential_logit_correction=stats(c[:,1]-c[:,0]),
                scope='Read-only CPU forward diagnostics on reused feature corpora. No rollout labels, selection, full native reroll policy claim or strength inference.',
                file_sha256={str(p):sha(p) for p in [Path(__file__),Path(stem+'.model'),ordinary,pairs]})
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('phase','file_sha256')},indent=2))
if __name__=='__main__':main()
