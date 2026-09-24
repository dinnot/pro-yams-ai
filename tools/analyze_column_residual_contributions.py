#!/usr/bin/env python3
"""Decompose actual C++ checkpoint logits; this is a mechanism diagnostic only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',required=True)
    p.add_argument('--states',default='logs/exploration_1v1/dp_duel_verification.f32')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--initial',default='checkpoints/exploration_1v1/column_residual_init/parent')
    p.add_argument('--out',required=True)
    args=p.parse_args()
    if Path(args.out).exists():raise ValueError('refusing overwrite')
    values=np.fromfile(args.predictions,dtype='<f4').reshape(-1,3).astype('float64')
    states=np.fromfile(args.states,dtype='<f4').reshape(-1,1340)
    if len(values)!=len(states) or not np.isfinite(values).all():raise ValueError('invalid predictions')
    filled=np.rint(states[:,582]*156).astype(int)
    if (filled<0).any() or (filled>156).any():raise ValueError('invalid phase values')
    def summarize(rows):
        initial,flat,full=rows.T
        a,b=flat-initial,full-flat;total=full-initial
        rms=lambda v:float(np.sqrt(np.mean(v*v)))
        norm=np.linalg.norm(a)*np.linalg.norm(b)
        sigmoid=lambda v:1/(1+np.exp(-np.clip(v,-700,700)))
        return {'rows':len(rows),'flat_change_logit_rms':rms(a),'structured_logit_rms':rms(b),
            'total_change_logit_rms':rms(total),'flat_structured_cosine':float(a@b/norm) if norm else None,
            'total_change_probability_rms':rms(sigmoid(full)-sigmoid(initial)),
            'structured_probability_effect_rms':rms(sigmoid(full)-sigmoid(flat))}
    result={'checkpoint':args.checkpoint,'initial':args.initial,'all':summarize(values),'by_cells_filled':{},
        'scope':'Fixed-state decomposition of actual C++ model predictions. Negative component cosine indicates cancellation on these states; it does not establish causality, generalization or strength.',
        'file_sha256':{p:digest(p) for p in [args.predictions,args.states,args.checkpoint+'.model',args.initial+'.model',__file__,'tools/export_column_residual_predictions.cc','/tmp/column_residual_predictions']}}
    for lo,hi in [(0,51),(52,103),(104,156)]:
        rows=values[(filled>=lo)&(filled<=hi)]
        if len(rows):result['by_cells_filled'][f'{lo}-{hi}']=summarize(rows)
    with Path(args.out).open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
