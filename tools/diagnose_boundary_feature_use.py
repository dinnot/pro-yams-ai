#!/usr/bin/env python3
"""Label-free inference ablations of learned boundary inputs on fixed pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

OUT=Path('logs/exploration_1v1/boundary_access_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(stem):return dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
def forward(w,x):
    assert bytes(w['architecture'].tolist()).decode()=='mlp'
    result=[]
    with torch.no_grad():
        for a in range(0,len(x),512):
            h=torch.from_numpy(x[a:a+512,:int(w['input_size'])].copy())
            for i in range(int(w['hidden_layers'])):h=torch.nn.functional.linear(h,w[f'hidden_blocks.{2*i}.weight'],w[f'hidden_blocks.{2*i}.bias']).relu()
            result.append(torch.nn.functional.linear(h,w['output.weight'],w['output.bias']).sigmoid().numpy().ravel())
    return np.concatenate(result)
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--step',type=int,required=True);args=parser.parse_args()
    target=OUT/f'feature_use_step_{args.step}.json';assert not target.exists();torch.set_num_threads(2)
    parent='checkpoints/endgame_pilot/sweep_v1/shell_155';stem=f'checkpoints/exploration_1v1/boundary_access_v1_selfplay/checkpoint_step_{args.step}'
    p=OUT/'paired_feature_coverage/features.f32';x=np.fromfile(p,dtype='<f4').reshape(2048,1082)
    w=weights(stem);assert int(w['training_step'])==args.step and int(w['tensor_version'])==6
    no_boundary=x.copy();no_boundary[:,1010:]=0
    no_g=x.copy();no_g[:,986:1010]=0
    predictions=dict(parent=forward(weights(parent),x),full=forward(w,x),zero_boundary=forward(w,no_boundary),zero_group_g=forward(w,no_g))
    assert all(np.isfinite(y).all() and ((y>=0)&(y<=1)).all() for y in predictions.values())
    choices={k:y.reshape(1024,2).argmax(axis=1) for k,y in predictions.items()}
    full=predictions['full'];boundary=full-predictions['zero_boundary'];g=full-predictions['zero_group_g']
    result=dict(step=args.step,roots=1024,full_rank_changes_vs_parent=int((choices['full']!=choices['parent']).sum()),
                boundary_ablation_rank_changes=int((choices['full']!=choices['zero_boundary']).sum()),
                group_g_ablation_rank_changes=int((choices['full']!=choices['zero_group_g']).sum()),
                probability_change_vs_parent_rms=rms(full-predictions['parent']),boundary_probability_contribution_rms=rms(boundary),
                group_g_probability_contribution_rms=rms(g),boundary_common_contribution_rms=rms(boundary.reshape(1024,2).mean(axis=1)),
                boundary_differential_contribution_rms=rms(np.diff(boundary.reshape(1024,2),axis=1)),
                scope='Reused close legal pairs, CPU FP32 fixed batch512, no outcome labels or strength selection. Zeroing learned inputs is a diagnostic intervention, not a retrained causal ablation. GroupG24 inputs also started with zero weights when upgrading the original V1 parent.',
                file_sha256={str(q):sha(q) for q in (Path(__file__),Path(stem+'.model'),Path(parent+'.model'),p)})
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='file_sha256'},indent=2))
if __name__=='__main__':main()
