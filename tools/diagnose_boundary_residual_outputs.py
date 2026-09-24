#!/usr/bin/env python3
"""Label-free measure of boundary-only corrections on previously exported legal pairs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
OUT=Path('logs/exploration_1v1/boundary_residual_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--step',type=int,required=True);a=ap.parse_args();torch.set_num_threads(2)
    target=OUT/f'outputs_step_{a.step}.json';assert not target.exists()
    stem=f'checkpoints/exploration_1v1/boundary_residual_v1_selfplay/checkpoint_step_{a.step}'
    pair_path=Path('logs/exploration_1v1/boundary_access_v1/paired_feature_coverage/features.f32')
    x=torch.from_numpy(np.fromfile(pair_path,dtype='<f4').reshape(2048,1082).copy())
    w=dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
    assert bytes(w['architecture'].tolist()).decode()=='boundary_residual'
    assert int(w['training_step'])==a.step and int(w['input_size'])==1082 and int(w['tensor_version'])==6
    parent_path='checkpoints/endgame_pilot/sweep_v1/shell_155.model';pw=dict(torch.jit.load(parent_path,map_location='cpu').named_parameters())
    assert all(torch.equal(w[k],v) for k,v in pw.items() if k.startswith(('hidden_blocks.','output.')))
    values=[];parent_values=[];corrections=[]
    with torch.no_grad():
        for batch in x.split(512):
            h=batch[:,:986].contiguous()
            for i in range(3):h=torch.nn.functional.linear(h,w[f'hidden_blocks.{2*i}.weight'],w[f'hidden_blocks.{2*i}.bias']).relu()
            logit=torch.nn.functional.linear(h,w['output.weight'],w['output.bias'])
            dp=batch[:,1010:1082]
            context=torch.cat([dp,batch[:,582:583],(logit/4).tanh(),batch[:,579:580],batch[:,581:582]],1)
            gate=torch.nn.functional.linear(context,w['boundary_gate.0.weight'],w['boundary_gate.0.bias']).relu()
            gate=torch.nn.functional.linear(gate,w['boundary_gate.2.weight'],w['boundary_gate.2.bias'])
            delta=(gate*dp).sum(1,keepdim=True)
            values.append((logit+delta).sigmoid().numpy().ravel());parent_values.append(logit.sigmoid().numpy().ravel());corrections.append(delta.numpy().ravel())
    full=np.concatenate(values);parent=np.concatenate(parent_values);correction=np.concatenate(corrections);change=full-parent
    inactive=(x[:,1010:].count_nonzero(dim=1)==0).numpy();assert (change[inactive]==0).all()
    assert all(np.isfinite(v).all() for v in [full,parent,correction])
    result=dict(step=a.step,roots=1024,rank_changes_vs_parent=int((full.reshape(-1,2).argmax(1)!=parent.reshape(-1,2).argmax(1)).sum()),
        probability_change_rms=rms(change),probability_common_change_rms=rms(change.reshape(-1,2).mean(1)),
        probability_differential_change_rms=rms(np.diff(change.reshape(-1,2),axis=1)),logit_correction_rms=rms(correction),
        logit_common_correction_rms=rms(correction.reshape(-1,2).mean(1)),logit_differential_correction_rms=rms(np.diff(correction.reshape(-1,2),axis=1)),
        feature_inactive_rows=int(inactive.sum()),inactive_predictions_exact=True,
        scope='Reused1024 legal pairs, CPU FP32 batch512, checkpoint tensor arithmetic matching native forward. No labels, tuning, candidate selection or strength conclusion.',
        file_sha256={str(p):sha(p) for p in [Path(__file__),Path(stem+'.model'),Path(parent_path),pair_path]})
    target.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='file_sha256'},indent=2))
if __name__=='__main__':main()
