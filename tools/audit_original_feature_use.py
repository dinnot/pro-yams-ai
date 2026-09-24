#!/usr/bin/env python3
"""Original Sweep inputs: sampled derivatives, variation and diagnostic interventions."""
import csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
import torch
OUT=Path('logs/exploration_1v1/original_feature_use')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):assert not p.exists();p.write_text(json.dumps(d,indent=2)+'\n')
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def main():
    torch.set_num_threads(2);plan=read(OUT/'plan.json')
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    w={k:v.detach() for k,v in torch.jit.load(plan['model'],map_location='cpu').named_parameters()}
    assert int(w['input_size'])==986 and int(w['hidden_layers'])==3 and int(w['hidden_width'])==256
    assert bytes(w['architecture'].tolist()).decode()=='mlp'
    def forward(x,activity=None):
        for i in range(3):
            x=torch.nn.functional.linear(x,w[f'hidden_blocks.{i*2}.weight'],w[f'hidden_blocks.{i*2}.bias']).relu()
            if activity is not None:activity[i]+=(x.detach()>0).sum(0).numpy()
        return torch.nn.functional.linear(x,w['output.weight'],w['output.bias'])
    def predict(x):
        with torch.no_grad():return np.concatenate([forward(torch.from_numpy(b.copy())).sigmoid().numpy().ravel() for b in np.array_split(x,max(1,(len(x)+511)//512))])
    states=np.memmap(plan['states'],mode='r',dtype='<f4').reshape(-1,986)
    indices=np.random.default_rng(plan['sample_seed']).choice(len(states),plan['sample_rows'],replace=False)
    np.save(OUT/'sample_indices.npy',indices)
    x=np.asarray(states[indices]);assert np.isfinite(x).all()
    mean=x.mean(0,dtype=np.float64);std=x.std(0,dtype=np.float64)
    gradient_max=np.zeros(986);gradient_abs=np.zeros(986);gradient_nonzero=np.zeros(986,dtype=np.int64)
    activity=[np.zeros(256,dtype=np.int64) for _ in range(3)]
    for batch in np.array_split(x,len(x)//512):
        t=torch.from_numpy(batch.copy()).requires_grad_(True);logits=forward(t,activity)
        g=torch.autograd.grad(logits.sum(),t)[0].detach().numpy()
        assert np.isfinite(g).all()
        gradient_max=np.maximum(gradient_max,np.abs(g).max(0));gradient_abs+=np.abs(g).sum(0,dtype=np.float64);gradient_nonzero+=(g!=0).sum(0)
    gradient_abs/=len(x)
    groups=plan['groups'];base_indices=[i for g in groups if not g.get('aggregate') for i in g['indices']]
    assert sorted(base_indices)==list(range(986))
    metadata=read(plan['candidate_metadata']);lengths=[len(r['actions']) for r in metadata['results']]
    candidates=np.fromfile(plan['candidates'],dtype='<f4').reshape(-1,986)
    assert sum(lengths)==len(candidates);offsets=np.r_[0,np.cumsum(lengths)]
    def choices(v):return np.asarray([a+v[a:b].argmax() for a,b in zip(offsets[:-1],offsets[1:])])
    original=predict(candidates);original_choices=choices(original);measurements=[]
    for group in groups:
        idx=group['indices'];row=dict(name=group['name'],inputs=len(idx),aggregate=group.get('aggregate',False),
            constant_inputs_on_sample=int((std[idx]==0).sum()),
            input_gradients_always_zero=int((gradient_max[idx]==0).sum()),
            mean_absolute_logit_gradient=float(gradient_abs[idx].mean()),
            mean_std_scaled_absolute_logit_gradient=float((gradient_abs[idx]*std[idx]).mean()))
        for mode in ['zero','mean']:
            changed=candidates.copy();changed[:,idx]=0 if mode=='zero' else mean[idx]
            values=predict(changed);selected=choices(values)
            robust=(original_choices!=selected)&(original[original_choices]-original[selected]>1e-5)&(values[selected]-values[original_choices]>1e-5)
            row[mode]=dict(rank_changes=int((selected!=original_choices).sum()),robust_rank_changes=int(robust.sum()),
                probability_rms_change=rms(values-original),maximum_probability_change=float(np.abs(values-original).max()))
        measurements.append(row);print(group['name'],row['input_gradients_always_zero'],row['zero']['robust_rank_changes'],row['mean']['robust_rank_changes'],flush=True)
    with (OUT/'per_input.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['index','mean','std','max_abs_logit_gradient','mean_abs_logit_gradient','nonzero_gradient_rows'])
        writer.writerows(zip(range(986),mean,std,gradient_max,gradient_abs,gradient_nonzero))
    result=dict(sample_rows=len(x),candidate_roots=len(lengths),candidate_rows=len(candidates),
        inactive_neurons_per_layer=[int((a==0).sum()) for a in activity],
        sampled_zero_gradient_input_indices=np.flatnonzero(gradient_max==0).tolist(),
        sampled_constant_input_indices=np.flatnonzero(std==0).tolist(),groups=measurements,scope=plan['scope'])
    write(OUT/'result.json',result)
    files=[Path(p) for p in plan['file_sha256']]+[p for p in OUT.iterdir() if p.is_file() and p.name!='driver.log']
    # The large anchor corpus is referenced by its hash; preserve selected rows instead of another full copy.
    x.astype('<f4').tofile(OUT/'sampled_states.f32');files.append(OUT/'sampled_states.f32')
    archive=OUT/'frozen';archive.mkdir();records={}
    for i,p in enumerate(dict.fromkeys(files)):
        if str(p)==plan['states']:
            assert sha(p)==plan['file_sha256'][str(p)];records[str(p)]=dict(sha256=sha(p),external_large_input=True);continue
        target=archive/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h;records[str(p)]=dict(sha256=h,archive_path=str(target))
    write(OUT/'archive.json',dict(files=records,verified_artifacts=len(records)))
if __name__=='__main__':main()
