#!/usr/bin/env python3
"""Reconcile feature audit with recorded native NN values and preserved artifacts."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
import torch
OUT=Path('logs/exploration_1v1/original_feature_use')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
torch.set_num_threads(2);plan=read(OUT/'plan.json');result=read(OUT/'result.json')
for p,h in plan['file_sha256'].items():assert sha(p)==h,p
for p,r in read(OUT/'archive.json')['files'].items():
 assert sha(p)==r['sha256'],p
 if 'archive_path' in r:assert sha(r['archive_path'])==r['sha256']
metadata=read(plan['candidate_metadata']);positions=Path(metadata['positions']);roots=read(positions)
expected=np.array([a['nn_value'] for root in roots for a in root['alternatives']])
x=np.fromfile(plan['candidates'],dtype='<f4').reshape(-1,986);assert len(x)==len(expected)
w={k:v.detach() for k,v in torch.jit.load(plan['model'],map_location='cpu').named_parameters()};pred=[]
with torch.no_grad():
 for batch in np.array_split(x,max(1,(len(x)+511)//512)):
  h=torch.from_numpy(batch.copy())
  for i in range(3):h=torch.nn.functional.linear(h,w[f'hidden_blocks.{i*2}.weight'],w[f'hidden_blocks.{i*2}.bias']).relu()
  pred.append(torch.nn.functional.linear(h,w['output.weight'],w['output.bias']).sigmoid().numpy().ravel())
error=float(np.max(np.abs(np.concatenate(pred)-expected)));assert error<=1e-5,error
with (OUT/'per_input.csv').open() as f:rows=list(csv.DictReader(f))
assert len(rows)==986 and all(float(r['max_abs_logit_gradient'])>0 for r in rows)
assert all(float(r['std'])>0 for r in rows)
indices=np.load(OUT/'sample_indices.npy');sample=np.fromfile(OUT/'sampled_states.f32',dtype='<f4').reshape(-1,986)
original=np.memmap(plan['states'],mode='r',dtype='<f4').reshape(-1,986)
assert np.array_equal(sample,original[indices]) and len(set(indices.tolist()))==65536
r=dict(native_saved_prediction_rows=len(x),max_native_saved_probability_error=error,
 verified_artifacts=read(OUT/'archive.json')['verified_artifacts'],sampled_rows_exact=True,
 nonzero_local_gradient_inputs=986,scope='Read-only reconciliation. Local sensitivity is not feature usefulness or training benefit.',
 file_sha256={str(p):sha(p) for p in [Path(__file__),positions,OUT/'result.json',OUT/'archive.json',OUT/'per_input.csv']})
target=OUT/'verification.json';assert not target.exists();target.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
