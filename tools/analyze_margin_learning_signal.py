#!/usr/bin/env python3
"""Decompose native distributional predictions on a fixed saved replay sample."""
from pathlib import Path
import hashlib
import json
import numpy as np

LOG=Path('logs/exploration_1v1')
output=LOG/'margin_learning_signal.json'
if output.exists():
    raise ValueError('refusing overwrite')
def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
sample=json.loads((LOG/'margin_learning_sample.json').read_text())
for path,sha in sample['file_sha256'].items():
    assert digest(path)==sha
x=np.fromfile(LOG/'margin_learning_sample.states.f32',dtype='<f4').reshape(-1,1340)
y=np.fromfile(LOG/'margin_learning_sample.targets.f64',dtype='<f8')
assert len(y)==len(x)==sample['rows']
filled=np.rint(x[:,582]*156).astype(int)
assert np.array_equal(filled,x[:,:312:2].sum(1))
magnitude=np.searchsorted([500,1500,3000,6000,12000,24000,48000],abs(y),side='right')
index=np.where(y>0,8+magnitude,7-magnitude)
binary=(y>0).astype(float)+.5*(y==0)
result=dict(sample=sample,models={},scope='Native C++ predictions on a random sample of the update-2000 training replay. Not held-out calibration, causal attribution or strength. Full margin cross entropy decomposes into win/loss cross entropy and conditional margin-magnitude cross entropy; draws split evenly across adjacent zero bins.')
files=[Path(__file__),LOG/'margin_learning_sample.json']
for label in ('initial','step_2000','step_4000'):
    path=LOG/f'margin_learning_{label}.f32'
    lockpath=LOG/f'margin_learning_{label}.lock.json'
    lock=json.loads(lockpath.read_text())
    for p,sha in lock['file_sha256'].items():
        assert digest(p)==sha
    files += [path,lockpath]
    a=np.fromfile(path,dtype='<f4').reshape(-1,17).astype(float)
    assert len(a)==len(y) and np.isfinite(a).all()
    prob,logp=a[:,0],a[:,1:]
    lognegative=np.logaddexp.reduce(logp[:,:8],axis=1)
    logpositive=np.logaddexp.reduce(logp[:,8:],axis=1)
    assert np.max(abs(np.exp(logpositive)-prob))<2e-6
    assert np.max(abs(np.exp(lognegative)+np.exp(logpositive)-1))<2e-6
    full=-logp[np.arange(len(y)),index]
    full[y==0]=-.5*(logp[y==0,7]+logp[y==0,8])
    bce=-binary*logpositive-(1-binary)*lognegative
    conditional=full-bce
    assert conditional.min()>-2e-6
    result['models'][label]={'checkpoint':lock['checkpoint'],'by_cells_filled':{}}
    for lo,hi in [(1,156),(1,52),(53,104),(105,156)]:
        mask=(filled>=lo)&(filled<=hi)
        assert mask.any()
        result['models'][label]['by_cells_filled'][f'{lo}-{hi}']=dict(
            rows=int(mask.sum()),margin_ce=float(full[mask].mean()),
            win_loss_bce=float(bce[mask].mean()),conditional_margin_ce=float(conditional[mask].mean()),
            win_loss_brier=float(np.mean((prob[mask]-binary[mask])**2)))
result['file_sha256']={str(p):digest(p) for p in files}
with output.open('x') as f:
    json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result,indent=2))
