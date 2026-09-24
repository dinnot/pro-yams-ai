#!/usr/bin/env python3
"""Verify fixed-opponent integration from saved config, log and full replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import torch
import yaml


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    prefix='fixed_opponent_resume_smoke' if args.resume else 'fixed_opponent_smoke'
    step=3 if args.resume else 2
    log=Path('logs/exploration_1v1');directory=Path('checkpoints/exploration_1v1')/prefix
    stem=str(directory/f'checkpoint_step_{step}')
    output=log/(prefix+'_audit.json')
    if output.exists():
        raise ValueError('refusing overwrite')
    cfg=yaml.safe_load((directory/'config.yaml').read_text())['training']
    assert cfg['seed']==3500000000 and cfg['td_mode']=='mc_control'
    assert cfg['fixed_opponent_checkpoint']=='checkpoints/exploration_1v1/dp_duel_init/parent'
    assert cfg['past_opponent_probability']==1
    assert cfg['model']['loss_function']=='mse' and cfg['model']['tensor_version']==4
    text=(log/(prefix+'.log')).read_text()
    assert text.count('Loaded fixed opponent weights from: '+cfg['fixed_opponent_checkpoint'])==1
    assert 'Training complete.' in text
    torch.set_num_threads(2)
    p=dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
    assert int(p['training_step'])==step and int(p['input_size'])==1340
    assert int(p['unclipped_regression_targets'])==1 and int(p['margin_distribution_targets'])==0
    assert float(p['temperature'])==0 and all(torch.isfinite(v).all() for v in p.values())
    buffer=Path(stem+'.buffer')
    with buffer.open('rb') as f:
        magic,version,capacity,size,position,padding=struct.unpack('<IIiiii',f.read(24))
    dtype=np.dtype([('state','<f4',(1340,)),('target','<f8')],align=True)
    assert magic==0x52504c42 and version==1 and padding==0 and 0<size<capacity
    assert buffer.stat().st_size==24+size*dtype.itemsize and position==size
    replay=np.memmap(buffer,mode='r',offset=24,dtype=dtype,shape=(size,))
    x=replay['state'];y=replay['target']
    assert np.isfinite(x).all() and np.isfinite(y).all()
    filled=np.rint(x[:,582]*156).astype(int)
    assert np.array_equal(filled,x[:,:312:2].sum(1))
    boundaries=np.r_[0,np.flatnonzero(np.diff(filled)<=0)+1,size]
    lengths=np.diff(boundaries)
    assert np.isin(lengths,[78,156]).all()
    for begin,end in zip(boundaries[:-1],boundaries[1:]):
        delta=2 if end-begin==78 else 1
        assert np.all(np.diff(filled[begin:end])==delta)
    assert (lengths==78).any()
    full_games=int((lengths==156).sum());historical_games=int((lengths==78).sum())
    rows=list(csv.DictReader((log/prefix/'training_log.csv').open()))
    last=max(rows,key=lambda r:int(r['step']))
    assert int(last['step'])==step
    if not args.resume:
        assert len(lengths)==int(last['games_played']) and full_games<=cfg['self_play']['num_games']
    else:
        previous=json.loads((log/'fixed_opponent_smoke_audit.json').read_text())
        assert len(lengths)==previous['complete_replay_games']+int(last['games_played'])
    files=[str(directory/'config.yaml'),stem+'.model',str(log/(prefix+'.log')),__file__]
    result=dict(checkpoint=stem,step=step,seed=cfg['seed'],replay_rows=size,
        complete_replay_games=len(lengths),self_play_cohort_games=full_games,
        games_with_historical_seat_excluded=historical_games,
        fixed_opponent_loaded_once_per_process=True,all_state_and_target_values_finite=True,
        target_min=float(y.min()),target_max=float(y.max()),
        fraction_unclipped_targets_outside_unit_interval=float(np.mean((y<0)|(y>1))),
        file_sha256={p:digest(p) for p in files},
        scope='GPU integration and replay/config correctness; no strength evidence. Replay game segmentation uses exact afterstate occupancy and full completed trajectories.')
    with output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
