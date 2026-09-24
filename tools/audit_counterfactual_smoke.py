#!/usr/bin/env python3
"""Audit exploring-start replay against each completed game's collection log."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import torch
import yaml

LOG=Path('logs/exploration_1v1')
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    name='counterfactual_resume_smoke' if args.resume else 'counterfactual_smoke'
    step=3 if args.resume else 2
    directory=Path('checkpoints/exploration_1v1')/name;stem=str(directory/f'checkpoint_step_{step}')
    output=LOG/(name+'_audit.json');assert not output.exists()
    config=yaml.safe_load((directory/'config.yaml').read_text())['training']
    assert config['seed']==3600000000 and config['td_mode']=='mc_control'
    assert config['counterfactual_start_probability']==1 and config['counterfactual_max_value_gap']==.01
    assert config['counterfactual_root_copies']==20 and config['past_opponent_probability']==1
    assert config['fixed_opponent_checkpoint']=='checkpoints/exploration_1v1/dp_duel_init/parent'
    log=(LOG/(name+'.log')).read_text();assert 'Training complete.' in log
    assert log.count('Loaded fixed opponent weights from: '+config['fixed_opponent_checkpoint'])==1
    torch.set_num_threads(2)
    parameters=dict(torch.jit.load(stem+'.model',map_location='cpu').named_parameters())
    assert int(parameters['training_step'])==step and int(parameters['input_size'])==1340
    assert int(parameters['unclipped_regression_targets'])==1 and int(parameters['margin_distribution_targets'])==0
    assert float(parameters['temperature'])==0 and all(torch.isfinite(v).all() for v in parameters.values())
    buffer=Path(stem+'.buffer')
    with buffer.open('rb') as f:magic,version,capacity,size,position,padding=struct.unpack('<IIiiii',f.read(24))
    dtype=np.dtype([('state','<f4',(1340,)),('target','<f8')],align=True)
    assert magic==0x52504c42 and version==1 and padding==0 and 0<size<capacity and position==size
    assert buffer.stat().st_size==24+size*dtype.itemsize
    replay=np.memmap(buffer,mode='r',offset=24,dtype=dtype,shape=(size,))
    x=replay['state'];y=replay['target'];assert np.isfinite(x).all() and np.isfinite(y).all()
    assert y.min()>=-155.001 and y.max()<=156.001
    filled=np.rint(x[:,582]*156).astype(int);assert np.array_equal(filled,x[:,:312:2].sum(axis=1))
    collection=[];files=[stem+'.model',stem+'.buffer',str(directory/'config.yaml'),str(LOG/(name+'.log')),str(Path(__file__).resolve())]
    names=['counterfactual_smoke',name] if args.resume else [name]
    for run in names:
        path=LOG/run/'counterfactual_collection.csv'
        rows=list(csv.DictReader(path.open()));files.append(str(path))
        progress=list(csv.DictReader((LOG/run/'training_log.csv').open()))
        last=max(progress,key=lambda row:int(row['step']))
        assert len(rows)==int(last['games_played'])
        assert [int(r['game']) for r in rows]==list(range(len(rows)))
        collection.extend(rows)
    offset=0;interventions=0;extra_rows=0;historical=0
    for row in collection:
        n=int(row['learner_rows']);copies=int(row['extra_root_rows']);first=int(row['first_step'])
        changed=bool(int(row['intervened']));excluded=int(row['excluded_player'])
        assert n>0 and int(row['trajectory_steps'])==156
        assert copies==(19 if changed else 0) and (32<=first<=124 if changed else first==0)
        assert offset+n+copies<=size
        positions=filled[offset:offset+n]
        stride=2 if excluded>=0 else 1
        assert np.all(np.diff(positions)==stride)
        if changed:assert positions[0]==first+1
        else:assert positions[0] in ([1,2] if excluded>=0 else [1])
        assert positions[-1] in ([155,156] if excluded>=0 else [156])
        if copies:
            assert np.array_equal(x[offset+n:offset+n+copies],np.repeat(x[offset:offset+1],copies,axis=0))
            assert np.array_equal(y[offset+n:offset+n+copies],np.repeat(y[offset:offset+1],copies))
        offset+=n+copies;interventions+=changed;extra_rows+=copies;historical+=excluded>=0
    assert offset==size and interventions>=5 and historical>0
    if args.resume:
        before=Path('checkpoints/exploration_1v1/counterfactual_smoke/checkpoint_step_2.buffer')
        with before.open('rb') as f:old_header=struct.unpack('<IIiiii',f.read(24))
        old=np.memmap(before,mode='r',offset=24,dtype=dtype,shape=(old_header[3],))
        assert np.array_equal(old,replay[:len(old)])
        files.append(str(before))
    report=dict(step=step,seed=config['seed'],completed_games=len(collection),intervened_games=interventions,
        historical_games=historical,replay_rows=size,duplicated_root_rows=extra_rows,
        all_features_targets_finite=True,all_suffix_occupancies_and_duplicate_rows_verified=True,
        target_min=float(y.min()),target_max=float(y.max()),
        scope='Integration and numerical-health checks, including exact replay accounting. Root copies change training weight; they are not independent outcome observations.',
        file_sha256={p:digest(p) for p in files})
    with output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
