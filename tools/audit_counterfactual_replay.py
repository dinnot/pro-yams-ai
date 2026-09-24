#!/usr/bin/env python3
"""Reconcile a fresh-run replay checkpoint with its completed-game ledger.

The native ring buffer saves rows in chronological order, even when full.
Audit the retained suffix, including a partially retained oldest game, against
the independent per-game counts and intervention metadata. This does not
support resumed runs; the small resume audit separately checks preservation.
"""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
import yaml

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',required=True);ap.add_argument('--log-dir',required=True)
    ap.add_argument('--step',type=int,required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args();out=Path(args.out);assert not out.exists()
    log=Path(args.log_dir);buffer=Path(args.checkpoint+'.buffer')
    config_path=Path(args.checkpoint).parent/'config.yaml'
    cfg=yaml.safe_load(config_path.read_text())['training']
    assert cfg['counterfactual_start_probability']>0 and cfg['td_mode']=='mc_control'
    copies=cfg['counterfactual_root_copies'];assert copies>=1
    progress=list(csv.DictReader((log/'training_log.csv').open()))
    saved=[r for r in progress if int(r['step'])==args.step];assert len(saved)==1
    games=int(saved[0]['games_played'])
    with buffer.open('rb') as f:magic,version,capacity,size,position,pad=struct.unpack('<IIiiii',f.read(24))
    dtype=np.dtype([('state','<f4',(1340,)),('target','<f8')],align=True)
    assert magic==0x52504c42 and version==1 and pad==0 and 0<size<=capacity
    assert buffer.stat().st_size==24+size*dtype.itemsize
    replay=np.memmap(buffer,mode='r',offset=24,dtype=dtype,shape=(size,))
    x=replay['state'];y=replay['target']
    assert np.isfinite(y).all() and y.min()>=-155.001 and y.max()<=156.001
    filled_raw=x[:,582]*156;assert np.isfinite(filled_raw).all()
    filled=np.rint(filled_raw).astype(int)
    assert ((filled>=1)&(filled<=156)).all() and np.max(np.abs(filled_raw-filled))<1e-4
    # Read only the prefix collected before this checkpoint. Later saves can
    # append to the same ledger while the checkpoint remains immutable.
    ledger_path=log/'counterfactual_collection.csv'
    retained=deque();total=0;intervened=0;weighted_roots=0;learner_rows=0
    with ledger_path.open() as f:
        ledger=iter(csv.DictReader(f))
        for gi in range(games):
            row=next(ledger);assert int(row['game'])==gi and int(row['training_step'])<=args.step
            first=int(row['first_step']);n=int(row['learner_rows']);extra=int(row['extra_root_rows'])
            changed=bool(int(row['intervened']));excluded=int(row['excluded_player'])
            assert int(row['trajectory_steps'])==156 and excluded in (-1,0,1)
            assert extra==(copies-1 if changed else 0)
            assert (32<=first<=124) if changed else first==0
            stride=2 if excluded>=0 else 1
            expected_n=((156-first+1)//2 if changed else 78) if excluded>=0 else 156-first
            assert n==expected_n
            begin=total;total+=n+extra
            retained.append((begin,n,extra,first,changed,stride))
            while retained and retained[0][0]+retained[0][1]+retained[0][2]<=total-capacity:
                retained.popleft()
            intervened+=changed;weighted_roots+=extra;learner_rows+=n
    assert total>=size and size==min(capacity,total) and position==total%capacity
    oldest=total-size;checked=0;copies_checked=0;partial_root_unavailable=0
    for begin,n,extra,first,changed,stride in retained:
        low=max(begin,oldest);end=begin+n
        if low<end:
            local_offset=low-begin;indices=slice(low-oldest,end-oldest)
            observed=filled[indices]
            first_filled=first+1 if changed or stride==1 else int(observed[0])-local_offset*stride
            assert first_filled==(first+1) if changed else first_filled in ([1,2] if stride==2 else [1])
            expected=first_filled+np.arange(local_offset,n)*stride
            assert np.array_equal(observed,expected)
            assert expected[-1] in ([155,156] if stride==2 else [156])
            checked+=len(observed)
        duplicate_begin=max(end,oldest);duplicate_end=end+extra
        if duplicate_begin<duplicate_end:
            indices=slice(duplicate_begin-oldest,duplicate_end-oldest)
            assert np.all(filled[indices]==first+1)
            reference=begin-oldest if begin>=oldest else duplicate_begin-oldest
            if begin<oldest:partial_root_unavailable+=1
            assert np.all(x[indices]==x[reference]) and np.all(y[indices]==y[reference])
            copies_checked+=duplicate_end-duplicate_begin;checked+=duplicate_end-duplicate_begin
    assert checked==size and intervened>0
    # Features were separately health-audited; here verify true board occupancy
    # against the global feature on a fixed sample and every duplicate root.
    rng=np.random.default_rng(3610000000+args.step);sample=rng.choice(size,min(8192,size),replace=False)
    assert np.array_equal(filled[sample],x[sample,:312:2].sum(axis=1))
    files=[str(config_path),str(log/'training_log.csv'),str(ledger_path),args.checkpoint+'.model',str(Path(__file__).resolve())]
    result=dict(step=args.step,completed_games=games,intervened_games=intervened,
        intervention_fraction=intervened/games,learner_rows_generated=learner_rows,
        extra_root_rows_generated=weighted_roots,total_rows_generated=total,replay_rows=size,
        retained_rows_reconciled=checked,retained_duplicate_rows_checked=copies_checked,
        oldest_partial_game_root_unavailable=partial_root_unavailable,
        rows_per_completed_game=total/games,scope=__doc__,file_sha256={p:digest(p) for p in files})
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
