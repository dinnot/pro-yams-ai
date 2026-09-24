#!/usr/bin/env python3
"""Audit the complete per-turn records of the frozen TD trace diagnostic."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

log=Path('logs/exploration_1v1')
completed=json.loads((log/'td_trace_cycle.complete.json').read_text())
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
audits=[]
for entry in completed['reports']:
    name=entry['name'];report=entry['report'];path=log/(name+'.json.turns.csv')
    assert digest(path)==entry['csv_sha256']
    with path.open() as f:rows=list(csv.DictReader(f))
    rows.sort(key=lambda r:(int(r['game']),int(r['turn'])))
    assert len(rows)==report['games']*156
    targets=[];uncut=[];weights=[];horizons=[];flags=[]
    for index,row in enumerate(rows):
        game,turn=divmod(index,156)
        assert int(row['game'])==game and int(row['turn'])==turn+1 and int(row['seed'])==report['seed_start']+game
        # The engine randomizes the first player; alternate from that game's first actor.
        first=int(rows[game*156]['actor'])
        assert first in [0,1] and int(row['actor'])==(first+turn)%2
        targets.append(float(row['td_target']));uncut.append(float(row['uncut_target']))
        weights.append(float(row['terminal_weight']));horizons.append(float(row['weighted_horizon']));flags.append(int(row['exploratory']))
    t,u,w,h,e=[np.array(x).reshape(-1,156) for x in [targets,uncut,weights,horizons,flags]]
    assert all(np.isfinite(x).all() for x in [t,u,w,h])
    assert np.isin(e,[0,1]).all() and w.min()>=0 and w.max()<=1
    expected=np.ones_like(w);expected_h=np.zeros_like(h)
    for i in range(154,-1,-1):
        expected[:,i]=np.where(e[:,i+1],0,.95*expected[:,i+1])
        expected_h[:,i]=np.where(e[:,i+1],1,1+.95*expected_h[:,i+1])
    assert np.max(abs(w-expected))<1e-12 and np.max(abs(h-expected_h))<1e-12
    summary=report['all']
    for actual,key in [(e.mean(),'exploratory_turn_fraction'),((w==0).mean(),'zero_direct_terminal_weight_fraction'),(w.mean(),'mean_direct_terminal_weight'),(h.mean(),'mean_weighted_backup_horizon'),(np.sqrt(np.mean((t-u)**2)),'actual_vs_uncut_target_rms')]:
        assert abs(actual-summary[key])<1e-10,(name,key)
    audits.append({'name':name,'rows':len(rows),'csv_sha256':digest(path),'seed_turn_actor_and_recursion_checks':True})
with (log/'td_trace_csv_audit.json').open('x') as f:json.dump(audits,f,indent=2);f.write('\n')
print('Passed complete per-turn audits:',sum(a['rows'] for a in audits),'rows.')
