#!/usr/bin/env python3
"""Independently reconstruct native/section legal masks; summarize relaxation."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

OUT=Path('logs/exploration_1v1/section_access')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mask(indices):return sum(1<<int(i) for i in indices)
def summary(rows):
    active=[r for r in rows if r['native_mask']]
    return dict(section_queries=len(rows),currently_accessible=len(active),
        currently_accessible_dp_extra_choices=sum(bool(r['dp_mask']&~r['native_mask']) for r in active),
        currently_accessible_dp_missing_choices=sum(bool(r['native_mask']&~r['dp_mask']) for r in active),
        inaccessible_sections_with_dp_choices=sum(not r['native_mask'] and bool(r['dp_mask']) for r in rows))
def main():
    plan=json.loads((OUT/'plan.json').read_text())
    for p,h in plan['file_sha256'].items():assert sha(p)==h,p
    x=np.fromfile(plan['input'],dtype='<f4').reshape(-1,986);assert len(x)==4096
    filled=np.rint(x[:,:312:2]).astype(bool).reshape(-1,2,6,13)
    with (OUT/'results.csv').open() as f:rows=list(csv.DictReader(f))
    ints=['index','remaining','player','column','section','empty','native_mask','dp_mask','upper_direction']
    seen=set();directions=[]
    for r in rows:
        for k in ints:r[k]=int(r[k])
        key=tuple(r[k] for k in ('index','player','column','section'));assert key not in seen;seen.add(key)
        i,p,c,s=key;a=filled[i,p,c];empty=np.flatnonzero(~a).tolist()
        assert r['remaining']==156-filled[i].sum()
        if c==0:legal=empty[:1]
        elif c==2:legal=empty[-1:]
        elif c in (1,4):legal=empty
        elif not a.any():legal=[5,6] if c==3 else empty
        else:legal=[j for j in empty if a[(j-1)%13] or a[(j+1)%13]]
        offset,count=((0,6),(6,2),(8,5))[s];sub=a[offset:offset+count]
        empties=np.flatnonzero(~sub).tolist();assert r['empty']==len(empties)>0
        native=mask([j-offset for j in legal if offset<=j<offset+count]);assert native==r['native_mask']
        if c==0:valid=empties[:1]
        elif c==2:valid=empties[-1:]
        elif c in (1,4) or not sub.any():valid=empties
        else:valid=[j for j in empties if (j>0 and sub[j-1]) or (j+1<count and sub[j+1])]
        assert mask(valid)==r['dp_mask']
        if r['upper_direction']:
            assert s==0 and len(empties)==6 and c in (3,5) and native in (1,32)
            gap=float(r['upper_relaxed_ev'])-float(r['upper_directional_ev']);assert gap>=-1e-3
            directions.append(dict(index=i,column=c,gap=gap,relaxed=float(r['upper_relaxed_ev']),directional=float(r['upper_directional_ev'])))
    expected=sum(not filled[i,p,c,o:o+n].all() for i in range(len(x)) for p in range(2) for c in range(6) for o,n in ((0,6),(6,2),(8,5)))
    assert len(rows)==expected
    result=dict(positions=len(x),**summary(rows),by_column={str(c):summary([r for r in rows if r['column']==c]) for c in range(6)},
        by_remaining_band={f'{lo}-{hi}':summary([r for r in rows if lo<=r['remaining']<=hi]) for lo,hi in ((0,31),(32,54),(55,77),(78,100),(101,124),(125,156))},
        native_and_dp_masks_independently_verified=len(rows),
        directional_upper_comparison=dict(cases=len(directions),mean_gap=float(np.mean([r['gap'] for r in directions])),
            median_gap=float(np.median([r['gap'] for r in directions])),max_gap=float(max(r['gap'] for r in directions)),
            scope='DP raw upper EV including upper bonus at minimum6 section turns, static existing Golden thresholds. Feasible monotone completion versus relaxed any-start section DP. Not full-game regret or a proven upper bound on real dynamic-column value.'),
        scope=plan['scope']+' Positions are a correlated reused afterstate sample; query rates are not independent game prevalence. Inaccessible-section DP values forecast future opportunities and are not automatically errors.')
    target=OUT/'analysis.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n')
    paths=[Path(p) for p in plan['file_sha256']]+[Path(__file__)]+list(OUT.iterdir())
    archive=OUT/'frozen';archive.mkdir();records={}
    for i,p in enumerate(dict.fromkeys(paths)):
        if not p.is_file():continue
        target=archive/f'{i:03d}_{p.name}';shutil.copy2(p,target);h=sha(p);assert sha(target)==h
        records[str(p)]=dict(sha256=h,archive_path=str(target))
    (OUT/'archive.json').write_text(json.dumps(dict(verified_artifacts=len(records),files=records),indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
