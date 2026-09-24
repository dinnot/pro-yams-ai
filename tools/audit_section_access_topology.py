#!/usr/bin/env python3
"""Exhaust the fill-mask identity behind fixed-boundary directional forecasts."""
import hashlib
import json
from pathlib import Path

def native(mask,col):
    empty=[r for r in range(13) if not mask>>r&1]
    if not mask:return [5,6] if col==3 else empty
    return [r for r in empty if mask>>((r-1)%13)&1 or mask>>((r+1)%13)&1]

def section(mask,col,offset,n):
    sub=(mask>>offset)&((1<<n)-1)
    if not mask:return [r-offset for r in native(mask,col) if offset<=r<offset+n]
    left=bool(mask>>((offset-1)%13)&1);right=bool(mask>>((offset+n)%13)&1)
    return [r for r in range(n) if not sub>>r&1 and
            ((r>0 and sub>>(r-1)&1) or (r+1<n and sub>>(r+1)&1) or (r==0 and left) or (r==n-1 and right))]

def main():
    checks=0;directional=0;transitions=0
    for col in (3,5):
        for mask in range(1<<13):
            for offset,n in ((0,6),(6,2),(8,5)):
                reference=[r-offset for r in native(mask,col) if offset<=r<offset+n]
                assert reference==section(mask,col,offset,n);checks+=1
                if mask>>offset&((1<<n)-1) or reference not in ([0],[n-1]):continue
                # Freeze all outside cells and complete just this section.
                # Every successive native choice must equal the corresponding
                # existing UP/DOWN table's forced next cell, without extra
                # section choices appearing partway through completion.
                order=list(range(n)) if reference==[0] else list(reversed(range(n)))
                current=mask
                for r in order:
                    assert section(current,col,offset,n)==[r]
                    current|=1<<(offset+r);transitions+=1
                assert not section(current,col,offset,n);directional+=1
    out=Path('logs/exploration_1v1/section_access/topology_oracle.json');assert not out.exists()
    result=dict(all_masks_including_unreachable=True,native_vs_fixed_boundary_masks_checked=checks,
                single_edge_empty_section_completion_cases=directional,forced_native_placements_checked=transitions,
                scope='Independent mathematical exhaustive fill-mask check. Full-board adjacency formula was separately matched to native C++ on95307 corpus queries. Fixed outside cells only; no evolving opponent thresholds, opportunity timing or playing-strength claim.',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
