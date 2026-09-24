#!/usr/bin/env python3
"""Run the registered direct-search screen and gated confirmation serially."""
from pathlib import Path
import subprocess
from evaluate_direct_search import read,verify,write_once,digest

log=Path('logs/exploration_1v1')
plan=read(log/'direct_search_plan.json');verify(plan['file_sha256'])
write_once(log/'direct_search_cycle.lock.json',{'plan_sha256':digest(log/'direct_search_plan.json'),'driver_sha256':digest(__file__)})
for phase in ['screen','confirm']:
    with (log/('direct_search_'+phase+'.driver.log')).open('x') as f:
        subprocess.run(['python3','tools/evaluate_direct_search.py','--phase',phase],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('Completed',phase,flush=True)
selected=read(log/'direct_search_selected_candidate.json')
write_once(log/'direct_search_cycle.complete.json',{'selected':selected,'confirmation_ran':selected['confirmation_gate_passed']})
print('Direct-search cycle completed.',flush=True)
