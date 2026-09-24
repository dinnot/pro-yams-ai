#!/usr/bin/env python3
"""Wait for the registered strength cycle, then measure TD trace cuts; no training."""
import json
from pathlib import Path
import subprocess
import time
from evaluate_column_residual_selfplay import digest,read,verify_files,write_once

LOG=Path('logs/exploration_1v1')


def main():
    plan=read(LOG/'td_trace_plan.json')
    verify_files(plan['file_sha256'])
    driver=['python3','tools/finish_column_residual_cycle.py']
    def matches(pid):
        try:return [s.decode() for s in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if s]==driver
        except (FileNotFoundError,ProcessLookupError,PermissionError):return False
    complete=LOG/'column_residual_cycle.complete.json'
    pids=[int(p.name) for p in Path('/proc').iterdir() if p.name.isdigit() and matches(int(p.name))]
    if not complete.exists() and len(pids)!=1:raise ValueError('no unique live registered strength-cycle driver')
    write_once(LOG/'td_trace_cycle.lock.json',{'plan_sha256':digest(LOG/'td_trace_plan.json'),
        'driver_sha256':digest(__file__),'dependency_driver_pid':pids[0] if pids else None})
    print('Waiting for registered strength cycle',pids,flush=True)
    while not complete.exists():
        if not matches(pids[0]):raise ValueError('strength driver stopped before completion')
        time.sleep(5)
    dependency=read(LOG/'column_residual_selfplay_plan.json')
    verify_files(dependency['file_sha256'])
    result=read(complete)
    if result['confirmation_ran']:
        confirmation=read(LOG/'column_residual_confirmation.analysis.json')
        if confirmation['ci99'][0]>.5:
            write_once(LOG/'td_trace_cycle.complete.json',{'skipped':'structured policy passed independent confirmation; inspect promotion before additional experiments'})
            print('Independent strength improvement found; further diagnostic skipped.',flush=True)
            return
    verify_files(plan['file_sha256'])
    reports=[]
    for run in plan['runs']:
        name=run['name'];out=LOG/(name+'.json')
        command=[plan['binary'],plan['checkpoint'],str(run['temperature']),str(run['games']),str(run['seed']),str(out)]
        write_once(LOG/(name+'.command.json'),command)
        with (LOG/(name+'.log')).open('x') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
        report=read(out)
        if report['standard_target_checks']!=run['games']*156 or report['seed_start']!=run['seed'] or report['device']!='cuda':
            raise ValueError('diagnostic protocol mismatch')
        reports.append({'name':name,'report_sha256':digest(out),'csv_sha256':digest(str(out)+'.turns.csv'),'report':report})
        print('Completed',name,'exploratory fraction',report['all']['exploratory_turn_fraction'],flush=True)
    verify_files(plan['file_sha256'])
    write_once(LOG/'td_trace_cycle.complete.json',{'reports':reports,'scope':'Trace-cut measurement only; no strength or causal conclusion.'})
    with Path('exploration_1v1_results.md').open('a') as f:
        f.write('\n### Frozen-policy TD trace diagnostic completed\n\n')
        for entry in reports:
            r=entry['report'];a=r['all']
            f.write(f"{entry['name']}: {r['games']} measured games, temperature {r['temperature']}, exploratory turns {100*a['exploratory_turn_fraction']:.3f}%, mean weighted backup horizon {a['mean_weighted_backup_horizon']:.4f}, direct terminal-weight zero in {100*a['zero_direct_terminal_weight_fraction']:.3f}% of afterstates. All {r['standard_target_checks']} calculated targets matched the standard extractor.\n\n")
        f.write('These frozen expanded-Sweep-v1 self-play diagnostics exclude historical opponents and do not train a model. Per-turn CSVs and phase summaries are retained. Counterfactual uncut labels do not establish the correct off-policy target or stronger play. See `td_trace_cycle.complete.json` and the individual reports.\n')
    print('Trace diagnostic completed.',flush=True)


if __name__=='__main__':main()
