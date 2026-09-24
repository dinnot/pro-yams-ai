#!/usr/bin/env python3
"""Fixed direct-search gameplay screen and independent confirmation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

LOG = Path('logs/exploration_1v1')

def read(path):return json.loads(Path(path).read_text())
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_once(path,data):
    if path.exists():
        if read(path)!=data:raise ValueError('existing artifact differs: '+str(path))
        return
    with path.open('x') as f:json.dump(data,f,indent=2);f.write('\n')
def verify(hashes):
    for path,sha in hashes.items():
        if digest(path)!=sha:raise ValueError('frozen artifact changed: '+path)

def evaluate(plan,phase):
    name='direct_search_'+('screen' if phase=='screen' else 'confirmation')
    games=plan[phase+'_games'];seed=plan[phase+'_seed']
    command=[plan['evaluator'],'--a',plan['parent'],'--b',plan['parent'],
        '--games',str(games),'--seed',str(seed),'--device',plan['device'],
        '--workers',str(plan['workers']),'--cohort',str(plan['cohort']),
        '--verify-reference','0','--search-top-k','4','--search-mix','1',
        '--capture-games','64','--verify-chance','256','--out',str(LOG/(name+'.json'))]
    lock={'command':command,'plan_sha256':digest(LOG/'direct_search_plan.json'),
          'driver_sha256':digest(__file__)}
    write_once(LOG/(name+'.lock.json'),lock)
    report_path=LOG/(name+'.json')
    if not report_path.exists():
        write_once(LOG/(name+'.command.json'),command)
        with (LOG/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    verify(plan['file_sha256'])
    d=read(report_path)
    for key,value in {'a':[plan['parent']],'b':[plan['parent']],'games':games,
        'seed_start':seed,'device':plan['device'],'workers':plan['workers'],
        'cohort':plan['cohort'],'lucky_yams':True,'dp_mode':'real','verified_reference_games':0}.items():
        if d[key]!=value:raise ValueError('match protocol differs: '+key)
    for key,value in {'top_k':4,'mix':1.0,'proposal_only':False,'extra_diverse_challenger':True,
        'min_remaining':32,'max_remaining':124,'leaf_policy':[plan['parent']]}.items():
        if d['search'][key]!=value:raise ValueError('search policy differs: '+key)
    if d['search']['chance_checks']<256:raise ValueError('missing chance-independence checks')
    result=json.loads(subprocess.check_output(['python3','tools/analyze_policy_match.py',str(report_path)],text=True))
    result['evaluation_lock_sha256']=digest(LOG/(name+'.lock.json'))
    result['candidate_policy']='Sweep-v1 with final-roll top4 plus diverse challenger, one-opponent-turn lookahead, full backup weight; remaining cells32..124'
    write_once(LOG/(name+'.analysis.json'),result)
    print(phase,'score:',result['score'],'99% CI:',result['ci99'],flush=True)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',required=True,choices=['screen','confirm'])
    args=parser.parse_args()
    plan=read(LOG/'direct_search_plan.json');verify(plan['file_sha256'])
    if args.phase=='screen':evaluate(plan,'screen')
    else:
        screen=evaluate(plan,'screen')
        passed=screen['ci95'][0]>.5
        write_once(LOG/'direct_search_selected_candidate.json',{'policy':plan['policy'],
            'screen_score':screen['score'],'screen_ci95':screen['ci95'],'confirmation_gate_passed':passed})
        if passed:evaluate(plan,'confirm')
        else:print('Screen did not pass the predeclared confirmation gate.',flush=True)

if __name__=='__main__':main()
