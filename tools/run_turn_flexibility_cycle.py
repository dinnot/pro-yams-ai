#!/usr/bin/env python3
"""Run one registered V5 turn-flexibility experiment through the standard trainer."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import traceback
import yaml
from evaluate_long_trace_selfplay import digest,read,write_once,verify_files
from run_margin_outcome_cycle import run_logged,refresh

ROOT=Path(__file__).resolve().parents[1]
LOG=Path('logs/exploration_1v1')
PLAN=LOG/'turn_flexibility_experiment_plan.json'


def evaluate(plan, name, candidate, games, seed):
    report_path = LOG/(name+'.json')
    command = [plan['evaluator'], '--a', candidate, '--b', plan['baseline'],
        '--games', str(games), '--seed', str(seed), '--device', 'cuda',
        '--workers', '12', '--cohort', '16', '--verify-reference', '32', '--out', str(report_path)]
    lock = {'command':command, 'file_sha256':{p:digest(p) for p in
        [candidate+'.model', plan['baseline']+'.model', plan['evaluator'], str(PLAN),
         __file__, 'tools/analyze_policy_match.py']}}
    write_once(LOG/(name+'.lock.json'), lock)
    run_logged(command, name)
    verify_files(lock['file_sha256'])
    report = read(report_path)
    expected = {'a':[candidate], 'b':[plan['baseline']], 'games':games, 'seed_start':seed,
        'device':'cuda', 'workers':12, 'cohort':16, 'lucky_yams':True, 'dp_mode':'real',
        'verified_reference_games':32}
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError('match protocol differs: '+key)
    result = json.loads(subprocess.check_output(
        ['python3', 'tools/analyze_policy_match.py', str(report_path)], text=True))
    result['evaluation_lock_sha256'] = digest(LOG/(name+'.lock.json'))
    write_once(LOG/(name+'.analysis.json'), result)
    refresh()
    print(name, 'score', result['score'], '99% CI', result['ci99'], flush=True)
    return result


def main():
    plan=read(PLAN);verify_files(plan['file_sha256'])
    write_once(LOG/'turn_flexibility_cycle.lock.json',dict(pid=os.getpid(),plan_sha256=digest(PLAN),
        script_sha256=digest(__file__)))
    print('Starting standard V5 turn-flexibility TD training.',flush=True)
    run_logged(plan['command'],'turn_flexibility_selfplay_train',LOG/'turn_flexibility_selfplay_train.pid')
    rows=list(csv.DictReader((LOG/'turn_flexibility_selfplay_v1/training_log.csv').open()))
    last=max(rows,key=lambda row:int(row['step']))
    assert int(last['step'])==plan['steps']
    text=(LOG/'turn_flexibility_selfplay_train.log').read_text()
    assert 'Training complete.' in text
    saved=yaml.safe_load((LOG/'turn_flexibility_selfplay_v1/config.yaml').read_text())['training']
    assert saved['seed']==plan['seed'] and saved['td_mode']=='tdlambda'
    assert saved['past_opponent_probability']==.2 and saved['model']['tensor_version']==5
    assert saved['model']['loss_function']=='bce' and saved['initial_temperature']==.001
    results=[]
    for step,seed in zip(plan['checkpoints_to_screen'],plan['screen_seeds']):
        candidate=f'checkpoints/exploration_1v1/turn_flexibility_selfplay_v1/checkpoint_step_{step}'
        command=['python3','tools/audit_turn_flexibility_checkpoint.py','--checkpoint',candidate,
            '--step',str(step),'--out',str(LOG/f'turn_flexibility_step_{step}_audit.json')]
        run_logged(command,f'turn_flexibility_step_{step}_audit')
        result=evaluate(plan,f'turn_flexibility_screen_step_{step}',candidate,plan['screen_games_each'],seed)
        results.append(dict(step=step,candidate=candidate,result=result))
    selected=max(results,key=lambda item:(item['result']['score'],-item['step']))
    gate=selected['result']['ci95'][0]>.5
    write_once(LOG/'turn_flexibility_selected_candidate.json',{**selected,'confirmation_gate_passed':gate})
    confirmation=None;field=[]
    if gate:
        confirmation=evaluate(plan,'turn_flexibility_confirmation',selected['candidate'],
            plan['confirmation_games'],plan['confirmation_seed'])
    primary=bool(confirmation and confirmation['ci99'][0]>.5)
    if primary:
        for opponent in plan['field']:
            field_plan={**plan,'baseline':opponent['checkpoint']}
            result=evaluate(field_plan,opponent['name'],selected['candidate'],opponent['games'],opponent['seed'])
            field.append(dict(opponent=opponent,result=result))
    field_ok=primary and all(item['result']['ci99'][1]>=.5 for item in field)
    verify_files(plan['file_sha256'])
    archive=LOG/'frozen_turn_flexibility_artifacts';hashes=dict(plan['file_sha256'])
    for item in results:
        for suffix in ('.model','.optimizer'):
            path=item['candidate']+suffix;hashes[path]=digest(path)
    for path in sorted(LOG.glob('turn_flexibility*.json')):
        hashes[str(path)]=digest(path)
    for path in (LOG/'turn_flexibility_selfplay_v1').rglob('*'):
        if path.is_file(): hashes[str(path)]=digest(path)
    for path in LOG.glob('turn_flexibility*.json.games.csv'): hashes[str(path)]=digest(path)
    for name,h in hashes.items():
        source=Path(name);relative=source.resolve().relative_to(ROOT);destination=archive/relative
        assert destination.resolve().is_relative_to(archive.resolve())
        destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():assert digest(destination)==h
        else:shutil.copyfile(source,destination)
        assert digest(destination)==h
    write_once(LOG/'turn_flexibility_frozen_archive.json',dict(root=str(archive),verified_artifacts=len(hashes),file_sha256=hashes))
    write_once(LOG/'turn_flexibility_cycle.complete.json',dict(training=last,selected=selected,
        confirmation_ran=gate,confirmed_against_sweep=primary,field=field,
        no_clear_field_loss=field_ok,confirmed_improvement=primary and field_ok,
        field_caveat='The field check detects a clear loss; passing it does not prove noninferiority or improvement against every opponent.'))
    refresh();print('Turn-flexibility experiment completed.',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        with (LOG/'turn_flexibility_cycle.failure.txt').open('a') as f:traceback.print_exc(file=f)
        refresh();raise

