#!/usr/bin/env python3
"""Recover final bookkeeping after all fixed screens completed; never run games."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
from evaluate_long_trace_selfplay import read,digest,write_once,verify_files

ROOT=Path(__file__).resolve().parents[1]
LOG=Path('logs/exploration_1v1')
plan=read(LOG/'margin_outcome_experiment_plan.json')
verify_files(plan['file_sha256'])
results=[]
for arm in plan['arms']:
    prefix=arm['prefix']
    rows=list(csv.DictReader((LOG/(prefix+'_selfplay_v1/training_log.csv')).open()))
    assert max(int(r['step']) for r in rows)==plan['steps']
    assert 'Training complete.' in (LOG/(prefix+'_selfplay_train.log')).read_text()
    assert (LOG/(prefix+'_training_and_screens.complete.json')).exists()
    for step,seed in zip(plan['checkpoints_to_screen'],arm['screen_seeds']):
        name=f'{prefix}_screen_step_{step}'
        lock=read(LOG/(name+'.lock.json'));verify_files(lock['file_sha256'])
        raw=read(LOG/(name+'.json'))
        candidate=f'checkpoints/exploration_1v1/{prefix}_selfplay_v1/checkpoint_step_{step}'
        for key,value in dict(games=16384,seed_start=seed,a=[candidate],b=[plan['baseline']],
                              device='cuda',workers=12,cohort=16,verified_reference_games=32,
                              lucky_yams=True,dp_mode='real').items():
            assert raw[key]==value
        rebuilt=json.loads(subprocess.check_output(['python3','tools/analyze_policy_match.py',str(LOG/(name+'.json'))],text=True))
        rebuilt['evaluation_lock_sha256']=digest(LOG/(name+'.lock.json'))
        assert rebuilt==read(LOG/(name+'.analysis.json'))
        results.append(dict(prefix=prefix,step=step,candidate=candidate,result=rebuilt))
selected=max(results,key=lambda item:(item['result']['score'],-item['step'],item['prefix']=='outcome_mc'))
gate=selected['result']['ci95'][0]>.5
assert {**selected,'confirmation_gate_passed':gate}==read(LOG/'margin_outcome_selected_candidate.json')
# This recovery is intentionally specific to the observed terminal state.
assert not gate and not (LOG/'margin_outcome_confirmation.json').exists()
archive=LOG/'frozen_margin_outcome_artifacts'
hashes=dict(plan['file_sha256'])
for item in results:
    for suffix in ('.model','.optimizer'):
        path=item['candidate']+suffix;hashes[path]=digest(path)
for path in sorted(LOG.glob('margin_outcome*.json')):
    hashes[str(path)]=digest(path)
hashes[__file__]=digest(__file__)
for name,expected in hashes.items():
    source=Path(name)
    relative=source.resolve().relative_to(ROOT)
    destination=archive/relative
    assert destination.resolve().is_relative_to(archive.resolve())
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        assert digest(destination)==expected
    else:
        shutil.copyfile(source,destination)
    assert digest(destination)==expected
write_once(LOG/'margin_outcome_frozen_archive.json',dict(root=str(archive),
    verified_artifacts=len(hashes),file_sha256=hashes,
    recovery='Normalized absolute source paths beneath the repository archive; all original inputs and raw results reverified.'))
complete=dict(selected=selected,confirmation_ran=False,confirmed_improvement=False,
    bookkeeping_recovered=True,recovery_script_sha256=digest(__file__))
write_once(LOG/'margin_outcome_cycle.complete.json',complete)
for arm in plan['arms']:
    write_once(LOG/(arm['prefix']+'_cycle.complete.json'),complete)
print('Recovered completed cycle and verified',len(hashes),'archived artifacts; no games or training repeated.')
