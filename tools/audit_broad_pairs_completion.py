#!/usr/bin/env python3
"""Final read-only reconciliation of the registered experiment and raw game evidence."""
import json
from pathlib import Path
import subprocess
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once

LOG = Path('logs/exploration_1v1')


def audit_match(plan, stem, candidate, opponent, games, seed):
    path = LOG/(stem+'.json')
    lock = read(LOG/(stem+'.lock.json'))
    expected_command = [plan['evaluator'],'--a',candidate,'--b',opponent,'--games',str(games),
        '--seed',str(seed),'--device','cuda','--workers','12','--cohort','16',
        '--verify-reference','32','--out',str(path)]
    assert lock['command'] == expected_command
    assert read(LOG/(stem+'.command.json')) == expected_command
    verify_files(lock['file_sha256'])
    report = read(path)
    for key,value in dict(complete=True,a=[candidate],b=[opponent],games=games,seed_start=seed,
            seed_end_exclusive=seed+games,device='cuda',workers=12,cohort=16,
            lucky_yams=True,dp_mode='real',verified_reference_games=32).items():
        assert report[key] == value, (stem,key)
    fresh = json.loads(subprocess.check_output(['python3','tools/analyze_policy_match.py',str(path)],text=True))
    assert fresh == read(LOG/(stem+'.analysis.json')), stem
    return fresh


def main():
    plan_path = LOG/'broad_pairs_experiment_plan.json'
    plan = read(plan_path)
    complete = read(LOG/'broad_pairs_cycle.complete.json')
    verify_files(plan['file_sha256'])
    recovery_path = LOG/'broad_pairs_evaluation_recovery_plan.json'
    verify_files(read(recovery_path)['file_sha256'])
    assert complete['evaluation_recovery_plan_sha256'] == digest(recovery_path)
    verify_files(read(LOG/'broad_pairs_training_lock.json')['file_sha256'])
    protocol = read(Path(plan['output'])/'training_protocol.json')
    for key,value in dict(parent=plan['parent'],steps=plan['steps'],save_steps=plan['save_steps'],
            seed=plan['training_seed'],learning_rate=plan['learning_rate'],root_mean_target='frozen_parent',
            roots=16384,roots_per_batch=64,anchor_batch=4096,relative_weight=1.,root_mean_weight=.25,
            preservation_weight=1.,fresh_optimizer=True,device='cuda').items():
        assert protocol[key] == value, key
    assert read(Path(plan['output'])/'complete.json')['complete']
    screens = []
    for step,seed in zip(plan['save_steps'],plan['screen_seeds']):
        candidate = plan['output']+f'/checkpoint_step_{step}'
        verify_files(read(LOG/f'broad_pairs_step_{step}_audit.json')['file_sha256'])
        result = audit_match(plan,f'broad_pairs_screen_step_{step}',candidate,plan['parent'],plan['screen_games'],seed)
        screens.append(dict(step=step,candidate=candidate,result=result))
    selected = max(screens,key=lambda r:(r['result']['score'],-r['step']))
    gate = selected['result']['ci95'][0] > .5
    assert read(LOG/'broad_pairs_selected_candidate.json') == dict(**selected,confirmation_gate_passed=gate)
    assert complete['selected'] == selected and complete['confirmation_ran'] == gate
    ranges = [(seed,seed+plan['screen_games']) for seed in plan['screen_seeds']]
    confirmation = None
    fields = []
    if gate:
        confirmation = audit_match(plan,'broad_pairs_confirmation',selected['candidate'],plan['parent'],
            plan['confirmation_games'],plan['confirmation_seed'])
        ranges.append((plan['confirmation_seed'],plan['confirmation_seed']+plan['confirmation_games']))
        if confirmation['ci99'][0] > .5:
            for field in plan['fields']:
                fields.append(audit_match(plan,field['name'],selected['candidate'],field['opponent'],
                    plan['screen_games'],field['seed']))
                ranges.append((field['seed'],field['seed']+plan['screen_games']))
    ranges.sort()
    assert all(a[1] <= b[0] for a,b in zip(ranges[:-1],ranges[1:]))
    primary = bool(confirmation and confirmation['ci99'][0] > .5)
    field_pass = bool(len(fields)==2 and all(result['ci99'][1] >= .5 for result in fields))
    assert complete['confirmed_improvement'] == primary and complete['field_checks_passed'] == field_pass
    archive = read(LOG/'broad_pairs_frozen_archive.json')
    assert archive['verified_artifacts'] == len(archive['file_sha256'])
    for source,expected in archive['file_sha256'].items():
        assert digest(archive['archive_paths'][source]) == expected, source
    output = dict(candidate=selected['candidate'],candidate_sha256=digest(selected['candidate']+'.model'),
        baseline=plan['parent'],baseline_sha256=digest(plan['parent']+'.model'),
        screens=screens,confirmation=confirmation,fields=fields,
        independently_confirmed_vs_sweep=primary,registered_field_checks_passed=field_pass,
        registered_strength_requirements_met=primary and field_pass,
        verified_archive_artifacts=archive['verified_artifacts'],
        evaluation_seed_ranges_disjoint=True,
        scope='Reconciles original training plan, metadata-only recovery, saved checkpoints, fixed selection/gates, fresh raw match records and archive bytes. Does not change serving or training.',
        file_sha256={str(p):digest(p) for p in [Path(__file__),plan_path,recovery_path,
            LOG/'broad_pairs_cycle.complete.json',LOG/'broad_pairs_frozen_archive.json']})
    write_once(LOG/'broad_pairs_completion_audit.json',output)
    print(json.dumps({k:v for k,v in output.items() if k not in ['screens','confirmation','fields','file_sha256']},indent=2))


if __name__ == '__main__':
    main()
