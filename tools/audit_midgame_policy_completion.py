#!/usr/bin/env python3
"""Reconcile the completed direct-policy experiment with its registered protocol."""
import json
from pathlib import Path
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once
from audit_broad_pairs_completion import audit_match

LOG = Path('logs/exploration_1v1')


def main():
    plan_path = LOG/'midgame_policy_experiment_plan.json'
    plan = read(plan_path)
    complete = read(LOG/'midgame_policy_cycle.complete.json')
    verify_files(plan['file_sha256'])
    protocol = read(Path(plan['output'])/'training_protocol.json')
    expected = dict(parent=plan['parent'],steps=plan['steps'],save_steps=plan['save_steps'],
        seed=plan['training_seed'],learning_rate=plan['learning_rate'],
        objective='paired_policy_reward_with_parent_kl',policy_temperature=.01,policy_reward_weight=1.,
        policy_kl_weight=.005,relative_weight=0.,root_mean_target='frozen_parent',root_mean_weight=2.5,
        preservation_weight=10.,roots=16384,roots_per_batch=64,anchor_batch=4096,
        fresh_optimizer=True,device='cuda',branch_report=plan['train_labels'],validation_report=plan['development_labels'])
    for key,value in expected.items(): assert protocol[key] == value,key
    assert read(Path(plan['output'])/'complete.json')['complete']
    screens = []
    ranges = []
    for step,seed in zip(plan['save_steps'],plan['screen_seeds']):
        candidate = plan['output']+f'/checkpoint_step_{step}'
        verify_files(read(LOG/f'midgame_policy_step_{step}_audit.json')['file_sha256'])
        result = audit_match(plan,f'midgame_policy_screen_step_{step}',candidate,plan['parent'],plan['screen_games'],seed)
        screens.append(dict(step=step,candidate=candidate,result=result))
        ranges.append((seed,seed+plan['screen_games']))
    selected = max(screens,key=lambda r:(r['result']['score'],-r['step']))
    gate = selected['result']['ci95'][0] > .5
    assert read(LOG/'midgame_policy_selected_candidate.json') == dict(**selected,confirmation_gate_passed=gate)
    assert complete['selected'] == selected and complete['confirmation_ran'] == gate
    confirmation = None
    fields = []
    if gate:
        confirmation = audit_match(plan,'midgame_policy_confirmation',selected['candidate'],plan['parent'],
            plan['confirmation_games'],plan['confirmation_seed'])
        ranges.append((plan['confirmation_seed'],plan['confirmation_seed']+plan['confirmation_games']))
        if confirmation['ci99'][0] > .5:
            for field in plan['fields']:
                fields.append(audit_match(plan,field['name'],selected['candidate'],field['opponent'],
                    plan['screen_games'],field['seed']))
                ranges.append((field['seed'],field['seed']+plan['screen_games']))
    ranges.sort()
    assert all(a[1] <= b[0] for a,b in zip(ranges[:-1],ranges[1:]))
    # The previous broad-value confirmation used a different fixed seed range.
    previous = read(LOG/'broad_pairs_confirmation.analysis.json')
    assert all(end <= previous['seed_start'] or start >= previous['seed_end_exclusive'] for start,end in ranges)
    primary = bool(confirmation and confirmation['ci99'][0] > .5)
    field_pass = bool(len(fields)==2 and all(r['ci99'][1] >= .5 for r in fields))
    assert complete['confirmed_improvement'] == primary and complete['field_checks_passed'] == field_pass
    archive_path = LOG/'midgame_policy_frozen_archive.json'
    archive = read(archive_path)
    assert archive['verified_artifacts'] == len(archive['file_sha256'])
    for source,expected in archive['file_sha256'].items():
        assert digest(archive['archive_paths'][source]) == expected,source
    result = dict(candidate=selected['candidate'],candidate_sha256=digest(selected['candidate']+'.model'),
        baseline=plan['parent'],baseline_sha256=digest(plan['parent']+'.model'),
        screens=screens,confirmation=confirmation,fields=fields,
        independently_confirmed_vs_sweep=primary,registered_field_checks_passed=field_pass,
        registered_strength_requirements_met=primary and field_pass,
        verified_archive_artifacts=archive['verified_artifacts'],evaluation_seed_ranges_disjoint=True,
        scope='Checks original objective/recipe, fixed checkpoint selection, raw game records, independent seed ranges, primary/field gates and archived bytes. No serving or training changes.',
        file_sha256={str(p):digest(p) for p in [Path(__file__),Path('tools/audit_broad_pairs_completion.py'),
            Path('tools/analyze_policy_match.py'),plan_path,LOG/'midgame_policy_cycle.complete.json',archive_path]})
    write_once(LOG/'midgame_policy_completion_audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['screens','confirmation','fields','file_sha256']},indent=2))


if __name__ == '__main__':
    main()
