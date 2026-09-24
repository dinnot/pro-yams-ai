#!/usr/bin/env python3
"""Freeze one standard-pipeline counterfactual-start run and its evaluation gates."""
from pathlib import Path
from evaluate_long_trace_selfplay import digest, read, write_once

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'counterfactual_experiment_plan.json'
if PLAN.exists():
    raise ValueError('experiment already registered')
assert (LOG/'counterfactual_validation_cycle.complete.json').exists()
assert not read(LOG/'fixed_opponent_cycle.complete.json')['confirmed_improvement'], 'prior run already met the strength goal'
assert (LOG/'counterfactual_smoke_ledger_audit.json').exists(), 'full-run replay verifier must pass on smoke data first'
wrap=read(LOG/'counterfactual_replay_wrap_validation.json')
assert wrap['native_serializer'] and len(wrap['cases'])==2
assert all(c['retained_rows_reconciled']==c['replay_rows'] for c in wrap['cases'])
integration = read(LOG/'counterfactual_source_integration.json')
for path, hashes in integration['files'].items():
    assert digest(path) == hashes['after']
output = Path('checkpoints/exploration_1v1/counterfactual_selfplay_v1')
assert not output.exists(), 'refusing to reuse a training directory'
initial = 'checkpoints/exploration_1v1/dp_duel_init/parent'
config = 'config/exploration/counterfactual_selfplay.yaml'
command = ['build-counterfactual-start/pro_yams_ai', '--mode', 'train', '--config', config,
           '--checkpoint', initial, '--seed', '3620000000']
field = [dict(name='counterfactual_field_sp10_500k',
              checkpoint='checkpoints/mlp-256/selfplay10/checkpoint_step_500000',
              games=16384, seed=3660000000),
         dict(name='counterfactual_field_sweep_v2',
              checkpoint='checkpoints/endgame_pilot/sweep_v2_s3/shell_155',
              games=16384, seed=3670000000)]
paths = [str(p) for directory in ('src', 'tests', 'proto')
         for p in Path(directory).rglob('*') if p.is_file()]
paths += ['CMakeLists.txt', 'build-counterfactual-start/CMakeCache.txt',
          'build-counterfactual-start/pro_yams_ai', 'build-counterfactual-start/src/tools/policy_match_1v1',
          initial+'.model', 'checkpoints/endgame_pilot/sweep_v1/shell_155.model', config,
          'tools/register_counterfactual_cycle.py', 'tools/run_counterfactual_cycle.py',
          'tools/audit_fixed_opponent_checkpoint.py', 'tools/audit_counterfactual_replay.py', 'tools/analyze_policy_match.py',
          'tools/evaluate_long_trace_selfplay.py', 'tools/run_margin_outcome_cycle.py',
          str(LOG/'counterfactual_source_integration.json'),
          str(LOG/'counterfactual_isolated_validation.json'),
          str(LOG/'counterfactual_smoke_ledger_audit.json'),
          str(LOG/'counterfactual_replay_wrap_validation.json'),
          str(LOG/'counterfactual_validation_cycle.complete.json')]
paths += [item['checkpoint']+'.model' for item in field]
plan = dict(baseline='checkpoints/endgame_pilot/sweep_v1/shell_155', initial=initial,
    evaluator='build-counterfactual-start/src/tools/policy_match_1v1', command=command,
    seed=3620000000, steps=10000, checkpoints_to_screen=[2000,10000],
    screen_games_each=16384, screen_seeds=[3630000000,3640000000],
    confirmation_games=100000, confirmation_seed=3650000000, field=field,
    selection='Highest score of the two screens; earlier step breaks ties.',
    confirmation_trigger='Selected screen two-sided 95% score lower bound above 0.5.',
    confirmation_success='Independent 100000-game score two-sided 99% lower bound above 0.5 versus Sweep-v1.',
    field_trigger='Only after primary confirmation succeeds; both fixed 16384-game matches must finish.',
    field_gate='No field opponent has a two-sided 99% score upper bound below 0.5. This detects clear losses; passing does not prove noninferiority or universal improvement.',
    hypothesis='Broader direct outcome supervision of legal near-greedy alternatives may improve their value estimates and enable policy improvement beyond ordinary on-policy evaluation.',
    recipe='Standard MC-control/sigmoid MSE; V4 expanded Sweep-v1 parent; fixed Sweep-v1 opponent; fresh Adam 1e-5; 1M replay; batch 8192; 0.02277777777777778 updates/game; 24 workers, 3 coordinators, 2048 game slots. Intervention attempts in 50% of games, maximum NN value gap 0.01, 20 total copies of the intervention root.',
    scope='Same parent, fixed opponent, optimizer, update/game ratio and update budget as the preceding fixed-opponent run, with a distinct effective training seed. Tests the combined intervention/suffix/root-weighting scheme, including its changed replay phase composition. No training-seed replication. Conditional crossplay detects obvious specialization losses.',
    sample_ratio='The update/game ratio stays fixed against the preceding experiment. Prefix removal and root duplication change rows per game, effective sample weighting and phase composition; the per-game ledger and replay audits report the realized mixture. Root copies are not independent outcomes.',
    intervention='In an enabled game, draw a filled-cell threshold uniformly from 32..124. At the first eligible learner final-roll placement at or past that threshold and no later than 124, with native probability in [0.1,0.9], choose uniformly among up to three highest-NN legal non-native alternatives within 0.01 probability of native. Skip Turbo and earlier rolls. At most one intervention; keep its afterstate and subsequent greedy suffix, discard the prefix, and append 19 additional copies of the root row.',
    initialization_caveat='Existing initial 2048-game cohort uses learner self-play. Recycled games use the fixed opponent, with only learner rows retained. Fixed weights load once and are never replaced by saved learner checkpoints.',
    file_sha256={p:digest(p) for p in sorted(set(paths))})
write_once(PLAN, plan)
summary = {k:plan[k] for k in ('steps','checkpoints_to_screen','screen_games_each','seed','recipe','scope')}
summary.update(parent=plan['baseline'], evaluation_summary='16,384 CUDA games per checkpoint; select the higher score; ',
               file_sha256={str(PLAN):digest(PLAN)})
write_once(LOG/'counterfactual_selfplay_plan.json',summary)
write_once(LOG/'counterfactual_selfplay_execution_lock.json',dict(command=command,
    confirmation_device='cuda',file_sha256=summary['file_sha256']))
write_once(LOG/'counterfactual_evaluation_protocol.json',
    {k:plan[k] for k in ('selection','confirmation_trigger','confirmation_success','field_trigger','field_gate','field')})
print('Registered counterfactual-start training, two screens, conditional confirmation and crossplay.')
