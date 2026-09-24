#!/usr/bin/env python3
"""Freeze one standard-pipeline best-response run and its evaluation gates."""
from pathlib import Path
from evaluate_long_trace_selfplay import digest, read, write_once

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'fixed_opponent_experiment_plan.json'
if PLAN.exists():
    raise ValueError('experiment already registered')
assert (LOG/'fixed_opponent_validation_cycle.complete.json').exists()
integration = read(LOG/'fixed_opponent_source_integration.json')
for path, hashes in integration['files'].items():
    assert digest(path) == hashes['after']
output = Path('checkpoints/exploration_1v1/fixed_opponent_selfplay_v1')
assert not output.exists(), 'refusing to reuse a training directory'
initial = 'checkpoints/exploration_1v1/dp_duel_init/parent'
config = 'config/exploration/fixed_opponent_selfplay.yaml'
command = ['build-fixed-opponent/pro_yams_ai', '--mode', 'train', '--config', config,
           '--checkpoint', initial, '--seed', '3510000000']
field = [dict(name='fixed_opponent_field_sp10_500k',
              checkpoint='checkpoints/mlp-256/selfplay10/checkpoint_step_500000',
              games=16384, seed=3550000000),
         dict(name='fixed_opponent_field_sweep_v2',
              checkpoint='checkpoints/endgame_pilot/sweep_v2_s3/shell_155',
              games=16384, seed=3560000000)]
paths = [str(p) for directory in ('src', 'tests', 'proto')
         for p in Path(directory).rglob('*') if p.is_file()]
paths += ['CMakeLists.txt', 'build-fixed-opponent/CMakeCache.txt',
          'build-fixed-opponent/pro_yams_ai', 'build-fixed-opponent/src/tools/policy_match_1v1',
          initial+'.model', 'checkpoints/endgame_pilot/sweep_v1/shell_155.model', config,
          'tools/register_fixed_opponent_cycle.py', 'tools/run_fixed_opponent_cycle.py',
          'tools/audit_fixed_opponent_checkpoint.py', 'tools/analyze_policy_match.py',
          'tools/evaluate_long_trace_selfplay.py', 'tools/run_margin_outcome_cycle.py',
          str(LOG/'fixed_opponent_source_integration.json'),
          str(LOG/'fixed_opponent_isolated_validation.json'),
          str(LOG/'fixed_opponent_validation_cycle.complete.json')]
paths += [item['checkpoint']+'.model' for item in field]
plan = dict(baseline='checkpoints/endgame_pilot/sweep_v1/shell_155', initial=initial,
    evaluator='build-fixed-opponent/src/tools/policy_match_1v1', command=command,
    seed=3510000000, steps=10000, checkpoints_to_screen=[2000,10000],
    screen_games_each=16384, screen_seeds=[3520000000,3530000000],
    confirmation_games=100000, confirmation_seed=3540000000, field=field,
    selection='Highest score of the two screens; earlier step breaks ties.',
    confirmation_trigger='Selected screen two-sided 95% score lower bound above 0.5.',
    confirmation_success='Independent 100000-game score two-sided 99% lower bound above 0.5 versus Sweep-v1.',
    field_trigger='Only after primary confirmation succeeds; both fixed 16384-game matches must finish.',
    field_gate='No field opponent has a two-sided 99% score upper bound below 0.5. This detects clear losses; passing does not prove noninferiority or universal improvement.',
    hypothesis='A stable strong opponent and terminal outcome targets may permit best-response improvement that moving self-play targets suppress.',
    recipe='Standard greedy MC-control/sigmoid MSE; V4 expanded Sweep-v1 parent; fixed Sweep-v1 opponent; fresh Adam 1e-5; 1M replay; batch 8192; 0.02277777777777778 updates/game; 24 workers, 3 coordinators, 2048 game slots.',
    scope='One combined practical recipe, not an isolated causal test of the fixed opponent: greedy chance-corrected returns also differ from the recent ordinary MC control. No training-seed replication. Fixed-opponent wins can specialize; conditional crossplay screens check for obvious regressions.',
    sample_ratio='With 20% historical games the expected learner rows/game are 0.8*156+0.2*78=140.4. With all fixed games they are 78. The update ratio is 0.041*78/140.4, preserving expected updates per learner sample after warm-up; not equal games or compute.',
    initialization_caveat='Existing initial 2048-game cohort uses learner self-play. Recycled games use the fixed opponent, with only learner rows retained. Fixed weights load once and are never replaced by saved learner checkpoints.',
    file_sha256={p:digest(p) for p in sorted(set(paths))})
write_once(PLAN, plan)
summary = {k:plan[k] for k in ('steps','checkpoints_to_screen','screen_games_each','seed','recipe','scope')}
summary.update(parent=plan['baseline'], evaluation_summary='16,384 CUDA games per checkpoint; select the higher score; ',
               file_sha256={str(PLAN):digest(PLAN)})
write_once(LOG/'fixed_opponent_selfplay_plan.json',summary)
write_once(LOG/'fixed_opponent_selfplay_execution_lock.json',dict(command=command,
    confirmation_device='cuda',file_sha256=summary['file_sha256']))
write_once(LOG/'fixed_opponent_evaluation_protocol.json',
    {k:plan[k] for k in ('selection','confirmation_trigger','confirmation_success','field_trigger','field_gate','field')})
print('Registered fixed-opponent training, two screens, conditional confirmation and crossplay.')
