#!/usr/bin/env python3
"""Freeze one standard-pipeline V5 scoring-flexibility training experiment."""
from pathlib import Path
import shutil
from evaluate_long_trace_selfplay import digest, read, write_once

LOG=Path('logs/exploration_1v1');PLAN=LOG/'turn_flexibility_experiment_plan.json'
assert not PLAN.exists()
assert (LOG/'turn_flexibility_followup_validation.complete.json').exists()
assert (LOG/'turn_flexibility_validation_cycle.complete.json').exists()
for p,h in read(LOG/'turn_flexibility_source_integration.json')['files'].items():assert digest(p)==h['after']
assert read(LOG/'turn_flexibility_throughput_audit.json')['step']==100
output=Path('checkpoints/exploration_1v1/turn_flexibility_selfplay_v1');assert not output.exists();output.mkdir(parents=True)
historical=[]
for i in range(5):
    source=Path(f'checkpoints/exploration_1v1/turn_flexibility_init/history/checkpoint_step_{i}.model')
    target=output/source.name;shutil.copyfile(source,target);assert digest(source)==digest(target);historical.append(str(target))
initial='checkpoints/exploration_1v1/turn_flexibility_init/parent'
config='config/exploration/turn_flexibility_selfplay.yaml'
command=['build-turn-flexibility/pro_yams_ai','--mode','train','--config',config,'--checkpoint',initial,'--seed','3710000000']
field=[dict(name='turn_flexibility_field_sp10_500k',checkpoint='checkpoints/mlp-256/selfplay10/checkpoint_step_500000',games=16384,seed=3750000000),
       dict(name='turn_flexibility_field_sweep_v2',checkpoint='checkpoints/endgame_pilot/sweep_v2_s3/shell_155',games=16384,seed=3760000000)]
paths=[str(p) for directory in ('src','tests','proto') for p in Path(directory).rglob('*') if p.is_file()]
paths += ['CMakeLists.txt','build-turn-flexibility/CMakeCache.txt','build-turn-flexibility/pro_yams_ai',
    'build-turn-flexibility/src/tools/policy_match_1v1',initial+'.model','checkpoints/endgame_pilot/sweep_v1/shell_155.model',config,
    'tools/register_turn_flexibility_cycle.py','tools/run_turn_flexibility_cycle.py','tools/audit_turn_flexibility_checkpoint.py',
    'tools/analyze_policy_match.py','tools/evaluate_long_trace_selfplay.py','tools/run_margin_outcome_cycle.py']
paths += historical+[p['checkpoint']+'.model' for p in field]
paths += [str(LOG/name) for name in ['turn_flexibility_source_integration.json','turn_flexibility_validation_archive.json',
    'turn_flexibility_isolated_validation.json','turn_flexibility_validation_cycle.complete.json',
    'turn_flexibility_followup_validation.complete.json','turn_flexibility_throughput_audit.json']]
plan=dict(baseline='checkpoints/endgame_pilot/sweep_v1/shell_155',initial=initial,
    evaluator='build-turn-flexibility/src/tools/policy_match_1v1',command=command,seed=3710000000,
    steps=10000,checkpoints_to_screen=[2000,10000],screen_games_each=16384,screen_seeds=[3720000000,3730000000],
    confirmation_games=100000,confirmation_seed=3740000000,field=field,
    selection='Highest score of the two fixed screens; earlier step breaks ties.',
    confirmation_trigger='Selected screen two-sided 95% score lower bound above 0.5.',
    confirmation_success='Independent fixed 100000 games, two-sided 99% score lower bound above 0.5 versus Sweep-v1.',
    field_trigger='Only after primary confirmation succeeds; complete both fixed matches.',
    field_gate='No field opponent has two-sided 99% score upper bound below 0.5. Passing is not proof of universal improvement or noninferiority.',
    hypothesis='Exact one-turn high-score opportunity unions expose cross-column flexibility that relaxed section forecasts and separate cell probabilities do not explicitly calculate.',
    recipe='Standard TD-lambda .95/BCE, temperature .001, historical probability .2, five function-preserved late SP10 models, fresh Adam 1e-5, 1M replay, batch 8192, .041 updates/game, 24 workers, 3 coordinators, 2048 game slots. V5 appends 16 features to the V4 expanded Sweep-v1 parent, same 384x3 MLP, zero new input weights.',
    scope='One feature family and training seed, no causal replication. Binary objective is legal score >=80% of row maximum, a proxy rather than win probability. Smaller saved-corpus timing does not establish production throughput; the 100-update pilot reported 85.6294 games/sec including warm-up. No pilot checkpoint is promoted.',
    initialization='Parent CPU FP32/FP64 and reload identity exact; canonical 512-game CUDA identity exact. Five historical models preserve previous playing functions. Initial cohort uses learner self-play; recycled games use the standard historical mixture.',
    file_sha256={p:digest(p) for p in sorted(set(paths))})
write_once(PLAN,plan)
summary={k:plan[k] for k in ('steps','checkpoints_to_screen','screen_games_each','seed','recipe','scope')}
summary.update(parent=plan['baseline'],evaluation_summary='Two fixed 16384-game CUDA screens followed by conditional independent confirmation.',file_sha256={str(PLAN):digest(PLAN)})
write_once(LOG/'turn_flexibility_selfplay_plan.json',summary)
write_once(LOG/'turn_flexibility_selfplay_execution_lock.json',dict(command=command,confirmation_device='cuda',file_sha256=summary['file_sha256']))
write_once(LOG/'turn_flexibility_evaluation_protocol.json',{k:plan[k] for k in ('selection','confirmation_trigger','confirmation_success','field_trigger','field_gate','field')})
print('Registered V5 training, fixed screens and conditional confirmation/crossplay.')
