#!/usr/bin/env python3
"""Freeze the validated matched experiment before either full training run."""
from pathlib import Path
import shutil
from evaluate_long_trace_selfplay import digest, write_once

LOG = Path('logs/exploration_1v1')
if (LOG/'margin_outcome_experiment_plan.json').exists():
    raise ValueError('experiment already registered')
arms = []
for prefix, seed, initial, mode, arch, loss, screens in [
    ('margin_distribution',3380000000,'margin_distribution_init','margin_mc','margin_distribution','margin_ce',[3400000000,3410000000]),
    ('outcome_mc',3390000000,'dp_duel_init','mc','mlp','bce',[3420000000,3430000000])]:
    output = Path(f'checkpoints/exploration_1v1/{prefix}_selfplay_v1')
    output.mkdir()
    history = []
    for i in range(5):
        source = (f'checkpoints/exploration_1v1/margin_distribution_init/historical_{i}.model' if prefix=='margin_distribution'
                  else f'checkpoints/exploration_1v1/dp_duel_selfplay_v1/checkpoint_step_{i}.model')
        destination = str(output/f'checkpoint_step_{i}.model')
        shutil.copyfile(source,destination)
        assert digest(source)==digest(destination)
        history.append({'source':source,'seeded':destination,'sha256':digest(source)})
    checkpoint = f'checkpoints/exploration_1v1/{initial}/parent'
    config = f'config/exploration/{prefix}_selfplay.yaml'
    command = ['build-margin-distribution/pro_yams_ai','--mode','train','--config',config,
               '--checkpoint',checkpoint,'--seed',str(seed)]
    arms.append(dict(prefix=prefix, seed=seed, initial=checkpoint, config=config,
                     td_mode=mode, architecture=arch, loss=loss, screen_seeds=screens,
                     historical_pool=history, command=command))
paths = [str(p) for directory in ('src','tests') for p in Path(directory).rglob('*') if p.is_file()]
paths += ['CMakeLists.txt','build-margin-distribution/CMakeCache.txt',
    'build-margin-distribution/pro_yams_ai','build-margin-distribution/src/tools/policy_match_1v1',
    'build-margin-distribution/src/tools/add_margin_distribution_1v1',
    'checkpoints/endgame_pilot/sweep_v1/shell_155.model',
    'tools/analyze_policy_match.py','tools/evaluate_long_trace_selfplay.py',
    'tools/audit_margin_outcome_checkpoint.py','tools/prototype_margin_distribution.py',
    'tools/run_margin_outcome_cycle.py',__file__,
    str(LOG/'margin_distribution_native_validation.json')]
for arm in arms:
    paths += [arm['initial']+'.model',arm['config']]
    for item in arm['historical_pool']:
        paths += [item['source'],item['seeded']]
plan = dict(baseline='checkpoints/endgame_pilot/sweep_v1/shell_155',
    evaluator='build-margin-distribution/src/tools/policy_match_1v1',
    steps=10000, checkpoints_to_screen=[2000,10000], screen_games_each=16384,
    confirmation_games=100000, confirmation_seed=3440000000, arms=arms,
    selection='Highest screen score across both arms and both checkpoints; earlier step, then outcome_mc breaks ties.',
    confirmation_trigger='Selected screen two-sided 95% score lower bound above 0.5.',
    confirmation_success='One independent 100000-game confirmation; two-sided 99% score lower bound above 0.5.',
    hypothesis='DP-conditioned final-margin classification may provide richer supervision and more useful risk-sensitive representations than terminal win/loss alone. Playing utility remains win probability.',
    scope='Matched recipe, initial playing function and initial historical policies; distinct effective training RNG seeds and asynchronous trajectories. Tests the combined distributional head/DP prior/margin labels. A difference cannot isolate those components. Fixed runs are exploratory, with no multi-seed training replication.',
    historical_scope='Both arms start with the same five SP10 400k..500k playing functions; each adds its own saves. Keeping this fixed avoids changing opponent diversity alongside the main experiment. Earlier diversity audit found these five were already behaviorally diverse.',
    file_sha256={p:digest(p) for p in sorted(set(paths))})
write_once(LOG/'margin_outcome_experiment_plan.json',plan)
for arm in arms:
    prefix=arm['prefix']
    recipe=(f"Standard {arm['td_mode']}/{arm['loss']}; V4 384-wide expanded Sweep-v1 playing parent; fresh Adam 1e-5; "
            'temperature 0.001; historical probability 0.2; 1M replay; batch 8192; 0.041 updates/game; 24 workers, 3 coordinators, 2048 game slots.')
    summary=dict(parent=plan['baseline'], steps=10000, checkpoints_to_screen=[2000,10000],
        screen_games_each=16384, seed=arm['seed'], recipe=recipe, scope=plan['scope'],
        evaluation_summary='16,384 GPU games per checkpoint per arm. Joint selection across all four screens; ',
        file_sha256={str(LOG/'margin_outcome_experiment_plan.json'):digest(LOG/'margin_outcome_experiment_plan.json')})
    write_once(LOG/(prefix+'_selfplay_plan.json'),summary)
    write_once(LOG/(prefix+'_selfplay_execution_lock.json'),dict(command=arm['command'], confirmation_device='cuda',
        file_sha256=summary['file_sha256']))
    write_once(LOG/(prefix+'_evaluation_protocol.json'),{k:plan[k] for k in ('selection','confirmation_trigger','confirmation_success')})
print('Registered both arms, all four screens and one conditional independent confirmation.')
