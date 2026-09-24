#!/usr/bin/env python3
"""Execute a frozen broad paired-outcome midgame experiment on the local GPU."""
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import traceback

from evaluate_long_trace_selfplay import digest, read, verify_files, write_once
from run_margin_outcome_cycle import refresh, run_logged

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'broad_pairs_experiment_plan.json'


def status(phase, **details):
    target = LOG/'broad_pairs_status.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(phase=phase, **details), indent=2)+'\n')
    temporary.replace(target)
    refresh()
    print(phase, json.dumps(details), flush=True)


def capture_and_select(plan):
    bands = plan['bands_remaining']
    pools = [[] for _ in bands]
    corpora = []
    needed = plan['train_roots_per_band']+plan['validation_roots_per_band']
    for chunk in range(plan['max_capture_chunks']):
        stem = f'broad_pairs_capture_chunk_{chunk}'
        output = LOG/(stem+'.json')
        status('capturing', chunk=chunk, eligible_per_band=list(map(len, pools)))
        command = [plan['capture_binary'], '--a', plan['parent'], '--b', plan['parent'],
            '--games', str(plan['capture_chunk_games']), '--seed',
            str(plan['capture_seed']+chunk*plan['capture_chunk_games']),
            '--workers', '12', '--cohort', '16', '--device', 'cuda',
            '--capture-games', str(plan['capture_chunk_games']), '--verify-reference', '32',
            '--out', str(output)]
        run_logged(command, stem)
        report = read(output)
        assert report['complete'] and report['capture_only'] and report['capture']['additional_nn_lookahead'] is False
        assert report['games'] == plan['capture_chunk_games'] and report['a'] == report['b'] == [plan['parent']]
        assert report['seed_start'] == plan['capture_seed']+chunk*plan['capture_chunk_games']
        assert report['device'] == 'cuda' and report['verified_reference_games'] == 32
        paths = [str(output), str(output)+'.decisions.json', str(output)+'.games.csv']
        corpora.extend(paths)
        for root in read(Path(paths[1])):
            assert root['selection'] == 'first_eligible_at_or_after_stratified_turn' and root['changed'] is False
            assert len(root['alternatives']) >= 2 and root['rolls_left'] == 0
            native = [a for a in root['alternatives'] if a['request_index'] == root['native_request']]
            assert len(native) == 1 and .1 <= native[0]['nn_value'] <= .9
            assert all(-1e-6 <= native[0]['nn_value']-a['nn_value'] <= .010001 for a in root['alternatives'])
            for i, (low, high) in enumerate(bands):
                if low <= 156-root['cells_filled'] <= high:
                    pools[i].append(root)
                    break
            else:
                raise ValueError('root outside registered phase bands')
        if min(map(len, pools)) >= needed:
            break
    assert min(map(len, pools)) >= needed, 'Insufficient eligible roots within the fixed capture budget'
    rng = random.Random(plan['selection_seed'])
    alternative_rng = random.Random(plan['alternative_seed'])
    splits = {'train': [], 'validation': []}
    for pool in pools:
        pool.sort(key=lambda r:r['game_seed'])
        rng.shuffle(pool)
        count = plan['validation_roots_per_band']
        for split, selected in [('validation', pool[:count]), ('train', pool[count:needed])]:
            pairs = []
            for root in selected:
                native = next(a for a in root['alternatives'] if a['request_index'] == root['native_request'])
                other = alternative_rng.choice([a for a in root['alternatives'] if a['request_index'] != root['native_request']])
                pairs.append({**root, 'alternatives':[native, other]})
            splits[split].append(pairs)
    hashes = {p:digest(p) for p in corpora}
    games = set()
    # Freeze BOTH splits and their sampling budgets before any continuation outcomes.
    for split, lists in splits.items():
        roots = [root for quartet in zip(*lists) for root in quartet]
        assert len(roots) == len(bands)*plan[split+'_roots_per_band']
        seeds = {root['game_seed'] for root in roots}
        assert len(seeds) == len(roots) and not seeds & games
        games |= seeds
        positions = LOG/f'broad_pairs_full_{split}_positions.json'
        write_once(positions, roots)
        lock = dict(parent=plan['parent'], positions=str(positions),
            rollouts_per_action=plan[split+'_rollouts'], seed_start=plan[split+'_rollout_seed'],
            workers=12, device='cuda', cohort=16, max_batch=4096, control_coefficient=1.,
            file_sha256={str(positions):digest(positions), plan['parent']+'.model':digest(plan['parent']+'.model'),
                         plan['rollout_binary']:digest(plan['rollout_binary']), str(PLAN):digest(PLAN)})
        write_once(LOG/f'broad_pairs_full_{split}_labels_lock.json', lock)
    write_once(LOG/'broad_pairs_selection.complete.json', dict(eligible_per_band=list(map(len, pools)),
        captured_games=(chunk+1)*plan['capture_chunk_games'], selected_source_games=len(games), file_sha256=hashes))


def label(plan, split):
    status('labeling', split=split)
    lock_path = LOG/f'broad_pairs_full_{split}_labels_lock.json'
    lock = read(lock_path)
    verify_files(lock['file_sha256'])
    stem = f'broad_pairs_full_{split}_labels'
    output = LOG/(stem+'.json')
    run_logged([plan['rollout_binary'], '--positions', lock['positions'], '--parent', plan['parent'],
        '--rollouts', str(lock['rollouts_per_action']), '--seed', str(lock['seed_start']),
        '--workers', '12', '--device', 'cuda', '--cohort', '16', '--max-batch', '4096',
        '--out', str(output)], stem)
    run_logged(['python3', 'tools/audit_broad_pair_rollouts.py', str(output), '--lock', str(lock_path)], stem+'_audit')
    audit = read(LOG/(stem+'_audit.log'))
    verify_files(audit['file_sha256'])
    write_once(LOG/(stem+'.analysis.json'), audit)
    data = read(output)
    assert data['continuations'] == 4*plan[split+'_roots_per_band']*2*plan[split+'_rollouts']
    assert data['reference_continuations_verified'] == 256
    print(split, 'audited continuations', data['continuations'], flush=True)


def checkpoint_audit(plan, step):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    candidate = plan['output']+f'/checkpoint_step_{step}'
    def params(stem):
        return {k:v.detach() for k,v in torch.jit.load(stem+'.model', map_location='cpu').named_parameters()}
    p, old = params(candidate), params(plan['parent'])
    assert int(p['training_step']) == step and int(p['input_size']) == 986 and int(p['tensor_version']) == 1
    assert p.keys() == old.keys() and all(torch.isfinite(t).all() for t in p.values())
    keys = [k for k in p if k.startswith(('hidden_blocks.', 'output.'))]
    assert all(p[k].shape == old[k].shape for k in keys)
    movement = max(float((p[k]-old[k]).abs().max()) for k in keys)
    assert movement > 0
    x = torch.from_numpy(np.fromfile(plan['anchors']+'/states.f32', dtype='<f4', count=512*986).reshape(512,986))
    def forward(weights):
        y = x
        for i in range(int(weights['hidden_layers'])):
            y = torch.nn.functional.linear(y, weights[f'hidden_blocks.{2*i}.weight'], weights[f'hidden_blocks.{2*i}.bias']).relu()
        return torch.nn.functional.linear(y, weights['output.weight'], weights['output.bias']).sigmoid()
    current, initial = forward(p), forward(old)
    assert torch.isfinite(current).all() and ((current >= 0) & (current <= 1)).all()
    result = dict(candidate=candidate, step=step, max_weight_update=movement,
        sampled_preservation_rms=float((current-initial).square().mean().sqrt()),
        file_sha256={candidate+s:digest(candidate+s) for s in ('.model', '.optimizer')},
        scope='Numerical health on 512 fixed ordinary positions; not strength evidence.')
    write_once(LOG/f'broad_pairs_step_{step}_audit.json', result)
    return candidate


def evaluate(plan, stem, candidate, opponent, games, seed):
    status('evaluating', match=stem, games=games)
    report_path = LOG/(stem+'.json')
    command = [plan['evaluator'], '--a', candidate, '--b', opponent, '--games', str(games),
        '--seed', str(seed), '--device', 'cuda', '--workers', '12', '--cohort', '16',
        '--verify-reference', '32', '--out', str(report_path)]
    paths = [candidate+'.model', opponent+'.model', plan['evaluator'], str(PLAN), __file__, 'tools/analyze_policy_match.py']
    lock = dict(command=command, file_sha256={p:digest(p) for p in paths})
    write_once(LOG/(stem+'.lock.json'), lock)
    run_logged(command, stem)
    verify_files(lock['file_sha256'])
    report = read(report_path)
    for key, value in dict(a=[candidate], b=[opponent], games=games, seed_start=seed,
            device='cuda', workers=12, cohort=16, lucky_yams=True, dp_mode='real', verified_reference_games=32).items():
        assert report[key] == value, key
    result = json.loads(subprocess.check_output(['python3', 'tools/analyze_policy_match.py', str(report_path)], text=True))
    write_once(LOG/(stem+'.analysis.json'), result)
    print(stem, 'score', result['score'], '99% CI', result['ci99'], flush=True)
    return result


def main():
    plan = read(PLAN)
    verify_files(plan['file_sha256'])
    write_once(LOG/'broad_pairs_cycle.lock.json', dict(pid=os.getpid(), plan_sha256=digest(PLAN)))
    capture_and_select(plan)
    for split in ('validation', 'train'):
        label(plan, split)
    verify_files(plan['file_sha256'])
    status('training', steps=plan['steps'])
    command = [plan['trainer_binary'], '--branch-report', str(LOG/'broad_pairs_full_train_labels.json'),
        '--validation-report', str(LOG/'broad_pairs_full_validation_labels.json'), '--anchor-data', plan['anchors'],
        '--parent', plan['parent'], '--out', plan['output'], '--device', 'cuda', '--steps', str(plan['steps']),
        '--roots-per-batch', str(plan['roots_per_batch']), '--anchor-batch', str(plan['anchor_batch']),
        '--lr', str(plan['learning_rate']), '--seed', str(plan['training_seed']),
        '--save-steps', ','.join(map(str, plan['save_steps']))]
    data_hashes = {}
    for split in ('validation', 'train'):
        data_hashes.update(read(LOG/f'broad_pairs_full_{split}_labels.analysis.json')['file_sha256'])
    verify_files(data_hashes)
    write_once(LOG/'broad_pairs_training_lock.json', dict(command=command, file_sha256=data_hashes))
    run_logged(command, 'broad_pairs_train', LOG/'broad_pairs_train.pid')
    protocol = read(Path(plan['output'])/'training_protocol.json')
    assert protocol['root_mean_target'] == 'frozen_parent' and protocol['steps'] == plan['steps']
    assert protocol['seed'] == plan['training_seed'] and protocol['roots'] == 16384
    assert read(Path(plan['output'])/'complete.json')['complete']
    results = []
    for step, seed in zip(plan['save_steps'], plan['screen_seeds']):
        candidate = checkpoint_audit(plan, step)
        result = evaluate(plan, f'broad_pairs_screen_step_{step}', candidate, plan['parent'], plan['screen_games'], seed)
        results.append(dict(step=step, candidate=candidate, result=result))
    selected = max(results, key=lambda r:(r['result']['score'], -r['step']))
    gate = selected['result']['ci95'][0] > .5
    write_once(LOG/'broad_pairs_selected_candidate.json', dict(**selected, confirmation_gate_passed=gate))
    confirmation = None
    fields = []
    if gate:
        confirmation = evaluate(plan, 'broad_pairs_confirmation', selected['candidate'], plan['parent'],
            plan['confirmation_games'], plan['confirmation_seed'])
        if confirmation['ci99'][0] > .5:
            for field in plan['fields']:
                fields.append(evaluate(plan, field['name'], selected['candidate'], field['opponent'],
                    plan['screen_games'], field['seed']))
    verify_files(plan['file_sha256'])
    verify_files(data_hashes)
    hashes = dict(plan['file_sha256'])
    for p in LOG.glob('broad_pairs*'):
        if p.is_file() and p.name not in ('broad_pairs_status.json', 'broad_pairs_cycle.log'):
            hashes[str(p)] = digest(p)
    for p in Path(plan['output']).glob('*'):
        if p.is_file(): hashes[str(p)] = digest(p)
    archive = LOG/'frozen_broad_pairs_artifacts'
    mapping = {}
    for source, expected in hashes.items():
        destination = archive/('absolute/'+source.lstrip('/') if Path(source).is_absolute() else source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        assert digest(destination) == expected
        mapping[source] = str(destination)
    write_once(LOG/'broad_pairs_frozen_archive.json', dict(root=str(archive), verified_artifacts=len(hashes),
        file_sha256=hashes, archive_paths=mapping))
    complete = dict(selected=selected, confirmation_ran=gate,
        confirmed_improvement=bool(confirmation and confirmation['ci99'][0] > .5),
        field_checks_passed=bool(len(fields)==2 and all(r['ci99'][1] >= .5 for r in fields)))
    write_once(LOG/'broad_pairs_cycle.complete.json', complete)
    status('complete', **complete)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (LOG/'broad_pairs_cycle.failure.txt').open('a') as f:
            traceback.print_exc(file=f)
        status('failed', diagnostic=str(LOG/'broad_pairs_cycle.failure.txt'))
        raise
