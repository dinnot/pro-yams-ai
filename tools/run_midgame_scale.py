#!/usr/bin/env python3
"""Collect broader, game-separated midgame training and validation outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'logs/exploration_1v1'
PARENT = 'checkpoints/endgame_pilot/sweep_v1/shell_155'
CAPTURE = 'build/src/tools/final_placement_match_1v1'
ROLLOUT = 'build/src/tools/branch_rollout_1v1'
TRAINER = 'build/src/tools/train_midgame_branches_1v1'
MATCH = 'build/src/tools/policy_match_1v1'
ANCHORS = 'logs/exploration_1v1/target_ab_data'
OUTPUT = 'checkpoints/exploration_1v1/midgame_scale_v1'
CORPUS = 'logs/exploration_1v1/midgame_scale_corpus.json'
BANDS = [(32, 54), (55, 77), (78, 100), (101, 124)]


def digest(path):
    with (ROOT / path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_new(path, value):
    with (ROOT / path).open('x') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def run(name, command):
    write_new(LOG / f'{name}.command.json', command)
    print(f'Starting {name}', flush=True)
    with (LOG / f'{name}.log').open('x') as f:
        subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    print(f'Completed {name}', flush=True)


def verify(lock):
    for path, expected in lock['file_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'locked input changed: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=['capture', 'select', 'label', 'train', 'screen'])
    args = parser.parse_args()
    if args.phase == 'capture':
        command = [CAPTURE, '--a', PARENT, '--b', PARENT, '--games', '6144',
                   '--seed', '2610000000', '--workers', '12', '--cohort', '1',
                   '--device', 'cpu', '--search-top-k', '4', '--search-mix', '0.5',
                   '--proposal-only', '1', '--capture-games', '6144', '--out', CORPUS]
        lock = {'file_sha256': {p: digest(p) for p in (PARENT+'.model', CAPTURE)},
                'command': command, 'selection_seed': 2620000000,
                'selection': 'random progress-stratified roots, native probability in [0.1,0.9]',
                'bands_remaining': BANDS, 'train_roots_per_band': 512,
                'validation_roots_per_band': 64,
                'train_rollouts_per_action': 64, 'validation_rollouts_per_action': 128,
                'validation_rollout_seed': 2630000000, 'train_rollout_seed': 2640000000,
                'continuation_device': 'cuda', 'continuation_workers': 12,
                'continuation_cohort': 16, 'continuation_max_batch': 4096}
        write_new(LOG / 'midgame_scale_capture_lock.json', lock)
        run('midgame_scale_capture', command)
    elif args.phase == 'select':
        lock = json.loads((LOG / 'midgame_scale_capture_lock.json').read_text())
        verify(lock)
        report = json.loads((ROOT / CORPUS).read_text())
        if not report['complete'] or report['games'] != 6144 or report['seed_start'] != 2610000000:
            raise ValueError('unexpected source corpus')
        captures = json.loads((ROOT / (CORPUS+'.decisions.json')).read_text())
        splits = {'train': [], 'validation': []}
        rng = random.Random(lock['selection_seed'])
        for low, high in BANDS:
            eligible = []
            for root in captures:
                native = next(a for a in root['alternatives'] if a['request_index'] == root['native_request'])
                if (root['selection'] == 'first_search_at_or_after_stratified_turn'
                        and low <= 156-root['cells_filled'] <= high
                        and .1 <= native['nn_value'] <= .9 and len(root['alternatives']) >= 2):
                    eligible.append(root)
            rng.shuffle(eligible)
            if len(eligible) < 576:
                raise ValueError(f'insufficient distinct roots in [{low},{high}]: {len(eligible)}')
            splits['validation'].extend(eligible[:64])
            splits['train'].extend(eligible[64:576])
        games = [{r['game_seed'] for r in roots} for roots in splits.values()]
        if len(games[0]) != 2048 or len(games[1]) != 256 or games[0] & games[1]:
            raise ValueError('source games are duplicated or leak between splits')
        identities = {p: digest(p) for p in (PARENT+'.model', ROLLOUT, CORPUS+'.decisions.json')}
        for split, roots in splits.items():
            positions = f'logs/exploration_1v1/midgame_scale_{split}_positions.json'
            write_new(positions, roots)
            split_lock = {'parent': PARENT, 'positions': positions,
                          'rollouts_per_action': lock[split+'_rollouts_per_action'],
                          'seed_start': lock[split+'_rollout_seed'],
                          'workers': 12, 'device': 'cuda', 'cohort': 16, 'max_batch': 4096,
                          'control_coefficient': 1.0,
                          'file_sha256': {**identities, positions: digest(positions)}}
            write_new(LOG / f'midgame_scale_{split}_labels_lock.json', split_lock)
            print(f'Locked {split}: {len(roots)} distinct source games', flush=True)
    elif args.phase == 'label':
        # Complete the smaller held-out set first. Do not select training roots
        # or change the sampling budget after inspecting their rollout outcomes.
        for split in ('validation', 'train'):
            lock_path = LOG / f'midgame_scale_{split}_labels_lock.json'
            lock = json.loads(lock_path.read_text())
            name = f'midgame_scale_{split}_labels'
            output = f'logs/exploration_1v1/{name}.json'
            if (ROOT / output).exists():
                # Resume only already-complete, independently re-audited data.
                # Archived executables retain the original collection identity.
                audit = json.loads(subprocess.check_output(['python3', 'tools/audit_branch_rollouts.py',
                    output, '--lock', str(lock_path)], cwd=ROOT, text=True))
                original = json.loads((LOG / f'{name}.analysis.json').read_text())
                if audit['file_sha256'] != original['file_sha256']:
                    raise ValueError('completed label artifacts changed')
                print(f'Reusing completed and re-audited {split} labels', flush=True)
                continue
            verify(lock)
            command = [ROLLOUT, '--positions', lock['positions'], '--parent', PARENT,
                       '--rollouts', str(lock['rollouts_per_action']), '--seed', str(lock['seed_start']),
                       '--workers', '12', '--device', 'cuda', '--cohort', '16',
                       '--max-batch', '4096', '--out', output]
            if 'roots_per_shard' in lock:
                command = ['python3', 'tools/run_branch_shards.py', '--lock', str(lock_path), '--out', output]
            run(name, command)
            audit = subprocess.check_output(['python3', 'tools/audit_branch_rollouts.py',
                                            output, '--lock', str(lock_path)], cwd=ROOT, text=True)
            write_new(LOG / f'{name}.analysis.json', json.loads(audit))
            print(f'Audited {split} labels', flush=True)
    elif args.phase == 'train':
        files = [PARENT+'.model', TRAINER, MATCH, ANCHORS+'/states.f32', ANCHORS+'/manifest.json',
                 'src/tools/train_midgame_branches_1v1.cc', 'tools/run_midgame_scale.py',
                 'logs/exploration_1v1/midgame_scale_training_plan.json']
        for split in ('train', 'validation'):
            path = f'logs/exploration_1v1/midgame_scale_{split}_labels.json'
            audit = json.loads(subprocess.check_output([
                'python3', 'tools/audit_branch_rollouts.py', path, '--lock',
                f'logs/exploration_1v1/midgame_scale_{split}_labels_lock.json'], cwd=ROOT, text=True))
            original = json.loads((LOG / f'midgame_scale_{split}_labels.analysis.json').read_text())
            if audit['file_sha256'] != original['file_sha256']:
                raise ValueError(f'{split} data changed')
            files.extend([path, path+'.samples.csv', path+'.afterstates.f32'])
        hashes = {path: digest(path) for path in files}
        old_audit = json.loads((ROOT / ANCHORS / 'audit.json').read_text())
        if hashes[ANCHORS+'/states.f32'] != old_audit['file_sha256']['states.f32']:
            raise ValueError('ordinary positions changed')
        plan = json.loads((LOG / 'midgame_scale_training_plan.json').read_text())
        command = [TRAINER, '--branch-report', 'logs/exploration_1v1/midgame_scale_train_labels.json',
                   '--validation-report', 'logs/exploration_1v1/midgame_scale_validation_labels.json',
                   '--anchor-data', ANCHORS, '--parent', PARENT, '--out', OUTPUT, '--device', 'cuda',
                   '--steps', str(plan['steps']), '--roots-per-batch', str(plan['roots_per_batch']),
                   '--anchor-batch', str(plan['anchor_batch']), '--lr', str(plan['learning_rate']),
                   '--seed', str(plan['seed']), '--save-steps', ','.join(map(str, plan['save_steps']))]
        write_new(LOG / 'midgame_scale_training_artifact_lock.json', {'file_sha256': hashes, 'command': command})
        run('midgame_scale_train', command)
        curve = json.loads((ROOT / OUTPUT / 'validation_curve.json').read_text())
        eligible = [r for r in curve if r['step'] in plan['save_steps']]
        if len(eligible) != len(plan['save_steps']):
            raise ValueError('missing validation checkpoints')
        chosen = min(eligible, key=lambda r: (r['relative_mse'], r['step']))
        candidate = f"{OUTPUT}/checkpoint_step_{chosen['step']}"
        write_new(LOG / 'midgame_scale_candidate.json', {
            'candidate': candidate, 'candidate_sha256': digest(candidate+'.model'),
            'baseline': PARENT, 'baseline_sha256': hashes[PARENT+'.model'],
            'binary_sha256': hashes[MATCH], 'selection': 'lowest held-out decision-relative MSE; earlier step breaks ties',
            'validation_curve': curve, 'selected_validation': chosen, 'screen': plan['screen']})
        print(f"Selected step {chosen['step']} on held-out loss; strength is unproven", flush=True)
    else:
        lock = json.loads((LOG / 'midgame_scale_candidate.json').read_text())
        for path, expected in ((lock['candidate']+'.model', lock['candidate_sha256']),
                               (PARENT+'.model', lock['baseline_sha256']), (MATCH, lock['binary_sha256'])):
            if digest(path) != expected:
                raise ValueError(f'candidate/evaluator changed: {path}')
        screen = lock['screen']
        output = 'logs/exploration_1v1/midgame_scale_screen.json'
        command = [MATCH, '--a', lock['candidate'], '--b', PARENT, '--games', str(screen['games']),
                   '--seed', str(screen['seed']), '--device', screen['device'],
                   '--workers', str(screen['workers']), '--cohort', str(screen['cohort']),
                   '--verify-reference', str(screen['verify_reference']), '--out', output]
        run('midgame_scale_screen', command)
        audit = json.loads(subprocess.check_output(['python3', 'tools/analyze_policy_match.py', output], cwd=ROOT, text=True))
        write_new(LOG / 'midgame_scale_screen.analysis.json', audit)
        print(f"Screen score {audit['score']:.6f}, 95% CI {audit['ci95']}; "
              'a positive screen still requires independent CPU confirmation', flush=True)


if __name__ == '__main__':
    main()
