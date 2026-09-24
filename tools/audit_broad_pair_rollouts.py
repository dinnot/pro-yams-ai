#!/usr/bin/env python3
"""Recompute raw/variance-reduced branch comparisons from every terminal sample."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, variance, NormalDist


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit(path, lock_path=None, confirm=False):
    report = json.loads(path.read_text())
    positions_path = Path(report['positions'])
    positions = json.loads(positions_path.read_text())
    n = report['rollouts_per_action']
    assert report['complete'] and n >= 2 and positions
    assert report['source_games_verified'] == len(positions)
    assert all(p['source_action_tape_format']=='v1: hold mask 0..31; placement 128+13*column+row' for p in positions)
    assert all(all((0<=code<32) or (128<=code<206) for code in p['source_action_tape']) for p in positions)
    assert report['device'] in ('cpu', 'cuda') and report['dp_mode'] == 'real' and report['lucky_yams']
    batched = report['device'] == 'cuda' or report.get('cohort', 1) != 1
    if batched:
        precision_checks = report.get('reference_fp64_checks', [])
        if precision_checks:
            tolerance = report['reference_fp64_tolerance']
            assert tolerance in (1e-5, 1e-4)
            mode = report.get('reference_fp64_mode', 'both_fp32_paths')
            assert mode in ('both_fp32_paths', 'continuation_only')
            assert len(precision_checks) <= report['reference_value_turns_checked']
            for check in precision_checks:
                assert 0 <= check['root'] < len(positions)
                root = positions[check['root']]
                assert 0 <= check['action'] < len(root['alternatives']) and check['trial'] in (0, 1)
                assert root['cells_filled'] < check['cells_filled'] < 156
                assert math.isfinite(check['cpu_error_vs_fp64']) and check['cpu_error_vs_fp64'] >= 0
                if mode == 'both_fp32_paths':
                    assert check['cpu_error_vs_fp64'] <= 1e-5
                assert 0 <= check['gpu_error_vs_fp64'] <= tolerance
                assert 1e-5 < check['raw_difference'] <= check['cpu_error_vs_fp64']+check['gpu_error_vs_fp64']+1e-12
            assert abs(max(c['raw_difference'] for c in precision_checks)-report['max_reference_value_error']) < 1e-12
        else:
            assert report['max_reference_value_error'] <= 1e-5
        assert report['reference_value_turns_checked'] > 0
        assert report['source_device']=='engine_replay' and report['reference_device']=='cpu'
        assert report['reference_root_limit']==64
        assert report['source_reconstruction']=='seeded legal-action tape; source NN policy is not re-evaluated'
        assert 0 <= report['reference_margin_mismatches'] <= report['reference_continuations_verified']
    else:
        assert report.get('reference_margin_mismatches', 0) == 0
    assert report['control_coefficient'] == 1 and report['control_model'] == report['parent']
    if confirm:
        assert lock_path and len(positions) <= 8 and n == 2048
        assert all(len(p['alternatives']) == 2 for p in positions)
    artifact_paths = {}
    if lock_path:
        lock = json.loads(lock_path.read_text())
        for key in ('parent', 'positions', 'rollouts_per_action', 'seed_start', 'workers', 'control_coefficient'):
            assert report[key] == lock[key], key
        for key in ('device', 'cohort', 'max_batch', 'reference_fp64_tolerance', 'reference_fp64_mode'):
            if key in lock:
                assert report[key] == lock[key], key
        for file, expected in lock['file_sha256'].items():
            if Path(file).exists() and digest(file) == expected:
                artifact_paths[file] = file
                continue
            # Build outputs are mutable. An archived, byte-identical executable
            # preserves the original lock without rewriting its identity.
            archived = Path('logs/exploration_1v1/frozen_tools') / expected
            assert file.startswith('build/') and archived.exists() and digest(archived) == expected, file
            artifact_paths[file] = str(archived)
    csv_path = Path(str(path) + '.samples.csv')
    matrices = []
    total = 0
    with csv_path.open() as f:
        rows = iter(csv.DictReader(f))
        for ri, position in enumerate(positions):
            actions = []
            for ai, _ in enumerate(position['alternatives']):
                scores, controls, adjusted = [], [], []
                for trial in range(n):
                    row = next(rows)
                    assert (int(row['root']), int(row['action']), int(row['trial'])) == (ri, ai, trial)
                    assert int(row['seed']) == report['seed_start'] + ri*n + trial
                    s, c, y = map(float, (row['score'], row['control'], row['adjusted_score']))
                    assert s in (0., .5, 1.) and math.isfinite(c) and math.isfinite(y)
                    assert abs(c) <= 155-position['cells_filled'] + 1e-9
                    assert math.isclose(y, s-c, rel_tol=0, abs_tol=1e-12)
                    scores.append(s); controls.append(c); adjusted.append(y)
                    total += 1
                actions.append({'scores': scores, 'controls': controls, 'adjusted': adjusted})
            matrices.append(actions)
        assert next(rows, None) is None, 'extra samples'
    assert total == report['continuations']
    evidence_paths = [path, csv_path, positions_path]
    if 'afterstate_rows' in report:
        features = Path(str(path) + '.afterstates.f32')
        assert report['afterstate_rows'] == sum(len(p['alternatives']) for p in positions)
        assert features.stat().st_size == report['afterstate_rows']*report['afterstate_width']*4
        assert report['max_saved_feature_nn_error'] <= 1e-5
        evidence_paths.append(features)
    assert report['reference_continuations_verified'] == 2*sum(len(p['alternatives']) for p in positions[:64])
    z = NormalDist().inv_cdf(1-.01/(2*8)) if confirm else 1.96
    results, raw_variance, adjusted_variance = [], 0., 0.
    root_control_means, root_control_variances = [], []
    for ri, (position, actions) in enumerate(zip(positions, matrices)):
        native = next(i for i, a in enumerate(position['alternatives'])
                      if a['request_index'] == position['native_request'])
        original = report['results'][ri]
        assert original['root'] == ri and original['native_action'] == native
        comparisons = []
        for ai, action in enumerate(actions):
            raw = [x-y for x, y in zip(action['scores'], actions[native]['scores'])]
            adjusted = [x-y for x, y in zip(action['adjusted'], actions[native]['adjusted'])]
            delta, adjusted_delta = mean(raw), mean(adjusted)
            se, adjusted_se = math.sqrt(variance(raw)/n), math.sqrt(variance(adjusted)/n)
            old = original['actions'][ai]
            computed = {'score': mean(action['scores']), 'delta_vs_native': delta, 'paired_se': se,
                        'adjusted_score': mean(action['adjusted']), 'mean_control': mean(action['controls']),
                        'adjusted_delta': adjusted_delta, 'adjusted_paired_se': adjusted_se}
            for key, value in computed.items():
                assert math.isclose(value, old[key], rel_tol=1e-9, abs_tol=1e-10), (ri, ai, key)
            ci = [adjusted_delta-z*adjusted_se, adjusted_delta+z*adjusted_se]
            comparisons.append({'action': ai, **computed, 'adjusted_interval': ci,
                                'positive_at_gate': ai != native and ci[0] > 0})
            if ai != native:
                raw_variance += variance(raw)
                adjusted_variance += variance(adjusted)
        # Correlated actions sharing a seed form ONE cluster, not extra trials.
        cluster_controls = [mean(a['controls'][t] for a in actions) for t in range(n)]
        root_control_means.append(mean(cluster_controls))
        root_control_variances.append(variance(cluster_controls))
        results.append({'root': ri, 'source_game_seed': position['game_seed'],
                        'native_action': native, 'comparisons': comparisons})
    control_mean = mean(root_control_means)
    control_se = math.sqrt(sum(root_control_variances)/(len(positions)**2*n))
    z99 = NormalDist().inv_cdf(.995)
    return {'complete': True, 'confirmatory': confirm, 'continuations': total, 'roots': len(positions),
            'device': report['device'], 'cohort': report.get('cohort', 1),
            'reference_margin_mismatches': report.get('reference_margin_mismatches', 0),
            'max_reference_value_error': report.get('max_reference_value_error', 0),
            'fp64_arbitrations': len(report.get('reference_fp64_checks', [])),
            'interval': 'family-wise 99% Bonferroni over at most 8 comparisons' if confirm else 'exploratory 95%',
            'z': z, 'paired_variance_ratio_raw_over_adjusted': raw_variance/adjusted_variance if adjusted_variance else None,
            'control_mean': control_mean, 'control_mean_ci99': [control_mean-z99*control_se, control_mean+z99*control_se],
            'results': results,
            'file_sha256': {str(p): digest(p) for p in evidence_paths},
            'verified_artifact_paths': artifact_paths,
            'selection_caveat': 'Pilot-selected alternatives require fresh continuation seeds; local gains do not prove full-game strength.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('--lock', type=Path)
    p.add_argument('--confirm', action='store_true')
    args = p.parse_args()
    print(json.dumps(audit(args.report, args.lock, args.confirm), indent=2))
