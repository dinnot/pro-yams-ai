#!/usr/bin/env python3
"""Test DP risk descriptors against game-separated terminal-outcome residuals."""
import hashlib
import json
from pathlib import Path

import numpy as np
from audit_branch_rollouts import audit

LOG = Path('logs/exploration_1v1')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def center(x):
    return x-x.mean(axis=1, keepdims=True)


def load(split, path):
    label_lock = LOG / ('midgame_training_labels_lock.json' if split == 'train'
                        else 'midgame_scale_validation_labels_lock.json')
    verified = audit(path, label_lock)
    report = json.loads(path.read_text())
    positions = json.loads(Path(report['positions']).read_text())
    risk_path = LOG / f'dp_risk_{split}'
    meta = json.loads(risk_path.with_suffix('.json').read_text())
    if (not meta['complete'] or meta['positions'] != report['positions'] or
            meta['rows'] != report['afterstate_rows'] or meta['width'] != 198):
        raise ValueError('risk features do not align with labels')
    if len(positions) != 256 or any(len(p['alternatives']) != 5 for p in positions):
        raise ValueError('unexpected registered dataset dimensions')
    expected = [{'root': ri, 'action': ai, 'game_seed': p['game_seed']}
                for ri, p in enumerate(positions) for ai in range(5)]
    if meta['identities'] != expected:
        raise ValueError('feature row identity mismatch')
    old = np.fromfile(str(path)+'.afterstates.f32', dtype='<f4').reshape(256, 5, report['afterstate_width']).astype('float64')
    risk = np.fromfile(risk_path.with_suffix('.f32'), dtype='<f4').reshape(256, 5, 198).astype('float64')
    if not np.isfinite(old).all() or not np.isfinite(risk).all():
        raise ValueError('nonfinite features')
    y = np.array([[a['adjusted_score'] for a in r['actions']] for r in report['results']])
    parent = np.array([[a['nn_value'] for a in p['alternatives']] for p in positions])
    return {'existing_features': center(old), 'risk_features': center(risk),
            'existing_plus_risk': center(np.concatenate([old, risk], axis=2)),
            'residual': center(y-parent), 'games': {p['game_seed'] for p in positions},
            'audit': verified['file_sha256'], 'feature_hashes': {
                str(q): digest(q) for q in [risk_path.with_suffix('.json'), risk_path.with_suffix('.f32')]}}


def fits(x, y, alphas):
    # Normalize using training inputs only. Every root has five actions, so
    # uniform row weights also give uniform game/root weights.
    x = x.reshape(-1, x.shape[-1])
    y = y.reshape(-1)
    rms = np.sqrt(np.mean(x*x, axis=0))
    live = rms > 1e-8
    scale = np.where(live, rms, 1.)
    z = (x/scale)[:, live]
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    projection = u.T @ y
    weights = []
    for alpha in alphas:
        w = np.zeros(x.shape[1])
        w[live] = (vt.T @ (s*projection/(s*s+len(y)*alpha)))/scale[live]
        weights.append(w)
    return weights


def main():
    lock_path = LOG / 'dp_risk_probe_lock.json'
    lock = json.loads(lock_path.read_text())
    for path, h in lock['file_sha256'].items():
        if digest(path) != h:
            raise ValueError('registered input changed: '+path)
    train = load('train', Path(lock['training_report']))
    validation = load('validation', Path(lock['validation_report']))
    if len(train['games']) != 256 or len(validation['games']) != 256 or train['games'] & validation['games']:
        raise ValueError('source-game overlap')
    order = np.random.default_rng(lock['fold_seed']).permutation(256)
    folds = np.empty(256, dtype=int)
    folds[order] = np.arange(256) % 4
    parent_errors = np.mean(validation['residual']**2, axis=1)
    result = {'parent_validation_relative_mse': float(parent_errors.mean()),
              'methods': {}, 'file_sha256': {str(lock_path): digest(lock_path), __file__: digest(__file__)},
              'label_hashes': {s: d['audit'] for s, d in [('train', train), ('validation', validation)]},
              'feature_hashes': {s: d['feature_hashes'] for s, d in [('train', train), ('validation', validation)]},
              'caveat': 'Exploratory linear representation diagnostic; no playing-strength claim.'}
    errors = {}
    for method in lock['methods']:
        alphas = lock['regularization']
        cv = np.zeros(len(alphas))
        for fold in range(4):
            fit, held = folds != fold, folds == fold
            weights = fits(train[method][fit], train['residual'][fit], alphas)
            for i, w in enumerate(weights):
                cv[i] += np.mean((train['residual'][held]-train[method][held] @ w)**2)/4
        chosen = int(np.argmin(cv))
        w = fits(train[method], train['residual'], [alphas[chosen]])[0]
        prediction = validation[method] @ w
        errors[method] = np.mean((validation['residual']-prediction)**2, axis=1)
        result['methods'][method] = {'selected_alpha': alphas[chosen], 'cv_mse': cv.tolist(),
            'validation_relative_mse': float(errors[method].mean()),
            'relative_reduction_vs_parent': float(1-errors[method].mean()/parent_errors.mean())}
        print(method, result['methods'][method], flush=True)
    # Paired resampling uses whole source games, never individual alternatives.
    rng = np.random.default_rng(2740000000)
    draws = rng.integers(0, 256, size=(9999, 256))
    for method, err in errors.items():
        comparisons = {}
        for name, baseline in [('parent', parent_errors), ('existing_features', errors['existing_features'])]:
            delta = err-baseline
            comparisons[name] = {'mse_difference': float(delta.mean()),
                'paired_game_bootstrap_ci95': np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist()}
        result['methods'][method]['comparisons'] = comparisons
    with (LOG / 'dp_risk_probe_result.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')


if __name__ == '__main__':
    main()
