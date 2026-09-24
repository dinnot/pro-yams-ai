#!/usr/bin/env python3
"""Independent Monte Carlo check of C++ lognormal crush-payoff descriptors.

Synthetic distribution algebra only, not DP calibration or game strength.
The probe must emit exact/fast analytic moments for each input row.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise ValueError('refusing to overwrite evidence')
    fixtures = [
        (300, 150, 30**2, 25**2, .8, .2),
        (600, 150, 50**2, 20**2, .3, .7),
        (750, 150, 70**2, 20**2, 1, 0),
        (50, 35, 80**2, 65**2, 0, 0),
        (0, 150, 0, 25**2, 0, .8),
        (150, 0, 25**2, 0, .8, 0),
        (0, 0, 0, 0, 0, 0),
        (300, 150, 0, 0, 1, 0),
        (299, 150, 0, 0, 0, 1),
        (450, 150, 0, 0, .8, .2),
        (600, 150, 0, 0, 1, 0),
        (750, 150, 0, 0, 0, 1),
        (300, 150, 0, 25**2, .6, .1),
        (300, 150, 30**2, 0, .6, .1),
    ]
    rows = fixtures + [(b, a, vb, va, pb, pa) for a,b,va,vb,pa,pb in fixtures]
    result = subprocess.check_output([args.probe], input=''.join(
        ' '.join(map(str, row))+'\n' for row in rows), text=True)
    analytic = np.array([list(map(float, line.split())) for line in result.splitlines()])
    if analytic.shape != (len(rows), 7) or not np.isfinite(analytic).all():
        raise ValueError('invalid probe output')
    if np.max(np.abs(analytic[:len(fixtures),0]+analytic[len(fixtures):,0])) > 1e-8:
        raise ValueError('perspective mean symmetry failed')
    if np.max(np.abs(analytic[:len(fixtures),1]-analytic[len(fixtures):,1])) > 1e-7:
        raise ValueError('perspective variance symmetry failed')
    reports = []
    n = 1000000
    for i, (ma,mb,va,vb,pa,pb) in enumerate(fixtures):
        seed = 2990000000+i
        rng = np.random.default_rng(seed)
        def scores(mu, var):
            if var == 0:
                return np.full(n, float(mu))
            v = math.log1p(var/mu**2)
            return rng.lognormal(math.log(mu)-v/2, math.sqrt(v), n)
        a, b = scores(ma, va), scores(mb, vb)
        k = np.ones(n)
        ka, kb = np.ones(n), np.ones(n)
        for threshold in range(2, 6):
            ka = np.where((a > 0) & (a >= threshold*b), threshold, ka)
            kb = np.where((b > 0) & (b >= threshold*a), threshold, kb)
        k = np.maximum(ka, kb)
        clean = (rng.random(n) < pa).astype(float)-(rng.random(n) < pb)
        margin = (a-b+np.where(k > 1, 100, 200)*clean)*k
        mean, var = float(margin.mean()), float(margin.var())
        se = math.sqrt(var/n)
        fourth = float(np.mean((margin-mean)**4))
        var_se = math.sqrt(max(0, fourth-var*var)/n)
        predicted = analytic[i]
        if abs(mean-predicted[0]) > max(1e-7, 6*se):
            raise ValueError(f'fixture {i}: payoff mean disagreement')
        if abs(var-predicted[1]) > max(1e-6, 6*var_se):
            raise ValueError(f'fixture {i}: payoff variance disagreement')
        for side, sampled in enumerate([ka > 1, kb > 1]):
            p = predicted[2+side]
            if abs(sampled.mean()-p) > max(1e-7, 6*math.sqrt(p*(1-p)/n)):
                raise ValueError(f'fixture {i}: crush probability disagreement')
        if abs(predicted[0]-predicted[5]) > .001 or abs(predicted[1]-predicted[6]) > 10:
            raise ValueError('lookup approximation error exceeds fixed budget')
        reports.append({'fixture': list(fixtures[i]), 'seed': seed, 'samples': n,
            'analytic_mean': predicted[0], 'sampled_mean': mean, 'mean_se': se,
            'analytic_variance': predicted[1], 'sampled_variance': var, 'variance_se': var_se,
            'fast_mean_error': abs(predicted[0]-predicted[5]),
            'fast_variance_error': abs(predicted[1]-predicted[6])})
    report = {'scope': 'Synthetic independent lognormal scores and independent clean indicators; no gameplay evidence.',
        'probe_sha256': hashlib.sha256(Path(args.probe).read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path('src/engine/dp_duel_moments.h').read_bytes()).hexdigest(),
        'fixtures': reports}
    with out.open('x') as f:
        json.dump(report, f, indent=2); f.write('\n')
    print(f'Passed {len(fixtures)} million-sample fixtures, exact zero-variance cases, and perspective symmetry.')

if __name__ == '__main__':
    main()
