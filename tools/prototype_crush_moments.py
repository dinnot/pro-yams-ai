#!/usr/bin/env python3
"""Check a proposed DP descriptor on synthetic positive-score distributions.

This is a mathematical prototype, not a training or game-playing pipeline.
Gaussian moment approximations ignore negative-score tails and score/clean
correlation. They are not exact game probabilities. The fixtures deliberately
have negligible negative tails so independent sampling can check the algebra.
"""
import json
import math
from pathlib import Path

import numpy as np


def restricted_moments(mean_d, var_d, mean_z, var_z, cov_dz):
    """E[D 1(Z>=0)], E[D^2 1(Z>=0)] for jointly Gaussian D,Z."""
    if var_z == 0:
        return (mean_d, mean_d*mean_d + var_d) if mean_z >= 0 else (0., 0.)
    sigma = math.sqrt(var_z)
    z = mean_z / sigma
    probability = .5 * math.erfc(-z / math.sqrt(2))
    density = math.exp(-.5*z*z) / math.sqrt(2*math.pi)
    first = mean_d*probability + cov_dz/sigma*density
    second = (mean_d*mean_d + var_d)*probability + (
        2*mean_d*cov_dz/sigma - cov_dz*cov_dz/var_z*z)*density
    return first, second


def approximate_raw_duel_moments(mu_a, mu_b, var_a, var_b):
    """Crush-weighted raw margin moments, assuming independent score noise.

    For nonnegative scores, K=1+sum_{k=2..5}1(A>=kB or B>=kA).
    Thus E[DK] and E[D^2 K^2] reduce to threshold-restricted moments,
    using increments 1 and (2k-1), respectively. Gaussian tails outside
    the physical score domain break the event exclusivity assumption;
    callers must not regard this as exact when those tails are material.
    """
    mean_d, var_d = mu_a-mu_b, var_a+var_b
    first, second = mean_d, mean_d*mean_d + var_d
    for k in range(2, 6):
        for mean_z, var_z, covariance in [
                (mu_a-k*mu_b, var_a+k*k*var_b, var_a+k*var_b),
                (mu_b-k*mu_a, var_b+k*k*var_a, -k*var_a-var_b)]:
            f, s = restricted_moments(mean_d, var_d, mean_z, var_z, covariance)
            first += f
            second += (2*k-1)*s
    return first, second-first*first


def main():
    output = Path('logs/exploration_1v1/dp_crush_moment_prototype.json')
    if output.exists():
        raise ValueError('refusing to overwrite prototype evidence')
    fixtures = [(300., 150., 30., 25.), (600., 150., 50., 20.),
                (750., 150., 70., 20.)]
    results = []
    samples = 1000000
    for i, (mu_a, mu_b, sd_a, sd_b) in enumerate(fixtures):
        mean, variance = approximate_raw_duel_moments(mu_a, mu_b, sd_a**2, sd_b**2)
        seed = 2940000000+i
        rng = np.random.default_rng(seed)
        a = np.maximum(0, rng.normal(mu_a, sd_a, samples))
        b = np.maximum(0, rng.normal(mu_b, sd_b, samples))
        multiplier = np.ones(samples)
        plug_multiplier = 1
        for k in range(2, 6):
            multiplier = np.where(((b > 0) & (a >= k*b)) | ((a > 0) & (b >= k*a)), k, multiplier)
            if mu_a >= k*mu_b or mu_b >= k*mu_a:
                plug_multiplier = k
        multiplier = np.where(((a == 0) & (b > 0)) | ((b == 0) & (a > 0)), 5, multiplier)
        margin = (a-b)*multiplier
        sampled_mean = float(margin.mean())
        sampled_var = float(margin.var())
        se = math.sqrt(sampled_var/samples)
        fourth = float(np.mean((margin-sampled_mean)**4))
        var_se = math.sqrt(max(0, fourth-sampled_var*sampled_var)/samples)
        if abs(mean-sampled_mean) > 6*se or abs(variance-sampled_var) > 6*var_se:
            raise ValueError('moment formula disagrees with independent sampling')
        negative_mass_bound = sum(.5*math.erfc(mu/sd/math.sqrt(2))
                                  for mu, sd in [(mu_a, sd_a), (mu_b, sd_b)])
        results.append({'means': [mu_a, mu_b], 'standard_deviations': [sd_a, sd_b],
                        'seed': seed, 'samples': samples,
                        'plug_in_mean_margin': (mu_a-mu_b)*plug_multiplier,
                        'approximate_margin_mean': mean, 'sampled_margin_mean': sampled_mean,
                        'sampled_mean_se': se, 'approximate_margin_variance': variance,
                        'sampled_margin_variance': sampled_var, 'sampled_variance_se': var_se,
                        'negative_score_probability_union_bound': negative_mass_bound})
    report = {'scope': 'Synthetic continuous-score algebra check only; no game-strength result.',
              'assumptions': 'Independent Gaussian raw scores; negligible negative tails in these fixtures; excludes clean bonuses.',
              'fixtures': results}
    with output.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
