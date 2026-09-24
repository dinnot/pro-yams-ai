#!/usr/bin/env python3
"""Compare the registered turn-alignment pilot's outcome means and paired noise."""
import csv
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from audit_branch_rollouts import audit

LOG = Path('logs/exploration_1v1')


def main():
    data, audits, reports = {}, {}, {}
    for name in ('sequential', 'turn'):
        path = LOG / f'turn_coupling_{name}.json'
        audits[name] = audit(path, LOG / f'turn_coupling_{name}_lock.json')
        r = json.loads(path.read_text())
        reports[name] = r
        positions = json.loads(Path(r['positions']).read_text())
        if len(positions) != 32 or r['rollouts_per_action'] != 128:
            raise ValueError('unexpected pilot dimensions')
        if any(len(p['alternatives']) != 5 for p in positions):
            raise ValueError('pilot requires five retained actions per root')
        if ('shared turn stream' in r['coupling']) != (name == 'turn'):
            raise ValueError('incorrect chance coupling')
        with Path(str(path)+'.samples.csv').open() as f:
            rows = list(csv.DictReader(f))
        data[name] = {key: np.array([float(row[key]) for row in rows]).reshape(32, 5, 128)
                      for key in ('score', 'adjusted_score')}
    for key in ('positions', 'seed_start', 'parent', 'workers', 'device', 'cohort'):
        if reports['sequential'][key] != reports['turn'][key]:
            raise ValueError(f'incomparable runs: {key}')
    native = np.array([next(i for i, a in enumerate(p['alternatives'])
                            if a['request_index'] == p['native_request']) for p in positions])
    result = {'exploratory': True, 'roots': 32, 'actions_per_root': 5, 'rollouts_per_action': 128,
              'caveat': 'Variance ratios describe this stratified pilot, not a playing-strength gain.',
              'file_sha256': {name: audits[name]['file_sha256'] for name in audits}, 'metrics': {}}
    z = NormalDist().inv_cdf(.995)
    for key in ('score', 'adjusted_score'):
        variances = {}
        centered_noise = {}
        for name in data:
            samples = data[name][key]
            delta = samples-samples[np.arange(32), native, :][:, None, :]
            variances[name] = delta.var(axis=2, ddof=1).sum(axis=1)
            centered = samples-samples.mean(axis=1, keepdims=True)
            centered_noise[name] = float(centered.var(axis=2, ddof=1).mean()/128)
        # Actions sharing the root/trial seed form one cluster. Pair the two
        # methods by that seed without assuming their changed RNG streams align.
        differences = (data['turn'][key]-data['sequential'][key]).mean(axis=1)
        shift = float(differences.mean())
        se = float(np.sqrt(differences.var(axis=1, ddof=1).sum()/(128*32**2)))
        result['metrics'][key] = {
            'paired_variance_ratio_sequential_over_turn': float(variances['sequential'].sum()/variances['turn'].sum()),
            'roots_with_lower_paired_variance': int((variances['turn'] < variances['sequential']).sum()),
            'estimated_label_noise_mse': centered_noise,
            'mean_outcome_shift_turn_minus_sequential': shift,
            'shift_ci99': [shift-z*se, shift+z*se]}
    result['reference_margin_mismatches'] = {name: reports[name]['reference_margin_mismatches'] for name in reports}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
