#!/usr/bin/env python3
"""Analytic number-row and direct one-roll joint-outcome checks of the probe."""
import itertools
from collections import Counter
from pathlib import Path
import numpy as np
from evaluate_long_trace_selfplay import read, digest, verify_files, write_once

LOG = Path('logs/exploration_1v1')


def main():
    result = read(LOG/'golden_race_probe.json')
    verify_files(result['file_sha256'])
    table = np.loadtxt(LOG/'golden_race_native_scores.csv', delimiter=',', dtype=int)
    ids = {tuple(row[:5]):i for i,row in enumerate(table)}
    counts = Counter(ids[tuple(sorted(d))] for d in itertools.product(range(1,7),repeat=5))
    probability = np.array([counts[i]/7776 for i in range(252)])
    raw = table[:,5:]
    lucky = table[:,0] == table[:,4]
    number_errors, one_roll_errors = [], []
    for r in result['results']:
        row, rolls, bonus = r['row'], r['rolls'], r['lucky_yams']
        if row < 6:
            face = row+1
            expected = 5*face*(1-(5/6)**rolls)
            if bonus:
                # Other-face first-roll Yams becomes the row maximum instead
                # of five misses followed by rolls-1 independent opportunities.
                expected += 5/7776*5*face*(5/6)**(rolls-1)
            number_errors.append(abs(expected-r['isolated_raw_ev']))
        if rolls == 1:
            score = raw[:,row].copy()
            if bonus: score[lucky] = score.max()
            first = score[:,None]
            second = score[None,:]
            payoff = first-np.where(second >= first,second,0)
            expected = float(probability@payoff@probability)
            one_roll_errors.append(abs(expected-r['optimal_first_net_advantage']))
    assert len(number_errors) == 36 and len(one_roll_errors) == 22
    assert max(number_errors) < 1e-10 and max(one_roll_errors) < 1e-10
    output = dict(analytic_number_row_cases=len(number_errors),
        analytic_number_row_max_error=max(number_errors),
        independent_one_roll_joint_cases=len(one_roll_errors),
        one_roll_joint_max_error=max(one_roll_errors),
        scope='Tests the restricted operator and native score mapping; no whole-board feature or strength claim.',
        file_sha256={str(p):digest(p) for p in [Path(__file__),LOG/'golden_race_probe.json',LOG/'golden_race_native_scores.csv']})
    write_once(LOG/'golden_race_probe_verification.json', output)
    print(output)


if __name__ == '__main__':
    main()
