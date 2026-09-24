#!/usr/bin/env python3
"""Exact restricted two-turn row duel, not a whole-board policy or feature."""
import itertools
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np
from evaluate_long_trace_selfplay import digest, read, verify_files, write_once

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'golden_race_probe_plan.json'


def main():
    plan = read(PLAN)
    verify_files(plan['file_sha256'])
    dice = list(itertools.combinations_with_replacement(range(1,7),5))
    ids = {d:i for i,d in enumerate(dice)}
    held = [d for n in range(6) for d in itertools.combinations_with_replacement(range(1,7),n)]
    held_ids = {d:i for i,d in enumerate(held)}
    transitions = np.zeros((len(held),len(dice)))
    for i, h in enumerate(held):
        n = 5-len(h)
        for roll in itertools.combinations_with_replacement(range(1,7),n):
            probability = math.factorial(n)/math.prod(math.factorial(c) for c in Counter(roll).values())/(6**n)
            transitions[i,ids[tuple(sorted(h+roll))]] += probability
    assert np.max(abs(transitions.sum(1)-1)) < 2e-15
    # Independent ordered enumeration checks the complete transition kernel.
    for i,h in enumerate(held):
        counts = Counter(ids[tuple(sorted(h+roll))] for roll in itertools.product(range(1,7),repeat=5-len(h)))
        brute = np.zeros(len(dice))
        for sid,count in counts.items(): brute[sid] = count/(6**(5-len(h)))
        assert np.max(abs(brute-transitions[i])) < 2e-16
    moves = np.array([[held_ids[tuple(d[i] for i in range(5) if mask & (1<<i))]
                       for mask in range(32)] for d in dice])
    native = np.loadtxt(plan['native_scores'], delimiter=',', dtype=int)
    assert np.array_equal(native[:,:5], dice)
    raw = native[:,5:]
    lucky = np.array([d[0] == d[4] for d in dice])
    initial = transitions[held_ids[()]]

    def solve(row, utility, secondary, rolls, bonus):
        # Values at a final roll, with actions chosen by primary utility.
        v = utility[raw[:,row]].copy()
        w = secondary[raw[:,row]].copy()
        for _ in range(rolls-1):
            hv, hw = transitions@v, transitions@w
            choices = np.column_stack([utility[raw[:,row]], hv[moves]])
            second = np.column_stack([secondary[raw[:,row]], hw[moves]])
            selected = np.argmax(choices,axis=1)  # Stop, then lowest hold mask on exact ties.
            v = choices[np.arange(252), selected]
            w = second[np.arange(252), selected]
        if bonus:
            maximum = int(raw[:,row].max())
            v[lucky] = utility[maximum]
            w[lucky] = secondary[maximum]
        return float(initial@v), float(initial@w)

    results = []
    indices = np.arange(101,dtype=float)
    for row in plan['rows']:
        scores = np.unique(raw[:,row])
        for rolls in plan['roll_budgets']:
            for bonus in plan['lucky_yams']:
                second_ev = np.zeros(101)
                for threshold in scores:
                    utility = np.where(indices >= threshold,indices,0.)
                    second_ev[threshold] = solve(row,utility,utility,rolls,bonus)[0]
                assert all(second_ev[a] >= second_ev[b]-1e-10 for a,b in zip(scores[:-1],scores[1:]))
                net = indices-second_ev
                own_ev, selfish_net = solve(row,indices,net,rolls,bonus)
                optimal_net, optimal_own = solve(row,net,indices,rolls,bonus)
                gain = optimal_net-selfish_net
                assert gain >= -1e-10 and optimal_own <= own_ev+1e-10
                no_golden = indices-second_ev[0]
                control = solve(row,no_golden,indices,rolls,bonus)
                assert abs(control[0]-(own_ev-second_ev[0])) < 1e-10
                assert abs(control[1]-own_ev) < 1e-10
                if rolls == 1:
                    terminal = raw[:,row].astype(float)
                    if bonus: terminal[lucky] = raw[:,row].max()
                    assert abs(own_ev-initial@terminal) < 1e-10
                    assert abs(gain) < 1e-10
                results.append(dict(row=row,rolls=rolls,lucky_yams=bonus,
                    isolated_raw_ev=own_ev,second_raw_ev_after_selfish_first=own_ev-selfish_net,
                    selfish_first_net_advantage=selfish_net,
                    optimal_first_net_advantage=optimal_net,optimal_first_raw_ev=optimal_own,
                    net_gain_from_opponent_aware_first_policy=gain))
    verify_files(plan['file_sha256'])
    result = dict(scope=plan['scope'], verified_dice_states=252, verified_held_kernels=len(held),
        excluded_rows=plan['excluded_rows'], results=results, file_sha256=plan['file_sha256'])
    write_once(LOG/'golden_race_probe.json', result)
    for r in results:
        if r['rolls']==3 and r['lucky_yams']: print(json.dumps(r),flush=True)


if __name__ == '__main__':
    main()
