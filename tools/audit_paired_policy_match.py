#!/usr/bin/env python3
"""Audit duplicate-seed policy matches with seed pairs as independent samples."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, variance, NormalDist
from evaluate_long_trace_selfplay import read, digest, verify_files


def audit(path,lock_path=None):
    report = read(path)
    assert report['complete'] and report['paired_seeds']
    assert report['games'] >= 4 and report['games'] % 2 == 0
    n = report['games']//2
    assert report['independent_pairs'] == n
    assert report['seed_end_exclusive'] == report['seed_start']+n
    assert report['interval_unit'] == 'independent seed-pair average'
    assert report['lucky_yams'] and report['dp_mode'] == 'real'
    assert report['max_reference_value_error'] <= 1e-5
    assert 0 <= report['verified_reference_games'] <= report['games']
    assert 0 <= report['reference_margin_mismatches'] <= report['verified_reference_games']
    stream = ('Native initial coefficient shuffle and first roll; later turns reset RNG(seed+0x9e3779b97f4a7c15*cells_filled), modulo 2^64'
              if report['turn_coupling'] else 'Native continuous game RNG')
    assert report['chance_stream'] == stream
    if lock_path:
        lock = read(lock_path)
        verify_files(lock['file_sha256'])
        for key,value in lock['expected'].items(): assert report[key] == value,key
    csv_path = Path(str(path)+'.games.csv')
    with csv_path.open() as f: rows = list(csv.DictReader(f))
    assert len(rows) == 2*n
    margins, scores = [], []
    for i,row in enumerate(rows):
        assert (int(row['game']),int(row['pair']),int(row['seed']),int(row['a_seat'])) == (
            i,i//2,report['seed_start']+i//2,i%2)
        m = int(row['margin_a']);margins.append(m);scores.append(1. if m>0 else 0. if m<0 else .5)
    assert sum(m>0 for m in margins) == report['wins_a']
    assert sum(m<0 for m in margins) == report['wins_b']
    assert sum(m==0 for m in margins) == report['draws']
    pair_scores = [mean(scores[2*i:2*i+2]) for i in range(n)]
    score = mean(pair_scores);var = variance(pair_scores);se = math.sqrt(var/n)
    assert abs(score-report['score_a']) < 1e-12
    assert abs(mean(margins)-report['avg_margin_a']) < 1e-8
    assert max(abs(a-b) for a,b in zip(report['ci95'],[score-1.96*se,score+1.96*se])) < 1e-12
    v0,v1 = variance(scores[::2]),variance(scores[1::2])
    independent_variance_proxy = (v0+v1)/(4*n)
    complement = all(margins[2*i] == -margins[2*i+1] for i in range(n))
    if report['a'] == report['b']:
        assert complement and score == .5 and var == 0
    result = dict(report=str(path),a=report['a'],b=report['b'],games=2*n,independent_pairs=n,
        seed_start=report['seed_start'],seed_end_exclusive=report['seed_end_exclusive'],
        turn_coupling=report['turn_coupling'],score=score,score_se=se,pair_score_variance=var,
        wins=report['wins_a'],losses=report['wins_b'],draws=report['draws'],
        avg_margin=mean(margins),seat0_score=mean(scores[::2]),seat1_score=mean(scores[1::2]),
        non_half_score_pair_fraction=mean(value!=.5 for value in pair_scores),
        exact_complementary_game_margins=complement,
        independent_seat_stratified_variance_proxy=independent_variance_proxy,
        estimated_variance_reduction_factor=independent_variance_proxy/(se*se) if se else None,
        reference_margin_mismatches=report['reference_margin_mismatches'],
        max_reference_value_error=report['max_reference_value_error'],
        elapsed_seconds=report['elapsed_seconds'],
        interval_method='Normal approximation using empirical variance of independent seed-pair averages; both games within each pair are dependent.',
        scope='Implementation fixtures and variance benchmarks are not promotion evidence. Strength claims require a preselected candidate, fresh fixed pairs and a preregistered gate.',
        file_sha256={str(p):digest(p) for p in [path,csv_path]})
    for confidence in [.95,.99]:
        z = NormalDist().inv_cdf((1+confidence)/2)
        result['ci'+str(round(100*confidence))] = [max(0.,score-z*se),min(1.,score+z*se)]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--lock',type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.report,args.lock),indent=2))
