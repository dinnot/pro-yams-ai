#!/usr/bin/env python3
"""Audit the corrected restricted SS/LS probe and describe corpus coverage."""
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/exploration_1v1/middle_duel_race_probe_v2'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''): h.update(block)
    return h.hexdigest()


def main():
    plan = json.loads((OUT/'plan.json').read_text())
    for path, expected in plan['file_sha256'].items(): assert digest(path) == expected, path
    with (OUT/'results.csv').open() as f:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert len(rows) == 16
    seen = set()
    for r in rows:
        identity = tuple(r[k] for k in ['column', 'clean_bonus', 'opponent_golden', 'lucky_yams'])
        assert identity not in seen; seen.add(identity)
        assert r['column'] in [1, 4] and r['rolls'] == (3 if r['column'] == 1 else 2)
        assert r['clean_bonus'] in [0, 200]
        assert r['opponent_golden'] in [0, 1] and r['lucky_yams'] in [0, 1]
        assert abs(r['br0_margin']-r['selfish_margin']-r['br0_gain']) < 1e-9
        assert abs(r['selfish_margin']-r['br1_margin']-r['br1_gain']) < 1e-9
        assert r['br0_gain'] >= -1e-9 and r['br1_gain'] >= -1e-9
        # Zero-sum minimax sandwich from unilateral response definitions.
        assert r['br1_margin']-1e-9 <= r['minimax_margin'] <= r['br0_margin']+1e-9
        if not r['opponent_golden']:
            assert max(abs(r[k]) for k in ['selfish_margin', 'br0_margin', 'br1_margin', 'minimax_margin']) < 1e-9
    checks = {k: float(v) for k, v in re.findall(r'(\w+)=([0-9.e+\-]+)', (OUT/'run.log').read_text())}
    for k in ['ordered_oracle_max_error', 'symmetry_max_error', 'no_opponent_control_max_abs_margin']:
        assert checks[k] < 1e-9
    assert checks['native_checked_leaves'] > 0

    # Existing collected states, chosen without using their outcome labels.
    # These are correlated afterstates, so frequencies are descriptive only.
    corpus = ROOT/'logs/exploration_1v1/target_ab_data/states.f32'
    manifest = json.loads(corpus.with_name('manifest.json').read_text())
    assert manifest['width'] == 986 and manifest['samples'] == 1123200
    x = np.memmap(corpus, dtype=np.float32, mode='r', shape=(manifest['samples'], 986))
    bands = [(0, 31), (32, 54), (55, 77), (78, 100), (101, 124), (125, 155)]
    counts = [dict(remaining_low=a, remaining_high=b, states=0,
                   both_players_both_middle_open_in_free_or_turbo=0,
                   both_players_live_middle_race_in_free_or_turbo=0,
                   only_four_free_or_turbo_middle_cells_remain=0) for a, b in bands]
    for start in range(0, len(x), 16384):
        z = x[start:start+16384]
        cells = z[:, :312].reshape(-1, 2, 6, 13, 2)
        filled = cells[..., 0] == 1
        positive = cells[..., 1] > 0
        remaining = 156-filled.sum(axis=(1, 2, 3))
        assert np.max(np.abs(z[:, 582]-(156-remaining)/156)) < 1e-6
        mid_open = ~filled[:, :, :, 6:8]
        both_open = mid_open.all(axis=(1, 3))[:, [1, 4]].any(axis=1)
        live_per_player = mid_open.any(axis=3) & (~filled[:, :, :, 6:8] | positive[:, :, :, 6:8]).all(axis=3)
        live_race = live_per_player.all(axis=1)[:, [1, 4]].any(axis=1)
        for count, (low, high) in zip(counts, bands):
            selected = (remaining >= low) & (remaining <= high)
            count['states'] += int(selected.sum())
            count['both_players_both_middle_open_in_free_or_turbo'] += int((selected & both_open).sum())
            count['both_players_live_middle_race_in_free_or_turbo'] += int((selected & live_race).sum())
            count['only_four_free_or_turbo_middle_cells_remain'] += int((selected & both_open & (remaining == 4)).sum())
    assert sum(c['states'] for c in counts) == len(x)
    result = dict(scope=plan['scope'], results=rows, checks=checks,
                  native_transition_correction='v1 is invalidated: it omitted erasure of a filled partner after a scratch. v2 calls apply_placement for every child.',
                  corpus_scope='Correlated afterstate counts from the existing Sweep/historical corpus; no outcomes inspected. Live race means each player has an open middle cell and neither has a middle scratch. Column access, placement timing and future clean completion are not guaranteed. The synthetic all-max outside board is not a representative game sample.',
                  corpus_counts=counts, corpus_sha256=digest(corpus),
                  limitations=['Own-utility policy is a restricted mathematical comparator, not Sweep-v1 or a claim of exact equality with existing DP forecasts.',
                               'Expected column margin is not whole-game winning probability.',
                               'Four forced alternating section turns omit competing columns and controllable timing.',
                               'Lucky first-roll rerolling is legal and permitted here; native playing solver currently forces a wildcard placement.',
                               'Existing V2 poison flags already address immediate SS/LS threats; a new proposal must add evolving joint-race information.'])
    (OUT/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    files = [Path(p) for p in plan['file_sha256']]
    files += [Path(__file__).resolve(), *[OUT/n for n in ['plan.json', 'probe', 'results.csv', 'run.log', 'analysis.json']]]
    archive = OUT/'frozen'; archive.mkdir(exist_ok=True)
    records = {}
    for i, source in enumerate(dict.fromkeys(files)):
        target = archive/f'{i:03d}_{source.name}'
        shutil.copy2(source, target)
        sha = digest(source); assert digest(target) == sha
        records[str(source)] = dict(sha256=sha, archive_path=str(target))
    (OUT/'archive.json').write_text(json.dumps(dict(verified_artifacts=len(records), files=records), indent=2)+'\n')
    print(json.dumps(dict(checks=checks, corpus_counts=counts, archived=len(records)), indent=2))


if __name__ == '__main__': main()
