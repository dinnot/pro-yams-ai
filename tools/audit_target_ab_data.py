#!/usr/bin/env python3
"""Independently check frozen-game target A/B data and hash its evidence."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path


def audit(root):
    m = json.loads((root / 'manifest.json').read_text())
    assert m['complete'] and m['format'] == 'target_ab_1v1_v1_native_endian'
    assert m['real_dp'] and m['lucky_yams'] and not m['exploration']
    assert m['td_lambda'] == .95
    assert m['games'] % (10 * len(m['history'])) == 0
    assert m['historical_games'] == m['games'] // 5
    assert m['samples'] == m['games'] * 156 * 9 // 10
    assert (root / 'states.f32').stat().st_size == m['samples'] * m['width'] * 4
    assert (root / 'margins.i32').stat().st_size == m['games'] * 4
    assert (root / 'targets.f64').stat().st_size == m['samples'] * 2 * 8
    targets = array('d')
    with (root / 'targets.f64').open('rb') as f:
        targets.fromfile(f, m['samples'] * 2)
    assert all(math.isfinite(t) and 0 <= t <= 1 for t in targets)
    offset = 0
    changed = 0
    squared_shift = 0.0
    for i in range(m['games']):
        past = i % 5 == 0
        count = 78 if past else 156
        for j in range(offset, offset + count):
            a, b = targets[2*j:2*j+2]
            if not past:
                assert a == b, f'nonhistorical target changed in game {i}'
            else:
                assert b in (0., .5, 1.), f'MC label is not an outcome in game {i}'
                changed += a != b
                squared_shift += (a - b)**2
        offset += count
    assert offset == m['samples']
    audits = json.loads((root / 'audits.json').read_text())
    assert len(audits) == m['verified_reference_games']
    checked = 0
    for i, game in enumerate(audits):
        assert game['game'] == i and game['seed'] == m['seed_start'] + i
        assert game['excluded'] == ((i // 5) % 2 if i % 5 == 0 else -1)
        assert game['sample_offset'] == i*156 - ((i+4)//5)*78
        steps = game['steps']
        assert len(steps) == 156
        out = game['sample_offset']
        for t, step in enumerate(steps):
            assert step['player'] in (0, 1)
            assert 0 <= step['pre_roll_value'] <= 1
            if step['player'] == game['excluded']:
                continue
            # Forward weighted sum, independent of C++ backward recursion.
            terminal = game['p0_result'] if step['player'] == 0 else 1-game['p0_result']
            value, weight = 0., 1.
            for future in steps[t+1:]:
                v = future['pre_roll_value']
                if future['player'] != step['player']:
                    v = 1-v
                value += weight * .05 * v
                weight *= .95
            value += weight * terminal
            a, b = targets[2*out:2*out+2]
            assert math.isclose(a, value, abs_tol=1e-12), f'TD mismatch in game {i}, turn {t}'
            expected_b = terminal if game['excluded'] >= 0 else a
            assert b == expected_b, f'arm B mismatch in game {i}, turn {t}'
            checked += 1
            out += 1
        assert out == game['sample_offset'] + game['sample_count']
    hashes = {}
    for name in ['manifest.json', 'audits.json', 'states.f32', 'targets.f64', 'margins.i32']:
        with (root / name).open('rb') as f:
            hashes[name] = hashlib.file_digest(f, 'sha256').hexdigest()
    return {'complete': True, 'games': m['games'], 'samples': m['samples'],
            'independently_checked_targets': checked,
            'changed_historical_targets': changed,
            'historical_target_shift_rms': math.sqrt(squared_shift/(m['historical_games']*78)),
            'file_sha256': hashes}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2))
