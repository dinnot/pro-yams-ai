#!/usr/bin/env python3
"""Reconcile native-Sweep restricted diagnostics; no whole-game promotion gate."""
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT/'logs/exploration_1v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''): h.update(chunk)
    return h.hexdigest()


def main():
    results = {}; files = [Path(__file__).resolve()]
    corrected = list(csv.DictReader((LOG/'middle_duel_race_probe_v2/results.csv').open()))
    for name in ['middle_duel_native_nn', 'middle_duel_native_nn_v2', 'middle_duel_native_realistic']:
        folder = LOG/name
        plan = json.loads((folder/'plan.json').read_text())
        for p, expected in plan['file_sha256'].items(): assert sha(p) == expected, p
        files.extend(Path(p) for p in plan['file_sha256'])
        files.extend(folder/n for n in ['plan.json', 'probe', 'results.csv', 'run.log'])
        rows = list(csv.DictReader((folder/'results.csv').open()))
        assert len(rows) == 8
        assert len({(r['column'], r['clean_bonus'], r['objective']) for r in rows}) == 8
        for r in rows:
            v = {k: float(x) for k, x in r.items() if k != 'objective'}
            assert v['column'] in [1, 4] and v['clean_bonus'] in [0, 200]
            assert r['objective'] in ['win_score', 'column_margin']
            assert v['symmetry_error'] < 1e-8
            assert abs(v['br0']-v['sweep_margin_or_score']-v['br0_gain']) < 1e-9
            assert abs(v['sweep_margin_or_score']-v['br1']-v['br1_gain']) < 1e-9
            assert min(v['br0_gain'], v['br1_gain']) >= -1e-9
            assert v['br1']-1e-9 <= v['minimax'] <= v['br0']+1e-9
            assert v['nodes'] == 2602 and v['inference_rows'] == 11598
            assert v['native_decisions'] == 2602*252*(3 if v['column'] == 1 else 2)
            if r['objective'] == 'column_margin':
                c = next(x for x in corrected if x['column'] == r['column'] and x['clean_bonus'] == r['clean_bonus']
                         and x['opponent_golden'] == '1' and x['lucky_yams'] == '1')
                assert abs(v['minimax']-float(c['minimax_margin'])) < 1e-9
            else:
                assert all(0 <= v[k] <= 1 for k in ['sweep_margin_or_score', 'br0', 'br1', 'minimax'])
        diagnostics = []
        for line in (folder/'run.log').read_text().splitlines():
            if line.startswith('predictions '):
                d = {k: float(v) for k, v in re.findall(r'(\w+)=([0-9.e+\-]+)', line)}
                assert d['total'] == 11598
                if name == 'middle_duel_native_nn_v2':
                    assert d['min'] == d['max'] == 1 and d['exact_one'] == d['total']
                if name == 'middle_duel_native_realistic':
                    assert 0 < d['min'] < d['max'] < 1 and d['exact_one'] == d['exact_zero'] == 0
                diagnostics.append(d)
        if name != 'middle_duel_native_nn': assert len(diagnostics) == 4
        results[name] = dict(scope=plan['scope'], rows=rows, prediction_diagnostics=diagnostics)
    assert (LOG/'middle_duel_native_nn/results.csv').read_bytes() == (LOG/'middle_duel_native_nn_v2/results.csv').read_bytes()
    # Clean status changes surrounding NN inputs, but the symmetric terminal
    # win/draw ordering of SS/LS outcomes is unchanged in these fixtures.
    for col in ['1', '4']:
        theoretical = [float(r['minimax']) for d in results.values() for r in d['rows']
                       if r['column'] == col and r['objective'] == 'win_score']
        assert max(theoretical)-min(theoretical) < 1e-9
    result = dict(scope='Restricted diagnostic audit, not independently confirmed ordinary-game strength.',
                  results=results, exact_saturation_rerun_reproduced=True,
                  interpretation='All-max fixture saturates every prediction at 1.0 and is unsuitable for estimating ordinary policy weakness. Mirroring observed score rows removes saturation; exact best responses still improve restricted win score. The mirrored four-cell roots remain synthetic and were absent from the sampled ordinary corpus.',
                  next_question='Does a coupled-race value improve actual midgame action ranking under normal continuation and competing columns?',
                  source_files={str(p): sha(p) for p in dict.fromkeys(files)})
    output = LOG/'middle_duel_native_audit.json'; output.write_text(json.dumps(result, indent=2)+'\n')
    files.append(output); archive = LOG/'frozen_middle_duel_native'; archive.mkdir(exist_ok=True)
    records = {}
    for i, source in enumerate(dict.fromkeys(files)):
        target = archive/f'{i:03d}_{source.name}'; shutil.copy2(source, target)
        expected = sha(source); assert sha(target) == expected
        records[str(source)] = dict(sha256=expected, archive_path=str(target))
    (LOG/'middle_duel_native_archive.json').write_text(json.dumps(dict(verified_artifacts=len(records), files=records), indent=2)+'\n')
    print(json.dumps(dict(verified_artifacts=len(records), native_cases=24, saturation_rerun_identical=True), indent=2))


if __name__ == '__main__': main()
