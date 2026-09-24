#!/usr/bin/env python3
"""Describe systematic action-value errors in the existing frozen rollout data.

Groups depend on board/action metadata, never the measured rollout outcome.
Each source game contributes one averaged observation to a group. This keeps
correlated sibling actions from masquerading as independent observations.
Both splits were used in earlier exploration: this is diagnostic, not a new
independent confirmation or an estimate of full-policy strength.
"""
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np

LOG = Path('logs/exploration_1v1')
OUTPUT = LOG/'midgame_action_bias.json'
COLUMNS = ['Down','Free','Up','Middle','Turbo','UpDown']
ROWS = ['1s','2s','3s','4s','5s','6s','SS','LS','FullHouse','FourKind','Straight','Under8','Yams']

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    assert not OUTPUT.exists(), 'refusing to overwrite diagnostic'
    hashes = {str(Path(__file__).resolve()):digest(__file__)}
    split_data = {}
    for split in ('train','validation'):
        positions_path = LOG/f'midgame_scale_{split}_positions.json'
        audit_path = LOG/f'midgame_scale_{split}_labels.analysis.json'
        roots = json.loads(positions_path.read_text())
        audit = json.loads(audit_path.read_text())
        assert audit['complete'] and len(roots)==audit['roots']
        for path, expected in audit['file_sha256'].items():
            assert digest(path)==expected, path
            hashes[path]=expected
        hashes[str(audit_path)]=digest(audit_path)
        hashes[str(positions_path)]=digest(positions_path)
        groups = {}
        seeds = set()
        for root, result in zip(roots,audit['results']):
            assert root['game_seed']==result['source_game_seed']
            assert root['game_seed'] not in seeds
            seeds.add(root['game_seed'])
            native = root['alternatives'][result['native_action']]
            assert native['request_index']==root['native_request']
            own = root['cells'][root['current_player']]
            local = {}
            for action, comparison in zip(root['alternatives'],result['comparisons']):
                if action['request_index']==native['request_index']:
                    continue
                nn_delta = action['nn_value']-native['nn_value']
                delta = comparison['adjusted_delta']
                row, col = action['row'],action['column']
                scratch = action['score']==0
                lower_clean_alive = all(v!=0 for v in own[col][6:])
                labels = ['all', 'to_column_'+COLUMNS[col], 'to_row_'+ROWS[row],
                    'to_scratch' if scratch else 'to_positive',
                    'native_scratch' if native['score']==0 else 'native_positive',
                    'nn_gap_under_001' if nn_delta>=-.01 else 'nn_gap_over_001',
                    'remaining_'+('32_54' if 156-root['cells_filled']<=54 else
                                  '55_77' if 156-root['cells_filled']<=77 else
                                  '78_100' if 156-root['cells_filled']<=100 else '101_124')]
                dc = root['coefficients'][col]-root['coefficients'][native['column']]
                labels.append('coefficient_'+('higher' if dc>0 else 'lower' if dc<0 else 'same'))
                if scratch and row>=6:
                    labels.append('scratch_lower_clean_alive' if lower_clean_alive else 'scratch_lower_already_broken')
                if scratch and row<=5:
                    labels.append('scratch_upper')
                for label in labels:
                    local.setdefault(label,[]).append([delta,nn_delta,delta-nn_delta])
            for label, values in local.items():
                groups.setdefault(label,[]).append(np.mean(values,axis=0))
        split_data[split] = groups
    family = sum(len(groups)*3 for groups in split_data.values())
    z = NormalDist().inv_cdf(1-.01/(2*family))
    results = {}
    for split,groups in split_data.items():
        results[split] = {}
        for name, values in sorted(groups.items()):
            x = np.array(values)
            assert np.isfinite(x).all()
            result = dict(source_games=len(x))
            for index,metric in enumerate(('rollout_delta','nn_delta','relative_value_error')):
                mu=float(x[:,index].mean())
                se=float(x[:,index].std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None
                result[metric]=dict(mean=mu,se=se,
                    family_ci99=[mu-z*se,mu+z*se] if se is not None else None)
            results[split][name]=result
    replicated = []
    for name,a in results['train'].items():
        b=results['validation'].get(name)
        if b is None or min(a['source_games'],b['source_games'])<30:
            continue
        ca=a['relative_value_error']['family_ci99'];cb=b['relative_value_error']['family_ci99']
        if (ca[0]>0 and cb[0]>0) or (ca[1]<0 and cb[1]<0):
            replicated.append(name)
    report = dict(scope=__doc__,
        estimand='Mean within-source-game alternative-minus-native value, uniform within each metadata group; source games equally weighted. Relative value error is rollout delta minus NN delta. Positive error alone does not mean the alternative is better.',
        uncertainty='Normal approximation over independent source-game cluster averages, including rollout noise and root heterogeneity; Bonferroni across all displayed split/group/metric means. Small groups remain unreliable. Old splits are not fresh confirmation.',
        family_comparisons=family,z=z,results=results,
        same_direction_family_interval_excludes_zero_in_both_splits=replicated,file_sha256=hashes)
    with OUTPUT.open('x') as f: json.dump(report,f,indent=2);f.write('\n')
    for split in results:
        print(split,'all',results[split]['all'])
    print('Replicated descriptive relative-bias groups:',replicated)
    print('Saved',OUTPUT)

if __name__=='__main__':
    main()
