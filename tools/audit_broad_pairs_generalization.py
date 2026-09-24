#!/usr/bin/env python3
"""Fixed-checkpoint held-out ranking diagnostic; never selects or trains a model."""
import argparse
import json
from pathlib import Path
from statistics import NormalDist
import numpy as np
import torch
from evaluate_long_trace_selfplay import digest, read, verify_files, write_once

LOG = Path('logs/exploration_1v1')
PLAN = LOG/'broad_pairs_generalization_plan.json'


def predict(stem, x):
    weights = {k:v.detach() for k,v in torch.jit.load(stem+'.model', map_location='cpu').named_parameters()}
    assert int(weights['input_size']) == 986 and int(weights['tensor_version']) == 1
    assert all(torch.isfinite(v).all() for v in weights.values())
    h = torch.from_numpy(x)
    with torch.no_grad():
        for i in range(int(weights['hidden_layers'])):
            h = torch.nn.functional.linear(h, weights[f'hidden_blocks.{2*i}.weight'], weights[f'hidden_blocks.{2*i}.bias']).relu()
        h = torch.nn.functional.linear(h, weights['output.weight'], weights['output.bias']).sigmoid()
    values = h.numpy().reshape(-1,2).astype(float)
    assert np.isfinite(values).all()
    return values


def interval(values, z):
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1)/np.sqrt(len(values)))
    return dict(mean=mean, source_game_se=se, family_ci99=[mean-z*se, mean+z*se])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', required=True, type=int, choices=[2000,10000])
    args = parser.parse_args()
    plan = read(PLAN)
    verify_files(plan['file_sha256'])
    torch.set_num_threads(2)
    report_path = LOG/'broad_pairs_full_validation_labels.json'
    report = read(report_path)
    audit = read(LOG/'broad_pairs_full_validation_labels.analysis.json')
    verify_files(audit['file_sha256'])
    roots = read(Path(report['positions']))
    train_roots = read(LOG/'broad_pairs_full_train_positions.json')
    assert len(roots) == 1024 and len({r['game_seed'] for r in roots}) == 1024
    assert not {r['game_seed'] for r in roots} & {r['game_seed'] for r in train_roots}
    assert all(len(r['alternatives']) == 2 and r['native_request'] == r['alternatives'][0]['request_index'] for r in roots)
    assert report['rollouts_per_action'] == 64 and report['afterstate_width'] == 986
    x = np.fromfile(str(report_path)+'.afterstates.f32', dtype='<f4').reshape(2048,986)
    assert np.isfinite(x).all()
    parent = predict(plan['parent'], x)
    recorded = np.array([[a['nn_value'] for a in r['alternatives']] for r in roots])
    parent_error = float(np.max(np.abs(parent-recorded)))
    assert parent_error <= 1e-5
    candidate = plan['output']+f'/checkpoint_step_{args.step}'
    values = predict(candidate, x)
    target = np.array([r['comparisons'][1]['adjusted_delta'] for r in audit['results']])
    noise_variance = np.array([r['comparisons'][1]['adjusted_paired_se']**2 for r in audit['results']])
    gap, old_gap = values[:,1]-values[:,0], parent[:,1]-parent[:,0]
    # Native wins exact ties. The native is the original GPU choice, so tiny
    # parent CPU/GPU reversals are counted separately instead of redefining it.
    changed = gap > 0
    gain = changed*target
    # Noise squared cancels in this paired difference. The validation labels
    # neither fit the model nor choose its checkpoint; both fixed saves report.
    improvement = (old_gap-target)**2-(gap-target)**2
    z = NormalDist().inv_cdf(1-.01/(2*plan['interval_family_size']))
    bands = {}
    remaining = np.array([156-r['cells_filled'] for r in roots])
    for low, high in plan['bands_remaining']:
        mask = (remaining >= low) & (remaining <= high)
        assert int(mask.sum()) == 256
        bands[f'{low}-{high}'] = dict(roots=int(mask.sum()),
            changed_fraction=float(changed[mask].mean()),
            descriptive_local_gain=float(gain[mask].mean()),
            descriptive_gap_mse_improvement=float(improvement[mask].mean()))
    result = dict(step=args.step, candidate=candidate, roots=len(roots),
        parent_cpu_prediction_max_error=parent_error,
        parent_cpu_preference_reversals=int((old_gap > 0).sum()),
        choice_change_fraction=float(changed.mean()),
        changed_with_preference_over_1e5_fraction=float((gap > 1e-5).mean()),
        local_gain_with_frozen_sweep_continuation=interval(gain,z),
        paired_gap_mse_improvement=interval(improvement,z),
        parent_gap_mse=float(((old_gap-target)**2).mean()),
        candidate_gap_mse=float(((gap-target)**2).mean()),
        estimated_label_noise_variance=float(noise_variance.mean()),
        probability_change_rms=float(np.sqrt(np.mean((values-parent)**2))),
        root_mean_change_rms=float(np.sqrt(np.mean((values.mean(1)-parent.mean(1))**2))),
        bands_descriptive_only=bands,
        scope=plan['scope'],
        file_sha256={**audit['file_sha256'], candidate+'.model':digest(candidate+'.model'),
                     str(PLAN):digest(PLAN), __file__:digest(__file__)})
    verify_files(plan['file_sha256'])
    write_once(LOG/f'broad_pairs_generalization_step_{args.step}.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
