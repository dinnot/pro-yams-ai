#!/usr/bin/env python3
"""Continue untouched follow-up samples after the archive-only driver failure."""
import os
from pathlib import Path
import shutil
import traceback
from evaluate_long_trace_selfplay import read,digest,verify_files,write_once
from run_margin_outcome_cycle import evaluate,run_logged,refresh

LOG=Path('logs/exploration_1v1')


def main():
    ablation_path=LOG/'margin_flat_ablation_plan.json'
    validation_path=LOG/'fixed_opponent_gpu_validation_plan.json'
    ablation=read(ablation_path);validation=read(validation_path)
    prior=read(LOG/'margin_outcome_cycle.complete.json')
    assert prior['bookkeeping_recovered'] and not prior['confirmed_improvement']
    for pid in (ablation['wait_for_pid'],validation['wait_for_pid']):
        assert not Path(f'/proc/{pid}').exists(),'old driver PID still exists'
    verify_files(ablation['file_sha256']);verify_files(validation['file_sha256'])
    write_once(LOG/'margin_followups_recovery.lock.json',dict(pid=os.getpid(),
        ablation_plan_sha256=digest(ablation_path),validation_plan_sha256=digest(validation_path),
        script_sha256=digest(__file__),
        reason='Original driver failed only in final archiving; earlier queued drivers exited before starting their samples. Fixed samples and criteria are unchanged.'))
    for prefix in ('margin_flat_ablation_screen','fixed_opponent_initial_identity','fixed_opponent_smoke'):
        assert not (LOG/(prefix+'.command.json')).exists(),'a follow-up already started'
    print('Starting original fixed head-ablation sample after verified bookkeeping recovery.',flush=True)
    result=evaluate(ablation,'margin_flat_ablation_screen',ablation['candidate'],ablation['screen_games'],ablation['screen_seed'])
    gate=result['ci95'][0]>.5
    write_once(LOG/'margin_flat_ablation_selected_candidate.json',dict(candidate=ablation['candidate'],
        screen_score=result['score'],screen_ci95=result['ci95'],confirmation_gate_passed=gate))
    confirmation=None
    if gate:
        confirmation=evaluate(ablation,'margin_flat_ablation_confirmation',ablation['candidate'],
            ablation['confirmation_games'],ablation['confirmation_seed'])
    verify_files(ablation['file_sha256'])
    improved=bool(confirmation and confirmation['ci99'][0]>.5)
    write_once(LOG/'margin_flat_ablation_cycle.complete.json',dict(screen=result,
        confirmation_ran=gate,confirmed_improvement=improved,recovered_execution=True))
    if improved:
        write_once(LOG/'fixed_opponent_validation_cycle.complete.json',
            {'skipped':'A preceding experiment independently confirmed an improvement.'})
        refresh();return
    verify_files(validation['file_sha256'])
    print('Starting originally registered isolated fixed-opponent GPU checks.',flush=True)
    for entry in validation['checks']:
        if entry['name']=='fixed_opponent_smoke':
            directory=Path('checkpoints/exploration_1v1/fixed_opponent_smoke');directory.mkdir()
            shutil.copyfile(validation['incompatible_history_fixture'],directory/'checkpoint_step_0.model')
        run_logged(entry['command'],entry['name'])
        if entry['name']=='fixed_opponent_initial_identity':
            assert digest(LOG/'fixed_opponent_initial_identity.json.games.csv')==validation['expected_identity_csv_sha256']
    verify_files(validation['file_sha256'])
    write_once(LOG/'fixed_opponent_validation_cycle.complete.json',dict(identity_games=512,
        exact_native_gameplay_identity=True,fixed_opponent_smoke=read(LOG/'fixed_opponent_smoke_audit.json'),
        fixed_opponent_resume=read(LOG/'fixed_opponent_resume_smoke_audit.json'),recovered_execution=True,
        scope='GPU compatibility and integration checks only; no full fixed-opponent training run.'))
    refresh();print('All original follow-ups completed.',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception:
        with (LOG/'margin_followups_recovery.failure.txt').open('a') as f:
            traceback.print_exc(file=f)
        refresh();raise
