#!/usr/bin/env python3
"""Regenerate the complete exploration report from notes and audited artifacts.

With --watch, refresh once per minute while the registered DP-duel training
or evaluation watcher is live. Never starts training, evaluates models, or
changes frozen experiment protocols. Add subsequent experiments to RUNS and
MATCHES when registering them; maintain narrative findings in the journal.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT/'logs/exploration_1v1'
REPORT = ROOT/'EXPLORATION_REPORT.md'
BASELINE = 'checkpoints/endgame_pilot/sweep_v1/shell_155'
RUNS = [('dp_duel', 'Integrated crush-payoff DP features (V4)'),
        ('aux_duel', 'Auxiliary terminal column supervision'),
        ('column_residual', 'Shared column/duel residual architecture'),
        ('long_trace', 'Nearly greedy self-play with longer TD traces'),
        ('margin_distribution', 'DP-conditioned terminal margin distribution'),
        ('outcome_mc', 'Matched terminal win/loss MC control'),
        ('fixed_opponent', 'Greedy best-response training against frozen Sweep-v1'),
        ('counterfactual', 'Online outcome supervision of alternative placements'),
        ('turn_flexibility', 'V5 exact one-turn scoring flexibility')]
MATCHES = [
 ('boundary_residual_v1_screen_step_2000','Dedicated boundary correction: 2000 updates'),
 ('boundary_residual_v1_screen_step_10000','Dedicated boundary correction: 10000 updates'),
 ('boundary_residual_v1_confirmation','Dedicated boundary correction: independent confirmation'),
 ('boundary_residual_v1_field_sp10_500k','Dedicated boundary correction: SP10-500k crossplay'),
 ('boundary_residual_v1_field_sweep_v2','Dedicated boundary correction: Sweep-v2 crossplay'),
 ('boundary_access_v1_screen_step_2000','Directional section-access DP: 2000 updates'),
 ('boundary_access_v1_screen_step_10000','Directional section-access DP: 10000 updates'),
 ('boundary_access_v1_confirmation','Directional section-access DP: independent confirmation'),
 ('boundary_access_v1_field_sp10_500k','Directional section-access DP: SP10-500k crossplay'),
 ('boundary_access_v1_field_sweep_v2','Directional section-access DP: Sweep-v2 crossplay'),
 ('frozen_residual_v2_screen_step_2000','Frozen incumbent + learned correction: 2000 updates'),
 ('frozen_residual_v2_screen_step_10000','Frozen incumbent + learned correction: 10000 updates'),
 ('frozen_residual_v2_confirmation','Frozen incumbent + learned correction: independent confirmation'),
 ('frozen_residual_v2_field_sp10_500k','Frozen incumbent + learned correction: SP10-500k crossplay'),
 ('frozen_residual_v2_field_sweep_v2','Frozen incumbent + learned correction: Sweep-v2 crossplay'),
 ('midgame_policy_screen_step_2000','Direct paired-policy learning: 2000 updates'),
 ('midgame_policy_screen_step_10000','Direct paired-policy learning: 10000 updates'),
 ('midgame_policy_confirmation','Direct paired-policy learning: independent confirmation'),
 ('midgame_policy_field_sp10_500k','Direct paired-policy learning: SP10-500k crossplay'),
 ('midgame_policy_field_sweep_v2','Direct paired-policy learning: Sweep-v2 crossplay'),
 ('broad_pairs_screen_step_2000','Broad paired midgame learning: 2000 updates'),
 ('broad_pairs_screen_step_10000','Broad paired midgame learning: 10000 updates'),
 ('broad_pairs_confirmation','Broad paired midgame learning: independent confirmation'),
 ('broad_pairs_field_sp10_500k','Broad paired midgame learning: SP10-500k crossplay'),
 ('broad_pairs_field_sweep_v2','Broad paired midgame learning: Sweep-v2 crossplay'),
 ('screen_soup_sweeps12','Equal-weight Sweep-v1/v2 soup'),
 ('screen_soup_recent','Recent SP10 checkpoint soup'),
 ('screen_sweep_v2s3','Sweep-v2s3 control'),
 ('confirm_soup_sweeps12','Sweep soup: independent old-baseline confirmation'),
 ('supplement_soup_vs_sweepv1','Sweep soup: direct Sweep-v1 comparison'),
 ('screen_output_sweeps_vs_sweepv1','Probability-output ensemble'),
 ('target_ab_screen_tdlambda_250','Historical-target pilot: ordinary TD, 250 updates'),
 ('target_ab_screen_tdlambda_1000','Historical-target pilot: ordinary TD, 1000 updates'),
 ('target_ab_screen_mc_historical_250','Historical-target pilot: MC historical games, 250 updates'),
 ('target_ab_screen_mc_historical_1000','Historical-target pilot: MC historical games, 1000 updates'),
 ('screen_logit_scale_0p85','Logit scale 0.85'),
 ('screen_logit_scale_1p15','Logit scale 1.15'),
 ('midgame_branch_v1_screen_500','First midgame training cycle: 500 updates'),
 ('midgame_branch_v1_screen_2000','First midgame training cycle: 2000 updates'),
 ('midgame_scale_screen','Expanded midgame rollout training'),
 ('dp_risk_screen_step_2000','V3 DP risk features: 2000 updates'),
 ('dp_risk_screen_step_10000','V3 DP risk features: 10000 updates'),
 ('capacity_expand_screen_step_2000','V3 + fresh network capacity: 2000 updates'),
 ('capacity_expand_screen_step_10000','V3 + fresh network capacity: 10000 updates'),
 ('chance_return_screen_step_2000','Chance-corrected MC self-play: 2000 updates'),
 ('chance_return_screen_step_10000','Chance-corrected MC self-play: 10000 updates'),
 ('original_lr_screen_step_2000','Original starting learning rate: 2000 updates'),
 ('original_lr_screen_step_10000','Original starting learning rate: 10000 updates'),
 ('dp_duel_screen_step_2000','V4 integrated duel features: 2000 updates'),
 ('dp_duel_screen_step_10000','V4 integrated duel features: 10000 updates'),
 ('dp_duel_confirmation','V4: independent confirmation'),
 ('direct_search_screen','Direct midgame lookahead: gameplay screen'),
 ('direct_search_confirmation','Direct midgame lookahead: independent confirmation'),
 ('aux_duel_screen_step_2000','Auxiliary column supervision: 2000 updates'),
 ('aux_duel_screen_step_10000','Auxiliary column supervision: 10000 updates'),
 ('aux_duel_confirmation','Auxiliary column supervision: independent confirmation'),
 ('column_residual_screen_step_2000','Shared column/duel residual: 2000 updates'),
 ('column_residual_screen_step_10000','Shared column/duel residual: 10000 updates'),
 ('column_residual_confirmation','Shared column/duel residual: independent confirmation'),
 ('long_trace_screen_step_2000','Nearly greedy TD self-play: 2000 updates'),
 ('long_trace_screen_step_10000','Nearly greedy TD self-play: 10000 updates'),
 ('long_trace_confirmation','Nearly greedy TD self-play: independent confirmation'),
 ('margin_distribution_screen_step_2000','Distributional margin: 2000 updates'),
 ('margin_distribution_screen_step_10000','Distributional margin: 10000 updates'),
 ('outcome_mc_screen_step_2000','Terminal win/loss control: 2000 updates'),
 ('outcome_mc_screen_step_10000','Terminal win/loss control: 10000 updates'),
 ('margin_outcome_confirmation','Outcome experiment: independent confirmation'),
 ('margin_flat_ablation_screen','Trained distributional network with head removed'),
 ('margin_flat_ablation_confirmation','Head removal: independent confirmation'),
 ('fixed_opponent_screen_step_2000','Fixed Sweep-v1 opponent: 2000 updates'),
 ('fixed_opponent_screen_step_10000','Fixed Sweep-v1 opponent: 10000 updates'),
 ('fixed_opponent_confirmation','Fixed opponent: independent Sweep-v1 confirmation'),
 ('fixed_opponent_field_sp10_500k','Fixed opponent: conditional SP10-500k crossplay'),
 ('fixed_opponent_field_sweep_v2','Fixed opponent: conditional Sweep-v2 crossplay'),
 ('counterfactual_screen_step_2000','Alternative-placement supervision: 2000 updates'),
 ('counterfactual_screen_step_10000','Alternative-placement supervision: 10000 updates'),
 ('counterfactual_confirmation','Alternative-placement supervision: independent confirmation'),
 ('counterfactual_field_sp10_500k','Alternative-placement supervision: SP10-500k crossplay'),
 ('counterfactual_field_sweep_v2','Alternative-placement supervision: Sweep-v2 crossplay'),
 ('turn_flexibility_screen_step_2000','V5 scoring flexibility: 2000 updates'),
 ('turn_flexibility_screen_step_10000','V5 scoring flexibility: 10000 updates'),
 ('turn_flexibility_confirmation','V5 scoring flexibility: independent confirmation'),
 ('turn_flexibility_field_sp10_500k','V5 scoring flexibility: SP10-500k crossplay'),
 ('turn_flexibility_field_sweep_v2','V5 scoring flexibility: Sweep-v2 crossplay'),
]


def read(path):
    return json.loads(path.read_text())


def process_matches(pid, expected):
    try:
        actual = [x.decode() for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if x]
        return actual == expected
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False


def watcher_live(prefix):
    # This checks actual process command lines, not a stale PID/lock file.
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = [x.decode() for x in (path/'cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if (args == ['python3', f'tools/finish_{prefix}_cycle.py'] or
            (prefix == 'fixed_opponent' and args == ['python3','tools/run_fixed_opponent_cycle.py']) or
            (prefix == 'counterfactual' and args == ['python3','tools/run_counterfactual_cycle.py']) or
            (prefix == 'turn_flexibility' and args == ['python3','tools/run_turn_flexibility_cycle.py']) or
            (prefix == 'broad_pairs' and args == ['python3','tools/run_broad_pairs_cycle.py']) or
            (prefix == 'midgame_policy' and args == ['python3','tools/run_midgame_policy_cycle.py']) or
            (prefix == 'paired_match_validation' and args == ['python3','tools/validate_paired_match.py']) or
            (prefix == 'broad_pairs_validation' and args in [
                ['python3','tools/finish_broad_pairs_validation.py'],
                ['python3','tools/finish_broad_pairs_validation_v2.py'],
                ['python3','tools/finish_broad_pairs_validation_v3.py']]) or
            (prefix in ('margin_flat_ablation','fixed_opponent_validation') and args == ['python3','tools/recover_margin_followups.py']) or
            (prefix in ('margin_distribution','outcome_mc') and args == ['python3','tools/run_margin_outcome_cycle.py'])):
            return True
    return False


def nested_markdown(content):
    lines = []
    fenced = False
    for line in content.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("#"):
            line = "##"+line
        lines.append(line)
    return "\n".join(lines)


def render():
    observed = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    targeted_live = False
    completed = []
    for stem, label in MATCHES:
        path = LOG/(stem+'.analysis.json')
        if path.exists():
            completed.append((stem,label,read(path)))
    passed = [(s,l,d) for s,l,d in completed if d.get('b') == [BASELINE]
              and d['games'] == 100000 and 'confirmation' in s and d['ci99'][0] > .5]
    state = ('An independent confirmation meets the 99% score gate against Sweep-v1.' if passed else
             'No independently confirmed improvement over Sweep-v1 yet.')
    lines = ['# Pro Yams AI exploration report', '', f'Last refreshed: **{observed}**.', '',
        'This is the maintained, consolidated report for our repository review and 1v1 improvement work. '
        'The current status and results table below supersede interim status statements in the chronological notes. '
        'The complete journal and initial review are included later in this file.', '',
        '## Current conclusion', '', '**'+state+'**', '',
        'The checkpoint soup beat the original SP10-200k reference in 100,000 independent games '
        '(51.663%, 99% CI 51.256–52.070%), but did not demonstrate an advantage over Sweep-v1. '
        'The user therefore moved the improvement target to Sweep-v1. No exploratory candidate has been deployed.', '',
        '## Scope, hardware and agreed working rules', '',
        '- Focus on 1v1 for faster iteration; 2v2 remains an identified follow-up, with no new 2v2 strength experiment in this exploration.',
        '- Local hardware: RTX 5080 with 16 GB VRAM and AMD Ryzen 9900X. Neural inference in current self-play and screening uses CUDA; dice DP and orchestration run on CPU.',
        '- DP-feature experiments use the established self-play trainer and historical opponents. Custom rollout/fitting code is permitted for the midgame work. The early custom DP trainer was retired before the standard feature experiments.',
        '- Benchmark: frozen Sweep-v1 (`checkpoints/endgame_pilot/sweep_v1/shell_155`). Score means wins plus half draws, divided by games.',
        '- Reference terminology correction: `policy_match_1v1 --verify-reference` compares pooled versus single-game inference and replay on the same selected device. Some chronological notes incorrectly call these CPU/GPU checks. Separately run `--device cpu` matches are the CPU controls; branch-rollout tools have their own explicit reference-device settings.',
        '- Success requires a fresh fixed confirmation sample and a two-sided 99% score interval entirely above 50%. Selection screens, local action improvements and lower losses do not establish success.',
        '- **Training-seed correction:** before the seeded V4 build, the standard trainer ignored CLI `--seed`; earlier journal/plan training seeds record ineffective command arguments. The validated fix routes an optional seed to Torch initialization, initial/recycled games, replay and opponent sampling, and preserves it in saved configs. Partial resume YAML now retains omitted settings. Asynchronous scheduling and non-persisted live RNG/game states still prevent bitwise reproducible training/resume. Standalone gameplay evaluation seeds were already effective; independent evaluation samples remain valid. See [original audit](logs/exploration_1v1/standard_training_seed_audit.json) and [validation](logs/exploration_1v1/seeded_v4_validation.json).',
        '- Current branch: `explore/midgame-policy-improvement`. The prior branch was merged into main at `ec589e9`; exploration edits remain uncommitted. Live serving weights and processes have not been changed.', '',
        '## Training cycles', '']
    if (LOG/'exploration_stopped.json').exists():
        stopped = read(LOG/'exploration_stopped.json')
        at = lines.index('## Current conclusion')
        lines[at:at] = ['**Exploration stopped at the user’s request.** No experiment processes remain. '
                       'All completed results and artifacts are retained. No improvement over Sweep-v1 was confirmed and no candidate was deployed.', '']
    if (LOG/'original_feature_use/verification.json').exists():
        at = lines.index('## Scope, hardware and agreed working rules')
        lines[at:at] = ['## Original feature-use clarification', '',
            'The earlier inactivity finding concerned internal neurons. A direct audit of65536 ordinary states found variation and '
            'nonzero local logit sensitivity for every original986 input. Sampled inactive neuron counts were185/104/172. '
            'Original DP groups generally influence candidate rankings; upperP100 and phase inputs were comparatively weak. '
            'Zero/mean substitutions can create inconsistent tensors and do not prove safe feature removal or training benefit. '
            'Recomputed predictions match10238 saved native values to1.20e-7.', '',
            '[Feature audit](logs/exploration_1v1/original_feature_use/result.json) · '
            '[Verification](logs/exploration_1v1/original_feature_use/verification.json)', '']
    middle_probe = LOG/'middle_duel_race_probe_v2/analysis.json'
    if middle_probe.exists():
        diagnostic = read(middle_probe)
        selected = next(r for r in diagnostic['results'] if r['column']==1 and r['clean_bonus']==200
                        and r['opponent_golden']==1 and r['lucky_yams']==1)
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = ['## Coupled-race investigation (completed without a demonstrated gain)', '',
            'The broad paired-value and direct-policy recipes both failed fresh 100,000-game confirmation. '
            'The coupled two-player Small Sum / Large Sum DP lead was investigated after those failures; its follow-up results are recorded below.', '',
            f"A corrected exact restricted Free-column probe finds unilateral best-response gains of **{selected['br0_gain']:.2f} / "
            f"{selected['br1_gain']:.2f} column points** before the coefficient, for first/second movers against a policy maximizing its own projected utility. "
            'The gap disappears when opponent-imposed thresholds are removed. Native scoring, mutual destruction and terminal payoff checks are included. '
            'This comparator is not Sweep-v1, and the synthetic four-cell fixture does not measure whole-game strength.', '',
            'The first prototype omitted partner-cell erasure after scratches and is explicitly invalidated; only corrected v2 results are used. '
            'Existing V2 poison flags already describe immediate threats. Any new feature must contribute evolving joint-race information.', '',
            '[Corrected probe analysis](logs/exploration_1v1/middle_duel_race_probe_v2/analysis.json) · '
            '[Frozen evidence](logs/exploration_1v1/middle_duel_race_probe_v2/archive.json)', '']
        native_audit = LOG/'middle_duel_native_audit.json'
        if native_audit.exists():
            native = read(native_audit)['results']['middle_duel_native_realistic']['rows']
            selected_native = [r for r in native if r['objective']=='win_score' and r['clean_bonus']=='200']
            insert_at = lines.index('## Scope, hardware and agreed working rules')
            lines[insert_at:insert_at] = [
                'Native-Sweep follow-up completed with CUDA inference and the unchanged native move solver. '
                'The all-max fixture saturates every value at 1.0 and its large errors are not useful ordinary-game evidence. '
                'Mirroring score rows from an actual completed game removes saturation. Exact first-mover win-score best responses '
                f"improve by **{100*float(selected_native[0]['br0_gain']):.3f} / {100*float(selected_native[1]['br0_gain']):.3f} percentage points** "
                'in the Free/Turbo clean-bonus fixtures. These are still synthetic restricted endings, not full-game gains. '
                'The next question is whether joint-race information improves actual middle-game choices with competing columns. '
                'No new feature training has been launched from these diagnostics.', '',
                '[Native policy audit](logs/exploration_1v1/middle_duel_native_audit.json) · '
                '[Native policy frozen evidence](logs/exploration_1v1/middle_duel_native_archive.json)', '']
    middle_association = LOG/'midgame_middle_race/analysis.json'
    if middle_association.exists():
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = [
            'The four joint-race descriptors were checked against paired rollout residuals in the existing broad corpus. '
            'All eight family-wise 99% association intervals include zero; feature differences appear at 1,045/16,384 training '
            'roots and 74/1,024 development roots. No policy was fitted. These reused final-roll decisions do not establish feature utility.', '',
            '[Middle-game association diagnostic](logs/exploration_1v1/midgame_middle_race/analysis.json)', '']
    targeted = LOG/'midgame_middle_race_targeted'
    if (targeted/'selection.json').exists():
        selection = read(targeted/'selection.json')
        done = targeted/'complete.json'
        command_path = targeted/'command.json'
        if command_path.exists():
            targeted_live = process_matches(read(command_path)['driver_pid'], ['python3','tools/run_targeted_middle_race.py'])
        status = ('Completed; audited local result below.' if done.exists() else
                  'CUDA continuation driver verified live.' if targeted_live else
                  'No live driver verified at this refresh; inspect the recorded command and logs.')
        addition = ['## Targeted coupled-race continuation test', '', status, '',
            f"Frozen selection: **{selection['selected_roots']} roots** from {selection['pool_roots']} previously unlabelled captured source games. "
            'Mean joint-race forecast improves by at least 100 weighted points while recorded NN disadvantage is at most 0.005. '
            'Each root has native and one alternative action, with 256 paired CUDA continuations per action, seed 4100000000. '
            'Primary inference concerns only the fixed selected root set; this cannot promote a playing model.', '',
            '[Frozen selection plan](logs/exploration_1v1/midgame_middle_race_targeted/plan.json) · '
            '[Driver log](logs/exploration_1v1/midgame_middle_race_targeted/driver.log)', '']
        if done.exists():
            r = read(done)
            addition += [f"Mean adjusted local gain **{100*r['mean_adjusted_local_gain']:+.4f} pp**, conditional 99% interval "
                f"**[{100*r['fixed_selected_roots_ci99'][0]:+.4f},{100*r['fixed_selected_roots_ci99'][1]:+.4f}] pp**. "
                'The conditional interval covers rollout uncertainty on the selected finite root set; broader transfer remains unproven.', '']
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = addition
    spare_analysis = LOG/'midgame_middle_race_spare/analysis.json'
    if spare_analysis.exists():
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = ['## Spare-opportunity follow-up', '',
            'Optional extra opportunities materially change the restricted race: with clean bonuses, the Free-column first-mover '
            'margin is −5.96 / +6.29 / +7.83 points with zero/one/two spares each. Zero-spare identity, optional-chance monotonicity, '
            'player/budget/bonus symmetry, no-opponent controls and 96 ordered-dice pass fixtures passed. '
            'However, one/two spares change the mean-forecast direction on only 0/1 of the 147 targeted pairs. '
            'All 16 reused-data association intervals include zero. The direct coupled-race correction is set aside; no feature model was trained.', '',
            '[Spare-opportunity analysis](logs/exploration_1v1/midgame_middle_race_spare/analysis.json) · '
            '[Frozen evidence](logs/exploration_1v1/midgame_middle_race_spare/archive.json)', '']
    residual_live = False
    if (LOG/'frozen_residual_v2/experiment_plan.json').exists():
        residual = LOG/'frozen_residual_v2'
        execution = read(residual/'execution.json') if (residual/'execution.json').exists() else {}
        residual_live = bool(execution) and process_matches(execution['pid'],execution['command'])
        phase = read(residual/'status.json').get('phase') if (residual/'status.json').exists() else 'registered'
        rows = []
        csv_path = LOG/'frozen_residual_v2_selfplay/training_log.csv'
        if csv_path.exists():
            with csv_path.open() as f: rows = list(csv.DictReader(f))
        progress = f" Latest training record: {rows[-1]['step']} updates, {rows[-1]['games_played']} games." if rows else ''
        if (residual/'complete.json').exists():
            finished = read(residual/'complete.json')
            progress += ' Fixed screen scores: '+', '.join(f"{s['step']} updates: {100*s['result']['score']:.4f}%" for s in finished['screens'])+'.'
            if not finished['selected']['confirmation_gate_passed']:
                progress += ' Neither checkpoint passed the screen gate; no confirmation or field matches ran. This recipe is set aside.'
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = ['## Frozen-incumbent residual experiment', '',
            f"Driver phase: **{phase}**; exact registered process live: **{residual_live}**."+progress, '',
            'The original Sweep MLP stays frozen; a separate full-board 256×256 correction learns through standard historical-opponent '
            'self-play. Both branches consume the original986-prefix within the native1010-input interface. The first986-interface '
            'prototype failed at trainer startup; the corrected interface passed75 tests, six exact migrations, matched512-game CUDA '
            'identity and128 training updates with every incumbent weight unchanged. Combined predictions can still regress.', '',
            'Registered:10000 updates, fresh Adam1e-4, TD-lambda.95/BCE, temperature.001, historical probability.2. Fixed16384-game '
            'screens at2000/10000; conditional fresh100000-game confirmation requiring99% lower>50% versus Sweep-v1, then field checks.', '',
            '[Strength plan](logs/exploration_1v1/frozen_residual_v2/experiment_plan.json) · '
            '[Validation audit](logs/exploration_1v1/frozen_residual_v2/validation_audit.json)', '']
    any_live = targeted_live or residual_live
    if (LOG/'boundary_access_v1/build_plan.json').exists():
        boundary = LOG/'boundary_access_v1'
        boundary_execution = read(boundary/'execution.json') if (boundary/'execution.json').exists() else {}
        boundary_live = bool(boundary_execution) and process_matches(boundary_execution['pid'],boundary_execution['command'])
        any_live |= boundary_live
        boundary_phase = read(boundary/'status.json')['phase'] if (boundary/'status.json').exists() else 'validation'
        boundary_progress = f'Driver phase: **{boundary_phase}**; exact registered process live: **{boundary_live}**.'
        boundary_curve = LOG/'boundary_access_v1_selfplay/training_log.csv'
        if boundary_curve.exists():
            with boundary_curve.open() as f: boundary_rows = list(csv.DictReader(f))
            if boundary_rows: boundary_progress += f" Last training record: {boundary_rows[-1]['step']} updates, {boundary_rows[-1]['games_played']} games."
        if (boundary/'complete.json').exists():
            boundary_done = read(boundary/'complete.json')
            boundary_progress += ' Fixed screens: '+', '.join(f"{s['step']}: {100*s['result']['score']:.4f}%" for s in boundary_done['screens'])+'.'
            if not boundary_done['selected']['confirmation_gate_passed']: boundary_progress += ' Neither passed the screen gate; no confirmation or fields ran.'
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = ['## Boundary-access DP experiment', '',boundary_progress,'',
            'An isolated standard-trainer build adds72 directional-minus-relaxed section forecasts for currently accessible empty '
            'Mid/UpDown sections. It reuses existing tables and the per-column tensor cache. The separate V6 layout retains exact '
            'V1/V2 prefixes and rejects incompatible earlier experimental layouts. Registered:10000 standard TD-lambda.95/BCE '
            'updates, Adam1e-5, temperature.001, historical probability.2, original256×3 MLP, zero new input weights. '
            'Fixed16384-game screens at2000/10000, conditional fresh100000-game99% confirmation and field checks.', '',
            'Four native test suites passed. On4096 ordinary states, every V2-prefix value matches the unchanged library exactly; '
            'single/batch generation and canonical swaps match exactly. All72 new features activate somewhere. Six weight-preserving '
            'migrations preserve CPU predictions exactly. The expanded model changes five of512 GPU trajectories through numerical '
            'effects: the original model in the new binary reproduces all legacy records, zeroing feature values has no effect at '
            'initialization, native GPU FP64 predictions match exactly, and the measured FP32 difference is at most1.34e-6. '
            'The failed exact-trajectory gate and explicit numerical recovery are retained. A128-update standard smoke completed3430 '
            'games and learned nonzero new input weights;512 stored replay tensors regenerate exactly.459 validation artifacts '
            'and40 unchanged standard-pipeline/model source files were independently checked.', '',
            '[Feature audit](logs/exploration_1v1/boundary_access_v1/feature_audit.json) · '
            '[Numerical recovery plan](logs/exploration_1v1/boundary_access_v1/validation_recovery_plan.json)', '']
    if (LOG/'boundary_residual_v1/build_plan.json').exists():
        br = LOG/'boundary_residual_v1'
        execution_path = br/('execution.json' if (br/'execution.json').exists() else 'validation_execution.json')
        execution = read(execution_path) if execution_path.exists() else {}
        live = bool(execution) and process_matches(execution['pid'],execution['command'])
        any_live |= live
        phase = read(br/'status.json')['phase'] if (br/'status.json').exists() else ('validated' if (br/'validation.complete.json').exists() else 'build/validation')
        progress = f'Driver phase: **{phase}**; exact registered process live: **{live}**.'
        curve = LOG/'boundary_residual_v1_selfplay/training_log.csv'
        if curve.exists():
            with curve.open() as f: rows = list(csv.DictReader(f))
            if rows: progress += f" Last training record: {rows[-1]['step']} updates, {rows[-1]['games_played']} games."
        if (br/'complete.json').exists():
            result = read(br/'complete.json')
            progress += ' Screens: '+', '.join(f"{r['step']}: {100*r['result']['score']:.4f}%" for r in result['screens'])+'.'
            if not result['selected']['confirmation_gate_passed']: progress += ' No confirmation gate passed.'
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = ['## Dedicated boundary DP correction', '', progress, '',
            'The dense boundary-feature model changed only0/1 of1024 paired rankings through its new inputs at2000/10000 updates, '
            'despite286 pairs having differing feature values. This motivates a distinct learning test: freeze all384513 Sweep parameters '
            'and train a9608-parameter coefficient network using the72 new DP values, phase, parent logit and two column coefficients. '
            'The correction is a dot product with the DP features, so it is exactly zero whenever none apply. GroupG24 inputs are ignored. '
            'The final coefficient layer starts at zero. This isolates DP-driven corrections; usefulness remains unproven.', '',
            'Completed registered training uses the established historical-opponent self-play loop: fresh Adam1e-3,10000 updates, '
            'TD-lambda.95/BCE, temperature.001, pHist.2; fixed2000/10000 screens, conditional fresh100000-game99% confirmation and field checks. '
            'Build, migration, frozen-weight, clone/resume and ordinary-state validation passed before strength training. '
            'The experiment plan is the frozen recipe.', '',
            '[Build plan](logs/exploration_1v1/boundary_residual_v1/build_plan.json)', '']
    if (LOG/'cross_generation_policy_diversity.json').exists():
        diversity = read(LOG/'cross_generation_policy_diversity.json')
        opponents = LOG/'cross_generation_opponents'
        execution = read(opponents/'execution.json') if (opponents/'execution.json').exists() else {}
        live = bool(execution) and process_matches(execution['pid'],execution['command'])
        any_live |= live
        progress = f'Older-opponent characterization process live: **{live}**.'
        if (opponents/'complete.json').exists():
            progress += ' Fixed4096-game Sweep scores: '+', '.join(f"{r['name']}: {100*r['result']['score']:.3f}%" for r in read(opponents/'complete.json')['results'])+'.'
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = ['## Strategy reassessment and broader historical experience', '',progress,'',
            'The dedicated boundary correction now uses the feature but its completed screens show no gain; that recipe is set aside. '
            'An equal-size comparison finds25.42% mean pairwise restricted-ranking disagreement acrossSP2/SP4/SP6/SP8/SP10, '
            'versus17.35% among five lateSP10 checkpoints. Older models may be weaker. Fixed native matches characterize that strength '
            'before any future pool recipe. Diversity itself has not been shown to improve learning.', '',
            '[Strategy reassessment](STRATEGY_REASSESSMENT.md) · [Diversity evidence](logs/exploration_1v1/cross_generation_policy_diversity.json)', '']
    if (LOG/'section_access/analysis.json').exists():
        insert_at = lines.index('## Scope, hardware and agreed working rules')
        lines[insert_at:insert_at] = ['## DP reassessment: section entry and boundary access', '',
            'The native Mid/UpDown columns grow through adjacent cells across the full column. Their section DPs only see '
            'section-local filled cells: an empty section assumes any starting row, and an external filled neighbor can be omitted. '
            'In4096 reused ordinary afterstates,95307 native/DP masks were independently verified. Among78366 currently accessible '
            'section queries,5676 expose extra DP choices and1134 omit a native choice. This describes a forecast approximation; '
            'the playing solver still enforces legal moves.', '',
            'For2259 empty upper sections accessible from one edge, the relaxed any-start DP exceeds a feasible monotone '
            'completion comparator by15.21 raw upper points on average. This is a restricted forecast spread, not gameplay regret. '
            'The single-edge boundary feature subsequently passed native-oracle validation and standard training; its completed screens did not demonstrate a gain.', '',
            '[Section-access audit](logs/exploration_1v1/section_access/analysis.json)', '']
    for prefix,label in RUNS:
        if not (LOG/(prefix+'_selfplay_execution_lock.json')).exists():
            continue
        plan = read(LOG/(prefix+'_selfplay_plan.json'))
        execution = read(LOG/(prefix+'_selfplay_execution_lock.json'))
        pid_path = LOG/(prefix+'_selfplay_train.pid')
        pid = int(pid_path.read_text()) if pid_path.exists() else None
        live = pid is not None and process_matches(pid,execution['command'])
        watching = watcher_live(prefix)
        any_live |= live or watching
        rows = []
        csv_path = LOG/(prefix+'_selfplay_v1/training_log.csv')
        if csv_path.exists():
            with csv_path.open() as f:rows = list(csv.DictReader(f))
        last = max(rows,key=lambda row:int(row['step'])) if rows else None
        done_path = LOG/(prefix+'_cycle.complete.json')
        if done_path.exists():
            status = 'Training and registered evaluations completed; see the results below.'
        elif live:
            status = f'Training process PID {pid} verified live at refresh time.'
        elif watching:
            status = 'Registered experiment driver verified live; this arm is awaiting training, evaluation or joint selection.'
        else:
            status = 'No live process verified in this process namespace. Inspect logs/host processes before inferring completion or restarting.'
        lines += [f'**{label}.** {status}', '']
        if last:
            lines += [f"Latest completed save: **{int(last['step']):,}/{plan['steps']:,} updates**, "
                      f"**{int(last['games_played']):,} games**, reported **{float(last['gps']):.1f} games/sec**. "
                      f"Learning rate `{last['learning_rate']}`; loss `{last['loss']}`. These are progress measurements, not strength results.", '']
        lines += ['Recipe: '+plan['recipe'], '', 'Scope: '+plan.get('scope',''), '',
                  'Planned tests: '+plan.get('evaluation_summary', '16,384 GPU games each for checkpoints 2000 and 10000. Select the higher score; ')+
                  f"a 95% lower bound above 50% triggers 100,000 independent {execution['confirmation_device'].upper()} confirmation games. "
                  'The final 99% lower bound must exceed 50%.', '',
                  f'[Training plan](logs/exploration_1v1/{prefix}_selfplay_plan.json) · '
                  f'[Evaluation protocol](logs/exploration_1v1/{prefix}_evaluation_protocol.json) · '
                  f'[Training CSV](logs/exploration_1v1/{prefix}_selfplay_v1/training_log.csv)', '']
    direct_plan = LOG/'direct_search_plan.json'
    if direct_plan.exists():
        direct = read(direct_plan)
        direct_live = watcher_live('direct_search')
        any_live |= direct_live
        complete = (LOG/'direct_search_cycle.complete.json').exists()
        status = ('Completed; see audited results below.' if complete else
                  'Evaluation process verified live at refresh time.' if direct_live else
                  'Registered; no live evaluation process verified in this namespace.')
        lines += ['## Direct midgame-search experiment', '', '**'+status+'**', '',
                  'Sweep-v1 with one-opponent-turn lookahead at eligible final-roll placements, '
                  '32–124 cells remaining. Search compares the top four native choices plus a '
                  'diverse challenger, choosing the highest reply backup. Both sides use the '
                  'same Sweep-v1 weights; only the candidate side searches. No training.', '',
                  'Fixed 16,384-game CUDA screen; a 95% lower bound above 50% triggers '
                  '100,000 fresh CUDA confirmation games. The independent 99% lower bound '
                  'must exceed 50%. This tests a more expensive playing policy, not new NN weights.', '',
                  '[Direct-search plan](logs/exploration_1v1/direct_search_plan.json)', '']
    trace_plan = LOG/'td_trace_plan.json'
    if trace_plan.exists():
        trace_live = watcher_live('td_trace')
        any_live |= trace_live
        trace_done = LOG/'td_trace_cycle.complete.json'
        status = ('Completed.' if trace_done.exists() else
                  'Diagnostic driver verified live; it waits for the structured strength cycle before using the GPU.' if trace_live else
                  'No live diagnostic driver verified; inspect its log before inferring completion.')
        lines += ['## TD trace diagnostic', '', status, '',
                  'Frozen V4-expanded Sweep-v1 self-play through the standard GPU workers. '
                  'Measure exploratory turns, trace lengths and direct terminal-outcome weights at temperatures '
                  '0.001 and 1e-9, with 512 measured games each after a four-game smoke test. '
                  'No training or historical opponents; this measures the target mechanism, not strength.', '',
                  '[Diagnostic plan](logs/exploration_1v1/td_trace_plan.json)', '']
        if trace_done.exists():
            trace_result = read(trace_done)
            if 'skipped' in trace_result:
                lines += [trace_result['skipped'], '']
            for item in trace_result.get('reports',[]):
                data = item['report']; summary = data['all']
                lines += [f"- [{item['name']}](logs/exploration_1v1/{item['name']}.json): "
                          f"{data['games']} games; exploratory turns {100*summary['exploratory_turn_fraction']:.3f}%; "
                          f"mean weighted backup horizon {summary['mean_weighted_backup_horizon']:.3f}.", '']
    ablation_plan=LOG/'margin_flat_ablation_plan.json'
    if ablation_plan.exists():
        ablation_live=watcher_live('margin_flat_ablation')
        any_live |= ablation_live
        complete=LOG/'margin_flat_ablation_cycle.complete.json'
        status=('Completed; see artifacts and results below.' if complete.exists() else
                'Registered driver verified live; waits for the matched outcome experiment before using the GPU.' if ablation_live else
                'Registered; no live driver verified in this namespace.')
        lines += ['## Distribution-head ablation', '', status, '',
                  'Retains all 811,009 flat-network parameters from distributional update 2,000, removing the 6,160-parameter correction head. No retraining. '
                  'One fixed 4,096-game CUDA screen against Sweep-v1; a 95% lower bound above 50% triggers 100,000 fresh confirmation games, with the same final 99% success gate. '
                  'Skipped if the preceding matched experiment already confirms an improvement.', '',
                  '[Registered ablation plan](logs/exploration_1v1/margin_flat_ablation_plan.json)', '']
    fixed_plan=LOG/'fixed_opponent_gpu_validation_plan.json'
    if fixed_plan.exists():
        fixed_live=watcher_live('fixed_opponent_validation')
        any_live |= fixed_live
        fixed_done=LOG/'fixed_opponent_validation_cycle.complete.json'
        status=('Validation driver completed; see its completion artifact.' if fixed_done.exists() else
                'Validation driver verified live; waits for the earlier experiments before using the GPU.' if fixed_live else
                'Registered; no validation driver verified in this namespace.')
        lines += ['## Fixed-opponent trainer preparation', '', status, '',
                  'An isolated copy of the standard trainer adds an explicit frozen-opponent checkpoint. '
                  'Fourteen config tests and three focused training checks passed. '
                  'GPU checks cover native gameplay identity, a short MC-control training run, historical-seat exclusion, fixed-model loading and full checkpoint/replay resume. '
                  'These checks establish implementation compatibility; the full training experiment is reported above.', '',
                  '[Validation plan](logs/exploration_1v1/fixed_opponent_gpu_validation_plan.json)', '']
    counterfactual_plan=LOG/'counterfactual_validation_plan.json'
    if counterfactual_plan.exists():
        counterfactual_live=watcher_live('counterfactual_validation')
        any_live |= counterfactual_live
        counterfactual_done=LOG/'counterfactual_validation_cycle.complete.json'
        status=('GPU integration validation completed.' if counterfactual_done.exists() else
                'Driver verified live; it waits for the fixed-opponent strength cycle before GPU validation.' if counterfactual_live else
                'Registered; no validation driver verified in this namespace. Inspect its log before restarting.')
        lines += ['## Counterfactual-start trainer preparation', '', status, '',
                  'Separate source/build adds at most one legal near-greedy learner placement intervention, '
                  'then trains on the resulting afterstate and greedy suffix using corrected real outcomes. '
                  'Earlier samples are discarded; optional root copies set loss weight. '
                  'Sixteen config tests and 48 self-play tests passed, including legality and independent target-mean checks. '
                  'Registered GPU checks cover initial gameplay identity, short training, full replay accounting and resume. '
                  'These are compatibility checks; the full training experiment is reported above.', '',
                  '[Validation plan](logs/exploration_1v1/counterfactual_validation_plan.json)', '']
    if (LOG/'broad_pairs_validation_plan.json').exists():
        live=watcher_live('broad_pairs_validation');any_live |= live
        done=LOG/'broad_pairs_validation_cycle.complete.json'
        skipped=LOG/'broad_pairs_validation.skipped.json'
        status=('Implementation validation completed; full experiment described below.' if done.exists() and (LOG/'broad_pairs_experiment_plan.json').exists() else
                'Implementation validation completed; no full broad-data experiment registered.' if done.exists() else
                'Skipped because V5 confirmed an improvement.' if skipped.exists() else
                'Validation driver verified live; GPU work waits for the complete V5 strength cycle.' if live else
                'Registered; no validation driver verified here. Inspect its log before restarting.')
        lines += ['## Broader paired-data preparation', '', status, '',
            'An isolated collector records GPU greedy play and a seeded legal-action tape. '
            'Tape replay verifies source reachability without repeating NN gameplay inference. '
            'Two native tests cover 32 complete games, cache order, invalid encodings and illegal moves. '
            'GPU validation checks capture identity, paired continuations and a two-update fitter that anchors root means to Sweep-v1 while fitting outcome differences. '
            'A synthetic common-label-shift check tests that noisy root means cannot drive the comparative update. '
            'These are implementation checks, not strength evidence.', '',
            '[Validation plan](logs/exploration_1v1/broad_pairs_validation_plan.json)', '']
    if (LOG/'broad_pairs_experiment_plan.json').exists():
        live = watcher_live('broad_pairs'); any_live |= live
        progress = read(LOG/'broad_pairs_status.json') if (LOG/'broad_pairs_status.json').exists() else {}
        state = ('Completed; see audited gameplay results.' if (LOG/'broad_pairs_cycle.complete.json').exists() else
                 'Driver verified live.' if live else 'No live driver verified in this process namespace; inspect host processes and logs.')
        lines += ['## Broad paired midgame learning', '', state+' Phase: **'+progress.get('phase','registered')+'**.', '',
            'Fresh game-disjoint splits: 16,384 training roots with two actions and eight paired continuations/action; '
            '1,024 validation roots with 64 continuations/action. Four remaining-game bands receive equal counts. '
            'Only action-relative outcome estimates train comparative values; root means and ordinary-position predictions stay anchored to Sweep-v1. '
            'This custom midgame fit changes breadth, sampling and the mean anchor together; it is not an isolated ablation.', '',
            'Fixed 10,000 updates, screens at 2,000 and 10,000 using 16,384 fresh games each. '
            'Selected 95% lower bound above 50% triggers one independent 100,000-game confirmation; final 99% lower bound must exceed 50%. '
            'A primary pass triggers SP10-500k and Sweep-v2 field checks. Gameplay and fitting use CUDA; small CPU numerical references remain.', '',
            '[Experiment plan](logs/exploration_1v1/broad_pairs_experiment_plan.json) · '
            '[Progress](logs/exploration_1v1/broad_pairs_status.json) · '
            '[Driver log](logs/exploration_1v1/broad_pairs_cycle.log)', '']
        selected_path = LOG/'broad_pairs_selected_candidate.json'
        if selected_path.exists():
            selected = read(selected_path)
            score = selected['result']['score']*100
            interval = selected['result']['ci99']
            lines += [f"Selected checkpoint: **{selected['step']:,} updates**, screen score **{score:.4f}%**, "
                f"99% interval **[{interval[0]*100:.4f},{interval[1]*100:.4f}]%**. "+
                ('The fixed promotion gate passed; independent confirmation determines whether the improvement is established.'
                 if selected['confirmation_gate_passed'] else 'The fixed promotion gate did not pass.'), '',
                '[Evaluation recovery](logs/exploration_1v1/broad_pairs_evaluation_recovery_plan.json) · '
                '[Recovery log](logs/exploration_1v1/broad_pairs_evaluation_recovery.log)', '']
        confirmation_path = LOG/'broad_pairs_confirmation.analysis.json'
        if confirmation_path.exists():
            result = read(confirmation_path)
            verdict = ('Primary confirmation passed.' if result['ci99'][0] > .5 else
                       'The positive screen did not reproduce; no improvement demonstrated.')
            lines += [f"**Independent confirmation: {result['score']*100:.4f}% in {result['games']:,} games**, "
                f"99% interval **[{result['ci99'][0]*100:.4f},{result['ci99'][1]*100:.4f}]%**. "+verdict, '']
    if (LOG/'midgame_policy_experiment_plan.json').exists():
        live = watcher_live('midgame_policy'); any_live |= live
        progress_path = LOG/'midgame_policy_status.json'
        progress = read(progress_path) if progress_path.exists() else {}
        state = ('Completed; see audited results below.' if (LOG/'midgame_policy_cycle.complete.json').exists() else
                 'Driver verified live.' if live else 'No live driver verified here; inspect host processes and logs.')
        lines += ['## Direct paired-policy learning', '', state+' Phase: **'+progress.get('phase','registered')+'**.', '',
            'Uses the frozen broad corpus of 16,384 paired training roots. Optimize expected paired outcome through a soft action policy '
            'with a KL penalty toward Sweep-v1, while preserving root means and ordinary position values. '
            'Temperature 0.01, KL weight 0.005, root-mean weight 2.5 and ordinary-preservation weight 10. '
            'No new DP features; this is the custom midgame fitter. Reused validation labels are development diagnostics.', '',
            'Fresh Adam at 1e-5 for 10,000 updates; fixed 16,384-game screens at updates 2,000 and 10,000. '
            'Select the higher score, earlier update on ties; selected 95% lower bound above 50% triggers one fresh 100,000-game '
            'confirmation requiring a final 99% lower bound above 50%. A primary pass triggers both registered field checks.', '',
            '[Experiment plan](logs/exploration_1v1/midgame_policy_experiment_plan.json) · '
            '[Driver log](logs/exploration_1v1/midgame_policy_cycle.log)', '']
        selected_path = LOG/'midgame_policy_selected_candidate.json'
        if selected_path.exists():
            selected = read(selected_path)
            lines += [f"Selected checkpoint: **{selected['step']:,} updates**, screen score "
                f"**{selected['result']['score']*100:.4f}%**. "+
                ('The promotion gate passed; the independent confirmation is decisive.' if selected['confirmation_gate_passed']
                 else 'The promotion gate did not pass.'), '']
        confirmation_path = LOG/'midgame_policy_confirmation.analysis.json'
        if confirmation_path.exists():
            result = read(confirmation_path)
            lines += [f"**Independent confirmation: {result['score']*100:.4f}% in {result['games']:,} games**, "
                f"99% interval **[{result['ci99'][0]*100:.4f},{result['ci99'][1]*100:.4f}]%**. "+
                ('Primary confirmation passed.' if result['ci99'][0] > .5 else 'No improvement demonstrated.'), '']
    if (LOG/'paired_match_validation_plan.json').exists():
        live = watcher_live('paired_match_validation'); any_live |= live
        done = LOG/'paired_match_validation.complete.json'
        skipped = LOG/'paired_match_gpu_validation.skipped.json'
        cpu_done = LOG/'paired_match_cpu_validation.complete.json'
        status = ('Implementation and variance benchmarks completed.' if done.exists() else
                  'GPU work skipped because the active model passed primary confirmation.' if skipped.exists() else
                  'GPU identity/variance benchmark driver verified live.' if live and (LOG/'paired_match_gpu_identity_0.command.json').exists() else
                  'CPU checks passed; driver waits for the active strength cycle before GPU checks/benchmarks.' if live and cpu_done.exists() else
                  'Validation driver verified live.' if live else 'No live validation driver verified here; inspect host processes and logs.')
        lines += ['## Duplicate-seed evaluation prototype', '', status, '',
            'Each seed is played in both candidate seats. Confidence intervals use the average per seed pair; '
            'the games within a pair are dependent. Optional logical-turn dice alignment is a separately labeled coupling mode. '
            'The active strength tests keep their original evaluator and fixed seeds.', '',
            'CPU checks compare 64 native games, verify exact complementary outcomes in both modes, and reject malformed '
            'pair seeds and incorrectly calculated intervals. Deferred GPU checks test identity and variance on the already-null broad-value checkpoint. '
            'These fixtures and benchmarks cannot promote a model.', '',
            '[Validation plan](logs/exploration_1v1/paired_match_validation_plan.json) · '
            '[Driver log](logs/exploration_1v1/paired_match_validation.log)', '']
        if done.exists():
            for result in read(done)['benchmarks']:
                ratio = result['estimated_variance_reduction_factor']
                reduction = f'{ratio:.2f}×' if ratio is not None else 'undefined (zero empirical pair variance)'
                lines += [f"Turn coupling `{result['turn_coupling']}`: {result['independent_pairs']:,} pairs, "
                    f"estimated variance reduction **{reduction}** relative to independent seat draws at the same game count. "
                    f"Throughput **{result['games']/result['elapsed_seconds']:.1f} games/sec**. Descriptive benchmark only.", '']
    lines += ['## Completed full-game results', '',
        'All rows link to audited result artifacts; raw match JSON and per-game CSV files sit alongside them. '
        'Intervals are two-sided 99% intervals. Screening intervals are descriptive after candidate selection; '
        'a favorable screen alone is not an independent success.', '',
        '| Experiment / checkpoint | Opponent | Games | Score | 99% interval |',
        '| --- | --- | ---: | ---: | --- |']
    for stem,label,d in completed:
        opponents = {BASELINE:'Sweep-v1',
            'checkpoints/mlp-256/selfplay10/checkpoint_step_200000':'SP10-200k',
            'checkpoints/mlp-256/selfplay10/checkpoint_step_500000':'SP10-500k',
            'checkpoints/endgame_pilot/sweep_v2_s3/shell_155':'Sweep-v2s3'}
        opponent = ', '.join(opponents.get(p,p) for p in d.get('b',[]))
        lines.append(f"| [{label}](logs/exploration_1v1/{stem}.analysis.json) | {opponent} | {d['games']:,} | "
                     f"{100*d['score']:.4f}% | {100*d['ci99'][0]:.4f}–{100*d['ci99'][1]:.4f}% |")
    lines += ['', '## What we learned and changed', '',
        '- **Averaging:** the gain over SP10-200k did not establish that averaging beats its stronger Sweep-v1 ingredient. Output ensembles and logit scaling also showed no improvement.',
        '- **Historical targets:** an offline controlled pilot compared ordinary TD targets with terminal targets on historical-opponent games. It found no demonstrated gain; it was not a full online target-method comparison.',
        '- **Midgame search and training:** built reachable-action branch rollouts with full NN/expectimax continuations, independent confirmation and chance-noise correction. One alternative move was independently confirmed to improve its local win probability by about 2.92 percentage points under frozen continuation policies. That does not imply a whole-policy gain.',
        '- **Larger midgame cycle:** collected 655,232 training and 163,840 validation continuations. Chance correction reduced comparison variance about 11-fold. The selected model scored 50.1541% in 32,768 full games: no demonstrated strength gain.',
        '- **Rollout teacher recheck:** selecting an apparent winner from 32 corrected rollouts/action and judging it on separate trials lost 0.3111 percentage points of local win probability on 2,048 saved roots (family-adjusted 99% interval −0.4711 to −0.1510 pp). The smaller split also showed a loss. A conservative switching rule showed no gain. This retrospective diagnostic explains why cheap rollout winners are not automatically stronger teaching signals; it is not a full-game strength estimate. [Cross-fitted results](logs/exploration_1v1/midgame_teacher_crossfit.json).',
        '- **Terminal outcome experiments:** the distributional head regressed strongly (39.70% and 39.25% versus Sweep-v1); ordinary terminal win/loss MC also regressed (47.12% and 48.64%). Removing the distribution head from its trained backbone worsened the score to 33.62%. Reduced training loss did not establish better decisions. Fixed-opponent training now tests a different learning setup through the standard pipeline.',
        '- **GPU pipeline:** moved large continuation workloads to batched CUDA inference. On the measured branch workload it was about 1.57 times faster end to end than CPU. Investigated near-tied numerical decisions, introduced precise arbitration, and retained failed attempts and reference checks.',
        '- **V3 DP risk:** appended 198 uncertainty/threshold descriptors, plus the pre-existing 24 V2 features when widening from Sweep-v1 V1. Standard self-play completed 10,000 updates without a demonstrated strength gain. The combined change does not isolate the 198 features alone.',
        '- **Capacity:** many original ReLU units were inactive on sampled states. Added 128 active units per layer using function-preserving initialization, with matched historical policies. The added units learned and affected predictions, but strength screens remained inconclusive.',
        '- **Chance-corrected returns:** implemented opt-in MC-control targets in the standard trainer, preserving finite targets outside [0,1] with sigmoid MSE. Correctness tests passed; 10,000-update gameplay screens showed no gain. Existing training modes retain their behavior.',
        '- **Learning-rate correction:** earlier feature/capacity runs used 0.00001 versus SP10’s original starting 0.00045. Repeating the capacity recipe at the higher rate regressed at both checkpoints (48.54% and 48.60%). This does not isolate the cause of the overall plateau.',
        '- **V4 integrated payoff:** added 132 descriptors for expected duel payoff, variance, crush chances and unclipped raw means. Fourteen synthetic million-sample checks passed. Across 16,384 saved boards the V3 prefix and checked batch/swap behavior matched exactly; the new calculations matched direct DP/exact-CDF reference within 1.583e-7.',
        '- **Remaining DP limitations:** score distributions are approximate; actual scores are discrete and bounded, clean eligibility correlates with raw score, and separately optimized DP clean probabilities need not describe the same policy as raw-score moments. A read-only turn-allocation probe found roughly 3 raw points per column at the median under a relaxed allocation objective. These remain leads, not demonstrated improvements.', '',
        '## Platform review and deferred work', '',
        'The local inference setup was traced to Sweep-v1 for 1v1 and soup5 for 2v2 at the recorded inspection time. '
        'Docker staging held older weights; that observation did not establish which remote image was running. '
        'Fallback placements and real-versus-distilled DP endpoints can also affect apparent mistakes. '
        'The initial review identified historical bootstrap semantics, flawed interpretations of some 2v2 search/regret measurements, '
        'and mixed-teammate training as additional leads. These findings, their scope, and proposals are preserved in the full review below. '
        'No remote deployment or 2v2 improvement is claimed.', '',
        '## Evidence, reproduction and maintenance', '',
        '- Canonical report: this file. Detailed chronological notes: [exploration_1v1_results.md](exploration_1v1_results.md). Initial inspection: [performance_review_2026-09-05.md](performance_review_2026-09-05.md).',
        '- Models: `checkpoints/exploration_1v1/`. Plans, commands, seeds, hashes, raw game records, audits and archived failed attempts: `logs/exploration_1v1/`. Experiment configs: `config/exploration/`.',
        '- Isolated builds preserve earlier evaluator artifacts: `build-dp-risk/`, `build-chance-return/`, `build-dp-duel/`. Experimental feature flags default off. Frozen artifacts must not be rebuilt or changed during a registered experiment.',
        '- Regenerate with `python3 tools/update_exploration_report.py`. Use `--watch` to refresh while the current registered process is live. Host process verification may require running outside the restricted process namespace.',
        '- **Ongoing instruction:** update the journal and this report after each experiment registration, saved milestone, result, failure, or change in interpretation. Add future run/result entries to the updater when registering them. The user requested that this report remain up to date.', '',
        '## Complete chronological journal', '',
        'The following entries are the historical record. Statements such as “running”, “pending” or “next” describe the stage at which they were written; use the current status and completed-results table above for present state.', '',
        nested_markdown((ROOT/'exploration_1v1_results.md').read_text()), '',
        '## Complete initial repository/platform review', '',
        'This review records the initial inspection and proposed priorities. Later experiments and user instructions above supersede its original execution order.', '',
        nested_markdown((ROOT/'performance_review_2026-09-05.md').read_text())]
    text = '\n'.join(lines)+'\n'
    temporary = REPORT.with_suffix(f'.md.{os.getpid()}.tmp')
    temporary.write_text(text)
    temporary.replace(REPORT)
    return any_live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true')
    args = parser.parse_args()
    while True:
        live = render()
        print('Updated',REPORT,'; registered process live:',live,flush=True)
        if not args.watch or not live:
            break
        time.sleep(60)

if __name__ == '__main__':
    main()
