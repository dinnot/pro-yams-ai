# Pro Yams AI exploration report

Last refreshed: **2026-09-06 08:06:20 UTC**.

This is the maintained, consolidated report for our repository review and 1v1 improvement work. The current status and results table below supersede interim status statements in the chronological notes. The complete journal and initial review are included later in this file.

**Exploration stopped at the user’s request.** No experiment processes remain. All completed results and artifacts are retained. No improvement over Sweep-v1 was confirmed and no candidate was deployed.

## Current conclusion

**No independently confirmed improvement over Sweep-v1 yet.**

The checkpoint soup beat the original SP10-200k reference in 100,000 independent games (51.663%, 99% CI 51.256–52.070%), but did not demonstrate an advantage over Sweep-v1. The user therefore moved the improvement target to Sweep-v1. No exploratory candidate has been deployed.

## Original feature-use clarification

The earlier inactivity finding concerned internal neurons. A direct audit of65536 ordinary states found variation and nonzero local logit sensitivity for every original986 input. Sampled inactive neuron counts were185/104/172. Original DP groups generally influence candidate rankings; upperP100 and phase inputs were comparatively weak. Zero/mean substitutions can create inconsistent tensors and do not prove safe feature removal or training benefit. Recomputed predictions match10238 saved native values to1.20e-7.

[Feature audit](logs/exploration_1v1/original_feature_use/result.json) · [Verification](logs/exploration_1v1/original_feature_use/verification.json)

## Coupled-race investigation (completed without a demonstrated gain)

The broad paired-value and direct-policy recipes both failed fresh 100,000-game confirmation. The coupled two-player Small Sum / Large Sum DP lead was investigated after those failures; its follow-up results are recorded below.

A corrected exact restricted Free-column probe finds unilateral best-response gains of **8.06 / 27.32 column points** before the coefficient, for first/second movers against a policy maximizing its own projected utility. The gap disappears when opponent-imposed thresholds are removed. Native scoring, mutual destruction and terminal payoff checks are included. This comparator is not Sweep-v1, and the synthetic four-cell fixture does not measure whole-game strength.

The first prototype omitted partner-cell erasure after scratches and is explicitly invalidated; only corrected v2 results are used. Existing V2 poison flags already describe immediate threats. Any new feature must contribute evolving joint-race information.

[Corrected probe analysis](logs/exploration_1v1/middle_duel_race_probe_v2/analysis.json) · [Frozen evidence](logs/exploration_1v1/middle_duel_race_probe_v2/archive.json)

Native-Sweep follow-up completed with CUDA inference and the unchanged native move solver. The all-max fixture saturates every value at 1.0 and its large errors are not useful ordinary-game evidence. Mirroring score rows from an actual completed game removes saturation. Exact first-mover win-score best responses improve by **1.248 / 1.782 percentage points** in the Free/Turbo clean-bonus fixtures. These are still synthetic restricted endings, not full-game gains. The next question is whether joint-race information improves actual middle-game choices with competing columns. No new feature training has been launched from these diagnostics.

[Native policy audit](logs/exploration_1v1/middle_duel_native_audit.json) · [Native policy frozen evidence](logs/exploration_1v1/middle_duel_native_archive.json)

The four joint-race descriptors were checked against paired rollout residuals in the existing broad corpus. All eight family-wise 99% association intervals include zero; feature differences appear at 1,045/16,384 training roots and 74/1,024 development roots. No policy was fitted. These reused final-roll decisions do not establish feature utility.

[Middle-game association diagnostic](logs/exploration_1v1/midgame_middle_race/analysis.json)

## Targeted coupled-race continuation test

Completed; audited local result below.

Frozen selection: **147 roots** from 609 previously unlabelled captured source games. Mean joint-race forecast improves by at least 100 weighted points while recorded NN disadvantage is at most 0.005. Each root has native and one alternative action, with 256 paired CUDA continuations per action, seed 4100000000. Primary inference concerns only the fixed selected root set; this cannot promote a playing model.

[Frozen selection plan](logs/exploration_1v1/midgame_middle_race_targeted/plan.json) · [Driver log](logs/exploration_1v1/midgame_middle_race_targeted/driver.log)

Mean adjusted local gain **-0.1890 pp**, conditional 99% interval **[-0.4142,+0.0361] pp**. The conditional interval covers rollout uncertainty on the selected finite root set; broader transfer remains unproven.

## Spare-opportunity follow-up

Optional extra opportunities materially change the restricted race: with clean bonuses, the Free-column first-mover margin is −5.96 / +6.29 / +7.83 points with zero/one/two spares each. Zero-spare identity, optional-chance monotonicity, player/budget/bonus symmetry, no-opponent controls and 96 ordered-dice pass fixtures passed. However, one/two spares change the mean-forecast direction on only 0/1 of the 147 targeted pairs. All 16 reused-data association intervals include zero. The direct coupled-race correction is set aside; no feature model was trained.

[Spare-opportunity analysis](logs/exploration_1v1/midgame_middle_race_spare/analysis.json) · [Frozen evidence](logs/exploration_1v1/midgame_middle_race_spare/archive.json)

## Frozen-incumbent residual experiment

Driver phase: **complete**; exact registered process live: **False**. Latest training record: 10000 updates, 244100 games. Fixed screen scores: 2000 updates: 49.2767%, 10000 updates: 49.2889%. Neither checkpoint passed the screen gate; no confirmation or field matches ran. This recipe is set aside.

The original Sweep MLP stays frozen; a separate full-board 256×256 correction learns through standard historical-opponent self-play. Both branches consume the original986-prefix within the native1010-input interface. The first986-interface prototype failed at trainer startup; the corrected interface passed75 tests, six exact migrations, matched512-game CUDA identity and128 training updates with every incumbent weight unchanged. Combined predictions can still regress.

Registered:10000 updates, fresh Adam1e-4, TD-lambda.95/BCE, temperature.001, historical probability.2. Fixed16384-game screens at2000/10000; conditional fresh100000-game confirmation requiring99% lower>50% versus Sweep-v1, then field checks.

[Strength plan](logs/exploration_1v1/frozen_residual_v2/experiment_plan.json) · [Validation audit](logs/exploration_1v1/frozen_residual_v2/validation_audit.json)

## Boundary-access DP experiment

Driver phase: **complete**; exact registered process live: **False**. Last training record: 10000 updates, 244533 games. Fixed screens: 2000: 49.9359%, 10000: 49.6277%. Neither passed the screen gate; no confirmation or fields ran.

An isolated standard-trainer build adds72 directional-minus-relaxed section forecasts for currently accessible empty Mid/UpDown sections. It reuses existing tables and the per-column tensor cache. The separate V6 layout retains exact V1/V2 prefixes and rejects incompatible earlier experimental layouts. Registered:10000 standard TD-lambda.95/BCE updates, Adam1e-5, temperature.001, historical probability.2, original256×3 MLP, zero new input weights. Fixed16384-game screens at2000/10000, conditional fresh100000-game99% confirmation and field checks.

Four native test suites passed. On4096 ordinary states, every V2-prefix value matches the unchanged library exactly; single/batch generation and canonical swaps match exactly. All72 new features activate somewhere. Six weight-preserving migrations preserve CPU predictions exactly. The expanded model changes five of512 GPU trajectories through numerical effects: the original model in the new binary reproduces all legacy records, zeroing feature values has no effect at initialization, native GPU FP64 predictions match exactly, and the measured FP32 difference is at most1.34e-6. The failed exact-trajectory gate and explicit numerical recovery are retained. A128-update standard smoke completed3430 games and learned nonzero new input weights;512 stored replay tensors regenerate exactly.459 validation artifacts and40 unchanged standard-pipeline/model source files were independently checked.

[Feature audit](logs/exploration_1v1/boundary_access_v1/feature_audit.json) · [Numerical recovery plan](logs/exploration_1v1/boundary_access_v1/validation_recovery_plan.json)

## Dedicated boundary DP correction

Driver phase: **complete**; exact registered process live: **False**. Last training record: 10000 updates, 244537 games. Screens: 2000: 49.8749%, 10000: 49.9023%. No confirmation gate passed.

The dense boundary-feature model changed only0/1 of1024 paired rankings through its new inputs at2000/10000 updates, despite286 pairs having differing feature values. This motivates a distinct learning test: freeze all384513 Sweep parameters and train a9608-parameter coefficient network using the72 new DP values, phase, parent logit and two column coefficients. The correction is a dot product with the DP features, so it is exactly zero whenever none apply. GroupG24 inputs are ignored. The final coefficient layer starts at zero. This isolates DP-driven corrections; usefulness remains unproven.

Completed registered training uses the established historical-opponent self-play loop: fresh Adam1e-3,10000 updates, TD-lambda.95/BCE, temperature.001, pHist.2; fixed2000/10000 screens, conditional fresh100000-game99% confirmation and field checks. Build, migration, frozen-weight, clone/resume and ordinary-state validation passed before strength training. The experiment plan is the frozen recipe.

[Build plan](logs/exploration_1v1/boundary_residual_v1/build_plan.json)

## Strategy reassessment and broader historical experience

Older-opponent characterization process live: **False**. Fixed4096-game Sweep scores: sp2: 59.851%, sp4: 57.642%, sp6: 58.386%, sp8: 57.922%.

The dedicated boundary correction now uses the feature but its completed screens show no gain; that recipe is set aside. An equal-size comparison finds25.42% mean pairwise restricted-ranking disagreement acrossSP2/SP4/SP6/SP8/SP10, versus17.35% among five lateSP10 checkpoints. Older models may be weaker. Fixed native matches characterize that strength before any future pool recipe. Diversity itself has not been shown to improve learning.

[Strategy reassessment](STRATEGY_REASSESSMENT.md) · [Diversity evidence](logs/exploration_1v1/cross_generation_policy_diversity.json)

## DP reassessment: section entry and boundary access

The native Mid/UpDown columns grow through adjacent cells across the full column. Their section DPs only see section-local filled cells: an empty section assumes any starting row, and an external filled neighbor can be omitted. In4096 reused ordinary afterstates,95307 native/DP masks were independently verified. Among78366 currently accessible section queries,5676 expose extra DP choices and1134 omit a native choice. This describes a forecast approximation; the playing solver still enforces legal moves.

For2259 empty upper sections accessible from one edge, the relaxed any-start DP exceeds a feasible monotone completion comparator by15.21 raw upper points on average. This is a restricted forecast spread, not gameplay regret. The single-edge boundary feature subsequently passed native-oracle validation and standard training; its completed screens did not demonstrate a gain.

[Section-access audit](logs/exploration_1v1/section_access/analysis.json)

## Scope, hardware and agreed working rules

- Focus on 1v1 for faster iteration; 2v2 remains an identified follow-up, with no new 2v2 strength experiment in this exploration.
- Local hardware: RTX 5080 with 16 GB VRAM and AMD Ryzen 9900X. Neural inference in current self-play and screening uses CUDA; dice DP and orchestration run on CPU.
- DP-feature experiments use the established self-play trainer and historical opponents. Custom rollout/fitting code is permitted for the midgame work. The early custom DP trainer was retired before the standard feature experiments.
- Benchmark: frozen Sweep-v1 (`checkpoints/endgame_pilot/sweep_v1/shell_155`). Score means wins plus half draws, divided by games.
- Reference terminology correction: `policy_match_1v1 --verify-reference` compares pooled versus single-game inference and replay on the same selected device. Some chronological notes incorrectly call these CPU/GPU checks. Separately run `--device cpu` matches are the CPU controls; branch-rollout tools have their own explicit reference-device settings.
- Success requires a fresh fixed confirmation sample and a two-sided 99% score interval entirely above 50%. Selection screens, local action improvements and lower losses do not establish success.
- **Training-seed correction:** before the seeded V4 build, the standard trainer ignored CLI `--seed`; earlier journal/plan training seeds record ineffective command arguments. The validated fix routes an optional seed to Torch initialization, initial/recycled games, replay and opponent sampling, and preserves it in saved configs. Partial resume YAML now retains omitted settings. Asynchronous scheduling and non-persisted live RNG/game states still prevent bitwise reproducible training/resume. Standalone gameplay evaluation seeds were already effective; independent evaluation samples remain valid. See [original audit](logs/exploration_1v1/standard_training_seed_audit.json) and [validation](logs/exploration_1v1/seeded_v4_validation.json).
- Current branch: `explore/midgame-policy-improvement`. The prior branch was merged into main at `ec589e9`; exploration edits remain uncommitted. Live serving weights and processes have not been changed.

## Training cycles

**Integrated crush-payoff DP features (V4).** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **244,501 games**, reported **182.0 games/sec**. Learning rate `1e-05`; loss `0.482599`. These are progress measurements, not strength results.

Recipe: Standard TD(lambda)0.95/BCE; same fresh384-wide Sweep-v1 expansion approach as capacity experiment; V4 adds132 integrated DP duel descriptors; fresh Adam1e-5; temperature0.001; historical probability0.2;1M replay;batch8192;0.041 updates/game.

Scope: Test integrated nonlinear crush-payoff moments and probabilities under independent moment-matched lognormal scores. Clean-score correlation, score bounds/discreteness and cross-column covariance are approximated. No custom feature-training pipeline.

Planned tests: 16,384 GPU games each for checkpoints 2000 and 10000. Select the higher score; a 95% lower bound above 50% triggers 100,000 independent CPU confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/dp_duel_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/dp_duel_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/dp_duel_selfplay_v1/training_log.csv)

**Auxiliary terminal column supervision.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **244,119 games**, reported **163.2 games/sec**. Learning rate `1e-05`; loss `0.489192`. These are progress measurements, not strength results.

Recipe: Same initial V4 384-wide expansion, fresh Adam1e-5, TDlambda0.95/BCE, temperature0.001, history0.2,1M replay,batch8192,0.041updates/game; add0.25*mean six-column auxiliary MSE.

Scope: Tests richer real-outcome supervision through a training-only shared-trunk head; no inference graph expansion. Combined logged loss is not comparable to prior BCE-only logs.

Planned tests: 16,384 GPU games each for checkpoints 2000 and 10000. Select the higher score; a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/aux_duel_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/aux_duel_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/aux_duel_selfplay_v1/training_log.csv)

**Shared column/duel residual architecture.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **244,041 games**, reported **155.2 games/sec**. Learning rate `1e-05`; loss `0.484956`. These are progress measurements, not strength results.

Recipe: Same initial384-wide V4 Sweep-v1 expansion plus45889-parameter shared column/duel residual, zero initial correction; all parameters trainable. Standard TDlambda0.95/BCE, fresh Adam1e-5, temperature0.001, history0.2,1M replay,batch8192,0.041updates/game; auxiliary weight0.

Scope: Tests a shared player-column and duel architecture using existing V4 features, with ordered global mixing. Preserves parent function at initialization; no new DP features, custom trainer, or auxiliary targets. Playing-time inference includes the residual branch.

Planned tests: 16,384 GPU games each for checkpoints 2000 and 10000. Select the higher score; a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/column_residual_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/column_residual_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/column_residual_selfplay_v1/training_log.csv)

**Nearly greedy self-play with longer TD traces.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **244,497 games**, reported **161.6 games/sec**. Learning rate `1e-05`; loss `0.481665`. These are progress measurements, not strength results.

Recipe: Standard TD(lambda) 0.95/BCE; original 384-wide V4-expanded Sweep-v1 parent; fresh Adam 1e-5; temperature 1e-9; historical probability 0.2; 1M replay; batch 8192; 0.041 updates/game; 24 workers, 3 coordinators, 2048 game slots. Seed 3290000000 reaches training RNG streams through the validated seed fix.

Scope: Tests nearly greedy behavior and resulting longer TD traces together. This is not a causal isolation of trace cutting. Different effective RNG streams and asynchronous scheduling prevent a paired comparison with prior runs. No new architecture, features, auxiliary loss or custom trainer. Evaluate absolute strength against frozen Sweep-v1.

Planned tests: 16,384 GPU games each for checkpoints 2000 and 10000. Select the higher score; a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/long_trace_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/long_trace_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/long_trace_selfplay_v1/training_log.csv)

**DP-conditioned terminal margin distribution.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **244,087 games**, reported **172.8 games/sec**. Learning rate `1e-05`; loss `1.98895`. These are progress measurements, not strength results.

Recipe: Standard margin_mc/margin_ce; V4 384-wide expanded Sweep-v1 playing parent; fresh Adam 1e-5; temperature 0.001; historical probability 0.2; 1M replay; batch 8192; 0.041 updates/game; 24 workers, 3 coordinators, 2048 game slots.

Scope: Matched recipe, initial playing function and initial historical policies; distinct effective training RNG seeds and asynchronous trajectories. Tests the combined distributional head/DP prior/margin labels. A difference cannot isolate those components. Fixed runs are exploratory, with no multi-seed training replication.

Planned tests: 16,384 GPU games per checkpoint per arm. Joint selection across all four screens; a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/margin_distribution_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/margin_distribution_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/margin_distribution_selfplay_v1/training_log.csv)

**Matched terminal win/loss MC control.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **244,337 games**, reported **182.7 games/sec**. Learning rate `1e-05`; loss `0.48501`. These are progress measurements, not strength results.

Recipe: Standard mc/bce; V4 384-wide expanded Sweep-v1 playing parent; fresh Adam 1e-5; temperature 0.001; historical probability 0.2; 1M replay; batch 8192; 0.041 updates/game; 24 workers, 3 coordinators, 2048 game slots.

Scope: Matched recipe, initial playing function and initial historical policies; distinct effective training RNG seeds and asynchronous trajectories. Tests the combined distributional head/DP prior/margin labels. A difference cannot isolate those components. Fixed runs are exploratory, with no multi-seed training replication.

Planned tests: 16,384 GPU games per checkpoint per arm. Joint selection across all four screens; a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/outcome_mc_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/outcome_mc_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/outcome_mc_selfplay_v1/training_log.csv)

**Greedy best-response training against frozen Sweep-v1.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **439,569 games**, reported **190.2 games/sec**. Learning rate `1e-05`; loss `0.0141467`. These are progress measurements, not strength results.

Recipe: Standard greedy MC-control/sigmoid MSE; V4 expanded Sweep-v1 parent; fixed Sweep-v1 opponent; fresh Adam 1e-5; 1M replay; batch 8192; 0.02277777777777778 updates/game; 24 workers, 3 coordinators, 2048 game slots.

Scope: One combined practical recipe, not an isolated causal test of the fixed opponent: greedy chance-corrected returns also differ from the recent ordinary MC control. No training-seed replication. Fixed-opponent wins can specialize; conditional crossplay screens check for obvious regressions.

Planned tests: 16,384 CUDA games per checkpoint; select the higher score; a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/fixed_opponent_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/fixed_opponent_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/fixed_opponent_selfplay_v1/training_log.csv)

**Online outcome supervision of alternative placements.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **439,434 games**, reported **192.6 games/sec**. Learning rate `1e-05`; loss `0.0132687`. These are progress measurements, not strength results.

Recipe: Standard MC-control/sigmoid MSE; V4 expanded Sweep-v1 parent; fixed Sweep-v1 opponent; fresh Adam 1e-5; 1M replay; batch 8192; 0.02277777777777778 updates/game; 24 workers, 3 coordinators, 2048 game slots. Intervention attempts in 50% of games, maximum NN value gap 0.01, 20 total copies of the intervention root.

Scope: Same parent, fixed opponent, optimizer, update/game ratio and update budget as the preceding fixed-opponent run, with a distinct effective training seed. Tests the combined intervention/suffix/root-weighting scheme, including its changed replay phase composition. No training-seed replication. Conditional crossplay detects obvious specialization losses.

Planned tests: 16,384 CUDA games per checkpoint; select the higher score; a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/counterfactual_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/counterfactual_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/counterfactual_selfplay_v1/training_log.csv)

**V5 exact one-turn scoring flexibility.** Training and registered evaluations completed; see the results below.

Latest completed save: **10,000/10,000 updates**, **244,168 games**, reported **128.6 games/sec**. Learning rate `1e-05`; loss `0.479722`. These are progress measurements, not strength results.

Recipe: Standard TD-lambda .95/BCE, temperature .001, historical probability .2, five function-preserved late SP10 models, fresh Adam 1e-5, 1M replay, batch 8192, .041 updates/game, 24 workers, 3 coordinators, 2048 game slots. V5 appends 16 features to the V4 expanded Sweep-v1 parent, same 384x3 MLP, zero new input weights.

Scope: One feature family and training seed, no causal replication. Binary objective is legal score >=80% of row maximum, a proxy rather than win probability. Smaller saved-corpus timing does not establish production throughput; the 100-update pilot reported 85.6294 games/sec including warm-up. No pilot checkpoint is promoted.

Planned tests: Two fixed 16384-game CUDA screens followed by conditional independent confirmation.a 95% lower bound above 50% triggers 100,000 independent CUDA confirmation games. The final 99% lower bound must exceed 50%.

[Training plan](logs/exploration_1v1/turn_flexibility_selfplay_plan.json) · [Evaluation protocol](logs/exploration_1v1/turn_flexibility_evaluation_protocol.json) · [Training CSV](logs/exploration_1v1/turn_flexibility_selfplay_v1/training_log.csv)

## Direct midgame-search experiment

**Completed; see audited results below.**

Sweep-v1 with one-opponent-turn lookahead at eligible final-roll placements, 32–124 cells remaining. Search compares the top four native choices plus a diverse challenger, choosing the highest reply backup. Both sides use the same Sweep-v1 weights; only the candidate side searches. No training.

Fixed 16,384-game CUDA screen; a 95% lower bound above 50% triggers 100,000 fresh CUDA confirmation games. The independent 99% lower bound must exceed 50%. This tests a more expensive playing policy, not new NN weights.

[Direct-search plan](logs/exploration_1v1/direct_search_plan.json)

## TD trace diagnostic

Completed.

Frozen V4-expanded Sweep-v1 self-play through the standard GPU workers. Measure exploratory turns, trace lengths and direct terminal-outcome weights at temperatures 0.001 and 1e-9, with 512 measured games each after a four-game smoke test. No training or historical opponents; this measures the target mechanism, not strength.

[Diagnostic plan](logs/exploration_1v1/td_trace_plan.json)

- [td_trace_smoke](logs/exploration_1v1/td_trace_smoke.json): 4 games; exploratory turns 5.288%; mean weighted backup horizon 9.467.

- [td_trace_standard](logs/exploration_1v1/td_trace_standard.json): 512 games; exploratory turns 6.463%; mean weighted backup horizon 8.687.

- [td_trace_near_greedy](logs/exploration_1v1/td_trace_near_greedy.json): 512 games; exploratory turns 0.000%; mean weighted backup horizon 17.437.

## Distribution-head ablation

Completed; see artifacts and results below.

Retains all 811,009 flat-network parameters from distributional update 2,000, removing the 6,160-parameter correction head. No retraining. One fixed 4,096-game CUDA screen against Sweep-v1; a 95% lower bound above 50% triggers 100,000 fresh confirmation games, with the same final 99% success gate. Skipped if the preceding matched experiment already confirms an improvement.

[Registered ablation plan](logs/exploration_1v1/margin_flat_ablation_plan.json)

## Fixed-opponent trainer preparation

Validation driver completed; see its completion artifact.

An isolated copy of the standard trainer adds an explicit frozen-opponent checkpoint. Fourteen config tests and three focused training checks passed. GPU checks cover native gameplay identity, a short MC-control training run, historical-seat exclusion, fixed-model loading and full checkpoint/replay resume. These checks establish implementation compatibility; the full training experiment is reported above.

[Validation plan](logs/exploration_1v1/fixed_opponent_gpu_validation_plan.json)

## Counterfactual-start trainer preparation

GPU integration validation completed.

Separate source/build adds at most one legal near-greedy learner placement intervention, then trains on the resulting afterstate and greedy suffix using corrected real outcomes. Earlier samples are discarded; optional root copies set loss weight. Sixteen config tests and 48 self-play tests passed, including legality and independent target-mean checks. Registered GPU checks cover initial gameplay identity, short training, full replay accounting and resume. These are compatibility checks; the full training experiment is reported above.

[Validation plan](logs/exploration_1v1/counterfactual_validation_plan.json)

## Broader paired-data preparation

Implementation validation completed; full experiment described below.

An isolated collector records GPU greedy play and a seeded legal-action tape. Tape replay verifies source reachability without repeating NN gameplay inference. Two native tests cover 32 complete games, cache order, invalid encodings and illegal moves. GPU validation checks capture identity, paired continuations and a two-update fitter that anchors root means to Sweep-v1 while fitting outcome differences. A synthetic common-label-shift check tests that noisy root means cannot drive the comparative update. These are implementation checks, not strength evidence.

[Validation plan](logs/exploration_1v1/broad_pairs_validation_plan.json)

## Broad paired midgame learning

Completed; see audited gameplay results. Phase: **complete**.

Fresh game-disjoint splits: 16,384 training roots with two actions and eight paired continuations/action; 1,024 validation roots with 64 continuations/action. Four remaining-game bands receive equal counts. Only action-relative outcome estimates train comparative values; root means and ordinary-position predictions stay anchored to Sweep-v1. This custom midgame fit changes breadth, sampling and the mean anchor together; it is not an isolated ablation.

Fixed 10,000 updates, screens at 2,000 and 10,000 using 16,384 fresh games each. Selected 95% lower bound above 50% triggers one independent 100,000-game confirmation; final 99% lower bound must exceed 50%. A primary pass triggers SP10-500k and Sweep-v2 field checks. Gameplay and fitting use CUDA; small CPU numerical references remain.

[Experiment plan](logs/exploration_1v1/broad_pairs_experiment_plan.json) · [Progress](logs/exploration_1v1/broad_pairs_status.json) · [Driver log](logs/exploration_1v1/broad_pairs_cycle.log)

Selected checkpoint: **10,000 updates**, screen score **51.3580%**, 99% interval **[50.3523,52.3638]%**. The fixed promotion gate passed; independent confirmation determines whether the improvement is established.

[Evaluation recovery](logs/exploration_1v1/broad_pairs_evaluation_recovery_plan.json) · [Recovery log](logs/exploration_1v1/broad_pairs_evaluation_recovery.log)

**Independent confirmation: 50.0690% in 100,000 games**, 99% interval **[49.6617,50.4763]%**. The positive screen did not reproduce; no improvement demonstrated.

## Direct paired-policy learning

Completed; see audited results below. Phase: **complete**.

Uses the frozen broad corpus of 16,384 paired training roots. Optimize expected paired outcome through a soft action policy with a KL penalty toward Sweep-v1, while preserving root means and ordinary position values. Temperature 0.01, KL weight 0.005, root-mean weight 2.5 and ordinary-preservation weight 10. No new DP features; this is the custom midgame fitter. Reused validation labels are development diagnostics.

Fresh Adam at 1e-5 for 10,000 updates; fixed 16,384-game screens at updates 2,000 and 10,000. Select the higher score, earlier update on ties; selected 95% lower bound above 50% triggers one fresh 100,000-game confirmation requiring a final 99% lower bound above 50%. A primary pass triggers both registered field checks.

[Experiment plan](logs/exploration_1v1/midgame_policy_experiment_plan.json) · [Driver log](logs/exploration_1v1/midgame_policy_cycle.log)

Selected checkpoint: **2,000 updates**, screen score **50.9338%**. The promotion gate passed; the independent confirmation is decisive.

**Independent confirmation: 50.0445% in 100,000 games**, 99% interval **[49.6373,50.4517]%**. No improvement demonstrated.

## Duplicate-seed evaluation prototype

Implementation and variance benchmarks completed.

Each seed is played in both candidate seats. Confidence intervals use the average per seed pair; the games within a pair are dependent. Optional logical-turn dice alignment is a separately labeled coupling mode. The active strength tests keep their original evaluator and fixed seeds.

CPU checks compare 64 native games, verify exact complementary outcomes in both modes, and reject malformed pair seeds and incorrectly calculated intervals. Deferred GPU checks test identity and variance on the already-null broad-value checkpoint. These fixtures and benchmarks cannot promote a model.

[Validation plan](logs/exploration_1v1/paired_match_validation_plan.json) · [Driver log](logs/exploration_1v1/paired_match_validation.log)

Turn coupling `False`: 2,048 pairs, estimated variance reduction **1.18×** relative to independent seat draws at the same game count. Throughput **109.4 games/sec**. Descriptive benchmark only.

Turn coupling `True`: 2,048 pairs, estimated variance reduction **1.86×** relative to independent seat draws at the same game count. Throughput **108.7 games/sec**. Descriptive benchmark only.

## Completed full-game results

All rows link to audited result artifacts; raw match JSON and per-game CSV files sit alongside them. Intervals are two-sided 99% intervals. Screening intervals are descriptive after candidate selection; a favorable screen alone is not an independent success.

| Experiment / checkpoint | Opponent | Games | Score | 99% interval |
| --- | --- | ---: | ---: | --- |
| [Dedicated boundary correction: 2000 updates](logs/exploration_1v1/boundary_residual_v1_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.8749% | 48.8688–50.8810% |
| [Dedicated boundary correction: 10000 updates](logs/exploration_1v1/boundary_residual_v1_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.9023% | 48.8962–50.9085% |
| [Directional section-access DP: 2000 updates](logs/exploration_1v1/boundary_access_v1_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.9359% | 48.9298–50.9420% |
| [Directional section-access DP: 10000 updates](logs/exploration_1v1/boundary_access_v1_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.6277% | 48.6216–50.6337% |
| [Frozen incumbent + learned correction: 2000 updates](logs/exploration_1v1/frozen_residual_v2_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.2767% | 48.2707–50.2828% |
| [Frozen incumbent + learned correction: 10000 updates](logs/exploration_1v1/frozen_residual_v2_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.2889% | 48.2829–50.2950% |
| [Direct paired-policy learning: 2000 updates](logs/exploration_1v1/midgame_policy_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 50.9338% | 49.9279–51.9398% |
| [Direct paired-policy learning: 10000 updates](logs/exploration_1v1/midgame_policy_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 50.9338% | 49.9279–51.9398% |
| [Direct paired-policy learning: independent confirmation](logs/exploration_1v1/midgame_policy_confirmation.analysis.json) | Sweep-v1 | 100,000 | 50.0445% | 49.6373–50.4517% |
| [Broad paired midgame learning: 2000 updates](logs/exploration_1v1/broad_pairs_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.5178% | 48.5117–50.5239% |
| [Broad paired midgame learning: 10000 updates](logs/exploration_1v1/broad_pairs_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 51.3580% | 50.3523–52.3638% |
| [Broad paired midgame learning: independent confirmation](logs/exploration_1v1/broad_pairs_confirmation.analysis.json) | Sweep-v1 | 100,000 | 50.0690% | 49.6617–50.4763% |
| [Equal-weight Sweep-v1/v2 soup](logs/exploration_1v1/screen_soup_sweeps12.analysis.json) | SP10-200k | 8,192 | 52.4292% | 51.0080–53.8504% |
| [Recent SP10 checkpoint soup](logs/exploration_1v1/screen_soup_recent.analysis.json) | SP10-200k | 8,192 | 52.2522% | 50.8307–53.6737% |
| [Sweep-v2s3 control](logs/exploration_1v1/screen_sweep_v2s3.analysis.json) | SP10-200k | 8,192 | 50.2563% | 48.8333–51.6794% |
| [Sweep soup: independent old-baseline confirmation](logs/exploration_1v1/confirm_soup_sweeps12.analysis.json) | SP10-200k | 100,000 | 51.6630% | 51.2560–52.0700% |
| [Sweep soup: direct Sweep-v1 comparison](logs/exploration_1v1/supplement_soup_vs_sweepv1.analysis.json) | Sweep-v1 | 20,000 | 49.8775% | 48.9668–50.7882% |
| [Probability-output ensemble](logs/exploration_1v1/screen_output_sweeps_vs_sweepv1.analysis.json) | Sweep-v1 | 8,192 | 49.5239% | 48.1009–50.9469% |
| [Historical-target pilot: ordinary TD, 250 updates](logs/exploration_1v1/target_ab_screen_tdlambda_250.analysis.json) | Sweep-v1 | 8,192 | 50.3967% | 48.9738–51.8196% |
| [Historical-target pilot: ordinary TD, 1000 updates](logs/exploration_1v1/target_ab_screen_tdlambda_1000.analysis.json) | Sweep-v1 | 8,192 | 49.8779% | 48.4551–51.3008% |
| [Historical-target pilot: MC historical games, 250 updates](logs/exploration_1v1/target_ab_screen_mc_historical_250.analysis.json) | Sweep-v1 | 8,192 | 49.7864% | 48.3636–51.2091% |
| [Historical-target pilot: MC historical games, 1000 updates](logs/exploration_1v1/target_ab_screen_mc_historical_1000.analysis.json) | Sweep-v1 | 8,192 | 50.1831% | 48.7601–51.6061% |
| [Logit scale 0.85](logs/exploration_1v1/screen_logit_scale_0p85.analysis.json) | Sweep-v1 | 8,192 | 49.4568% | 48.0339–50.8797% |
| [Logit scale 1.15](logs/exploration_1v1/screen_logit_scale_1p15.analysis.json) | Sweep-v1 | 8,192 | 49.8047% | 48.3817–51.2277% |
| [First midgame training cycle: 500 updates](logs/exploration_1v1/midgame_branch_v1_screen_500.analysis.json) | Sweep-v1 | 16,384 | 50.4150% | 49.4089–51.4212% |
| [First midgame training cycle: 2000 updates](logs/exploration_1v1/midgame_branch_v1_screen_2000.analysis.json) | Sweep-v1 | 16,384 | 49.8566% | 48.8504–50.8627% |
| [Expanded midgame rollout training](logs/exploration_1v1/midgame_scale_screen.analysis.json) | Sweep-v1 | 32,768 | 50.1541% | 49.4427–50.8656% |
| [V3 DP risk features: 2000 updates](logs/exploration_1v1/dp_risk_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 50.3326% | 49.3265–51.3388% |
| [V3 DP risk features: 10000 updates](logs/exploration_1v1/dp_risk_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 50.1343% | 49.1281–51.1404% |
| [V3 + fresh network capacity: 2000 updates](logs/exploration_1v1/capacity_expand_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.9634% | 48.9572–50.9696% |
| [V3 + fresh network capacity: 10000 updates](logs/exploration_1v1/capacity_expand_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.9084% | 48.9023–50.9146% |
| [Chance-corrected MC self-play: 2000 updates](logs/exploration_1v1/chance_return_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.1913% | 48.1852–50.1973% |
| [Chance-corrected MC self-play: 10000 updates](logs/exploration_1v1/chance_return_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.9542% | 48.9480–50.9604% |
| [Original starting learning rate: 2000 updates](logs/exploration_1v1/original_lr_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 48.5413% | 47.5355–49.5470% |
| [Original starting learning rate: 10000 updates](logs/exploration_1v1/original_lr_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 48.6023% | 47.5965–49.6081% |
| [V4 integrated duel features: 2000 updates](logs/exploration_1v1/dp_duel_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.9817% | 48.9755–50.9878% |
| [V4 integrated duel features: 10000 updates](logs/exploration_1v1/dp_duel_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 50.0641% | 49.0579–51.0703% |
| [Direct midgame lookahead: gameplay screen](logs/exploration_1v1/direct_search_screen.analysis.json) | Sweep-v1 | 16,384 | 49.8230% | 48.8169–50.8291% |
| [Auxiliary column supervision: 2000 updates](logs/exploration_1v1/aux_duel_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.8108% | 48.8047–50.8169% |
| [Auxiliary column supervision: 10000 updates](logs/exploration_1v1/aux_duel_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.5300% | 48.5239–50.5361% |
| [Shared column/duel residual: 2000 updates](logs/exploration_1v1/column_residual_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.9084% | 48.9023–50.9146% |
| [Shared column/duel residual: 10000 updates](logs/exploration_1v1/column_residual_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.4415% | 48.4355–50.4475% |
| [Nearly greedy TD self-play: 2000 updates](logs/exploration_1v1/long_trace_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.3164% | 48.3103–50.3225% |
| [Nearly greedy TD self-play: 10000 updates](logs/exploration_1v1/long_trace_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 50.3113% | 49.3052–51.3174% |
| [Distributional margin: 2000 updates](logs/exploration_1v1/margin_distribution_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 39.7003% | 38.7157–40.6849% |
| [Distributional margin: 10000 updates](logs/exploration_1v1/margin_distribution_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 39.2517% | 38.2691–40.2343% |
| [Terminal win/loss control: 2000 updates](logs/exploration_1v1/outcome_mc_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 47.1161% | 46.1116–48.1206% |
| [Terminal win/loss control: 10000 updates](logs/exploration_1v1/outcome_mc_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 48.6389% | 47.6331–49.6447% |
| [Trained distributional network with head removed](logs/exploration_1v1/margin_flat_ablation_screen.analysis.json) | Sweep-v1 | 4,096 | 33.6182% | 31.7172–35.5192% |
| [Fixed Sweep-v1 opponent: 2000 updates](logs/exploration_1v1/fixed_opponent_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 50.0824% | 49.0762–51.0886% |
| [Fixed Sweep-v1 opponent: 10000 updates](logs/exploration_1v1/fixed_opponent_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 50.2686% | 49.2624–51.2747% |
| [Alternative-placement supervision: 2000 updates](logs/exploration_1v1/counterfactual_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 49.3774% | 48.3713–50.3836% |
| [Alternative-placement supervision: 10000 updates](logs/exploration_1v1/counterfactual_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 49.8810% | 48.8749–50.8871% |
| [V5 scoring flexibility: 2000 updates](logs/exploration_1v1/turn_flexibility_screen_step_2000.analysis.json) | Sweep-v1 | 16,384 | 50.0275% | 49.0213–51.0336% |
| [V5 scoring flexibility: 10000 updates](logs/exploration_1v1/turn_flexibility_screen_step_10000.analysis.json) | Sweep-v1 | 16,384 | 50.1251% | 49.1189–51.1313% |

## What we learned and changed

- **Averaging:** the gain over SP10-200k did not establish that averaging beats its stronger Sweep-v1 ingredient. Output ensembles and logit scaling also showed no improvement.
- **Historical targets:** an offline controlled pilot compared ordinary TD targets with terminal targets on historical-opponent games. It found no demonstrated gain; it was not a full online target-method comparison.
- **Midgame search and training:** built reachable-action branch rollouts with full NN/expectimax continuations, independent confirmation and chance-noise correction. One alternative move was independently confirmed to improve its local win probability by about 2.92 percentage points under frozen continuation policies. That does not imply a whole-policy gain.
- **Larger midgame cycle:** collected 655,232 training and 163,840 validation continuations. Chance correction reduced comparison variance about 11-fold. The selected model scored 50.1541% in 32,768 full games: no demonstrated strength gain.
- **Rollout teacher recheck:** selecting an apparent winner from 32 corrected rollouts/action and judging it on separate trials lost 0.3111 percentage points of local win probability on 2,048 saved roots (family-adjusted 99% interval −0.4711 to −0.1510 pp). The smaller split also showed a loss. A conservative switching rule showed no gain. This retrospective diagnostic explains why cheap rollout winners are not automatically stronger teaching signals; it is not a full-game strength estimate. [Cross-fitted results](logs/exploration_1v1/midgame_teacher_crossfit.json).
- **Terminal outcome experiments:** the distributional head regressed strongly (39.70% and 39.25% versus Sweep-v1); ordinary terminal win/loss MC also regressed (47.12% and 48.64%). Removing the distribution head from its trained backbone worsened the score to 33.62%. Reduced training loss did not establish better decisions. Fixed-opponent training now tests a different learning setup through the standard pipeline.
- **GPU pipeline:** moved large continuation workloads to batched CUDA inference. On the measured branch workload it was about 1.57 times faster end to end than CPU. Investigated near-tied numerical decisions, introduced precise arbitration, and retained failed attempts and reference checks.
- **V3 DP risk:** appended 198 uncertainty/threshold descriptors, plus the pre-existing 24 V2 features when widening from Sweep-v1 V1. Standard self-play completed 10,000 updates without a demonstrated strength gain. The combined change does not isolate the 198 features alone.
- **Capacity:** many original ReLU units were inactive on sampled states. Added 128 active units per layer using function-preserving initialization, with matched historical policies. The added units learned and affected predictions, but strength screens remained inconclusive.
- **Chance-corrected returns:** implemented opt-in MC-control targets in the standard trainer, preserving finite targets outside [0,1] with sigmoid MSE. Correctness tests passed; 10,000-update gameplay screens showed no gain. Existing training modes retain their behavior.
- **Learning-rate correction:** earlier feature/capacity runs used 0.00001 versus SP10’s original starting 0.00045. Repeating the capacity recipe at the higher rate regressed at both checkpoints (48.54% and 48.60%). This does not isolate the cause of the overall plateau.
- **V4 integrated payoff:** added 132 descriptors for expected duel payoff, variance, crush chances and unclipped raw means. Fourteen synthetic million-sample checks passed. Across 16,384 saved boards the V3 prefix and checked batch/swap behavior matched exactly; the new calculations matched direct DP/exact-CDF reference within 1.583e-7.
- **Remaining DP limitations:** score distributions are approximate; actual scores are discrete and bounded, clean eligibility correlates with raw score, and separately optimized DP clean probabilities need not describe the same policy as raw-score moments. A read-only turn-allocation probe found roughly 3 raw points per column at the median under a relaxed allocation objective. These remain leads, not demonstrated improvements.

## Platform review and deferred work

The local inference setup was traced to Sweep-v1 for 1v1 and soup5 for 2v2 at the recorded inspection time. Docker staging held older weights; that observation did not establish which remote image was running. Fallback placements and real-versus-distilled DP endpoints can also affect apparent mistakes. The initial review identified historical bootstrap semantics, flawed interpretations of some 2v2 search/regret measurements, and mixed-teammate training as additional leads. These findings, their scope, and proposals are preserved in the full review below. No remote deployment or 2v2 improvement is claimed.

## Evidence, reproduction and maintenance

- Canonical report: this file. Detailed chronological notes: [exploration_1v1_results.md](exploration_1v1_results.md). Initial inspection: [performance_review_2026-09-05.md](performance_review_2026-09-05.md).
- Models: `checkpoints/exploration_1v1/`. Plans, commands, seeds, hashes, raw game records, audits and archived failed attempts: `logs/exploration_1v1/`. Experiment configs: `config/exploration/`.
- Isolated builds preserve earlier evaluator artifacts: `build-dp-risk/`, `build-chance-return/`, `build-dp-duel/`. Experimental feature flags default off. Frozen artifacts must not be rebuilt or changed during a registered experiment.
- Regenerate with `python3 tools/update_exploration_report.py`. Use `--watch` to refresh while the current registered process is live. Host process verification may require running outside the restricted process namespace.
- **Ongoing instruction:** update the journal and this report after each experiment registration, saved milestone, result, failure, or change in interpretation. Add future run/result entries to the updater when registering them. The user requested that this report remain up to date.

## Complete chronological journal

The following entries are the historical record. Statements such as “running”, “pending” or “next” describe the stage at which they were written; use the current status and completed-results table above for present state.

### 1v1 improvement experiments

Started 2026-09-05 on `explore/midgame-policy-improvement`.

#### Current objective and fixed benchmark

Find and independently verify a statistically significant gameplay improvement
over **Sweep-v1**, `checkpoints/endgame_pilot/sweep_v1/shell_155`.
The user changed the target from SP10-200k to Sweep-v1 on 2026-09-05 after the
direct ingredient comparison below found no demonstrated averaging gain.
Sweep-v1 SHA-256:
`6bcc510e0b348d7719d64d1c7c4d4127647869a1eb5d424e83bfbec83bcc8499`.
No production deployment is part of this experiment.

The completed SP10-200k confirmation retained its original protocol for the
record. Passing that comparison **does not satisfy the revised objective**.
Subsequent candidates must beat frozen Sweep-v1 in an
independent confirmation with a two-sided 99% score interval entirely above
50%; exploratory screening results alone do not qualify.

Use real DP features, Lucky Yams enabled, zero exploration, alternating candidate
seat, and terminal win/draw/loss. Report draws as half a win. A large margin or
lower training loss does not satisfy the objective.

#### Experiment 1: training-free checkpoint averaging

Before paying for new self-play, test weight averaging of related 1v1 networks.
These are newly generated single-network policies, retaining the baseline
architecture and inference cost. Their strength is not assumed from the weights.

Candidates fixed before new match results:

1. `soup_sweeps12`: equal weights of Sweep-v1 and Sweep-v2s3.
2. `soup_recent`: equal weights of SP10-450k, SP10-475k, SP10-500k.
3. Existing Sweep-v2s3 as a control for how much the ingredients already buy.

Screen each against SP10-200k with 8,192 games. Screen seed intervals begin at
910,000,000, 920,000,000, and 930,000,000, respectively. Screening results are
exploratory and do not establish significance after selecting a winner.

Lock the highest-scoring candidate, then confirm on 100,000 fresh games starting
at seed 1,510,000,000. Do not choose a checkpoint or stop early from interim
confirmation scores. Primary success gate: its two-sided 99% confidence interval
for expected score excludes 0.5 on the positive side. Record a 95% interval too.
If confirmation fails, report failure and pursue a materially different method;
do not simply reroll the same confirmation until it passes.

Before screening, verify the batched evaluator against the existing unbatched
`nn_play_turn` game path on fixed games, including V1 prefix slicing. Verify an
identical-checkpoint average reproduces the original parameters. Use distinct
seed ranges for these smoke tests. Record GPU throughput rather than relying on
old training logs. A supplementary match against Sweep-v1 will establish whether
the result also improves on that later stored checkpoint; that is distinct from
the user's specified SP10-200k comparison.

Generated checkpoints go under `checkpoints/exploration_1v1/`, raw match results
and per-game records under `logs/exploration_1v1/`. Preserve source checkpoint
hashes with the results. No training is required by this first experiment.

#### Subsequent hypotheses if needed

After changing the benchmark, the next exploratory test is equal probability
output averaging of Sweep-v1 and Sweep-v2s3 against Sweep-v1: 8,192 games,
seeds [1,710,000,000, 1,710,008,192), CPU, 12 workers, cohort 1. Fix these settings
before results. This retains both networks at inference and therefore costs
additional inference; it is not the single-network weight average. A promising
screen still requires fresh independent confirmation against Sweep-v1. First
check duplicate-model output averaging reproduces single-model match records.

Historical-opponent terminal-target A/B, then outcome-grounded midgame branch
training. See `performance_review_2026-09-05.md` for mechanisms and caveats. Avoid
unbounded training extensions based solely on heuristic win rate or value loss.

#### Results

The fixed 100,000-game confirmation against SP10-200k completed:
51,660 wins, 48,334 losses, 6 draws; score **51.663%**, 99% CI
**[51.256%, 52.070%]** (95% CI [51.353%, 51.973%]). Elo equivalent
+11.56, 99% CI [+8.73, +14.39]. The CSV audit passed and verified the original
artifact/configuration lock. This passes the original comparison but **does not
meet the revised Sweep-v1 objective**. The direct Sweep-v1 comparison below
still establishes no averaging benefit.

Validation before screening:

- Both new tools built successfully against the current source.
- Averaging SP10-200k with itself reproduced all eight parameter tensors byte
  for byte (ZIP archive metadata is allowed to differ).
- CPU batched smoke: 32/32 full-game margins matched the existing evaluator.
- CPU single-game inference smoke: 8/8 reference margins matched; probability
  difference was exactly zero. 256 games took 4.29 seconds while the GPU smoke
  also used CPU resources.
- GPU diagnostic: an initial batch-shape comparison diverged in game 5. A second
  check comparing probabilities on identical live positions bounded the maximum
  difference at 1.94e-6 and matched 32/32 reference game margins. Tiny numerical
  differences can change nearly tied decisions; exact cross-batch policy
  equivalence is not asserted.
- Chosen evaluation settings: CPU, 12 workers, cohort 1 (one game's afterstates
  per forward, matching the ordinary evaluator's batch shape). The GPU is not
  needed for these small-network matches.
- Sweep-v1 to v2s3 relative weight distance: 7.95%; recent SP10 checkpoints:
  3.33–3.90%. These justify trying interpolation, not assuming it is stronger.

Screening launched via `python3 tools/run_1v1_screen.py --device cpu --workers 12
--cohort 1`. Source/output hashes are in
`logs/exploration_1v1/checkpoint_hashes.json`.

Additional evaluator audit: all first 64 `soup_sweeps12` screening games exactly
reproduced with 3 workers instead of 12, and all 64 matched the independent
existing `nn_play_turn` path. The record auditor also correctly rejected a
deliberately duplicated seed in a temporary copy of the records.

Preliminary screen (8,192 independent games per row; exploratory, not final):

| Candidate | Score vs SP10-200k | 95% interval | Runtime |
|---|---:|---:|---:|
| soup_sweeps12 | 52.429% | [51.348%, 53.511%] | 110.9 s |
| soup_recent | 52.252% | [51.171%, 53.334%] | 112.6 s |
| existing Sweep-v2s3 | 50.256% | [49.174%, 51.339%] | 109.9 s |

Screening confidence intervals do not account for candidate selection and are
not the success gate. The independent confirmation reported above supplies the
evidence against SP10-200k.

The predeclared selection rule chose `soup_sweeps12`. Its weights, the baseline,
the evaluator binary, settings, seed range and criterion were locked in
`logs/exploration_1v1/confirmation_lock.json` before starting confirmation.
Candidate SHA-256:
`cae1bfc263c3613a55991a879fa9405367eaaf3cc52fd31dbad1764fe66fc426`.
Baseline SHA-256:
`0e0630d6b037335754e4cf8f602817ba216703a655eebe993e5781f13e1337a8`.

Confirmation launched:

```sh
./build/src/tools/policy_match_1v1 \
  --a checkpoints/exploration_1v1/soup_sweeps12 \
  --b checkpoints/mlp-256/selfplay10/checkpoint_step_200000 \
  --games 100000 --workers 12 --cohort 1 --device cpu --seed 1510000000 \
  --out logs/exploration_1v1/confirm_soup_sweeps12.json
```

The supplementary match uses the same locked candidate against Sweep-v1,
20,000 games, seeds [1,610,000,000, 1,610,020,000), CPU, 6 workers, cohort 1.
It runs alongside confirmation, so wall time will exceed the isolated-throughput
estimate. This is a secondary comparison, not a replacement for the primary
SP10-200k success criterion.

Recreate the candidate (output directory must exist, output stem must be new):

```sh
./build/src/tools/model_soup_1v1 \
  --baseline-config config/mlp-256/selfplay10.yaml \
  --checkpoint checkpoints/endgame_pilot/sweep_v1/shell_155 \
  --checkpoint checkpoints/endgame_pilot/sweep_v2_s3/shell_155 \
  --out checkpoints/exploration_1v1/soup_sweeps12
```

Audit a completed match independently from its per-game CSV:

```sh
python3 tools/analyze_policy_match.py logs/exploration_1v1/confirm_soup_sweeps12.json
```

The auditor checks complete game count, unique expected seed/index ordering,
balanced seat assignment, and agreement between raw records and aggregate
wins/draws/losses, score and margin. It reports both 95% and 99% intervals and
hashes the evidence files. These are normal-approximation intervals on independent
game scores; the predeclared 100,000-game sample makes the approximation suitable
for the primary near-50% comparison.

To additionally enforce the original artifact and configuration lock:

```sh
python3 tools/analyze_policy_match.py logs/exploration_1v1/confirm_soup_sweeps12.json \
  --lock logs/exploration_1v1/confirmation_lock.json
```

The lock check rejects changed model/binary hashes, wrong participants, sample
size, seed start, device, worker/cohort settings, and rule/DP mode. As a negative
check, feeding it the screening result correctly failed on the sample size.

#### Interpreting a possible averaging gain

The user asked whether an average outperforming its ingredients would indicate a
training problem. It would show that the current architecture can represent a
stronger policy than those particular snapshots. It would not by itself isolate
a bug, establish an excessive learning rate, or prove that capacity can never
limit further progress.

Possible mechanisms include reducing snapshot-specific errors from stochastic
updates and balancing different improvements/regressions introduced by the
endgame sweeps. These remain hypotheses. A direct ingredient comparison is needed
before claiming the average beats its ingredients; independent baseline screens
alone do not settle that attribution after candidate selection.

There is precedent for gains from averaging along training trajectories in
[Stochastic Weight Averaging](https://arxiv.org/abs/1803.05407), and across related
fine-tuned models in [Model Soups](https://arxiv.org/abs/2203.05482). Those studies
motivate the experiment; they do not establish its mechanism or effect in Pro Yams.

##### Direct ingredient comparison: no demonstrated averaging gain

The supplementary match completed and its raw game records passed the independent
audit. Against Sweep-v1, `soup_sweeps12` scored:

- 9,975 wins, 10,024 losses, 1 draw over 20,000 games.
- Expected score 49.8775%; 95% CI [49.1846%, 50.5704%].
- Elo equivalent -0.85; 95% CI [-5.67, +3.96].
- Mean duel margin +30.45, illustrating why margin is not the strength gate.

Thus the screen does **not** establish that averaging improves on Sweep-v1.
An advantage over SP10-200k could be inherited from an already-strong ingredient.
The result leaves small averaging effects unresolved; it does not establish
identical strength or prove averaging harmful. No training-pathology conclusion
follows from these results. The completed 100,000-game test confirms the
original SP10-200k comparison, not the revised Sweep-v1 objective.

Evidence: `logs/exploration_1v1/supplement_soup_vs_sweepv1.json`, its
`.games.csv` companion and `supplement_soup_vs_sweepv1.analysis.json`.

#### Local running inference provenance

Checked 2026-09-05 at the user's request. Running 1v1 server PID 2802876 was
started 2026-08-31 with `--variant 1v1` and no checkpoint override. The running
executable contains the `/home/sorin/pro-yams/models/weights/` default, matching
`src/ai_server/main.cc`. Its `1v1/best.model` is byte-identical by SHA-256 to
Sweep-v1; model modification time is 2026-08-16, before server startup. The
`serve-and-register.sh` launch supplies no checkpoint override. This identifies
the local inference setup as Sweep-v1. The old SP10-200k Docker staging file is
a separate path. No server was restarted or modified.

#### Output ensemble pilot

Before launching the registered 8,192-game screen, duplicate Sweep-v1 output
averaging reproduced all 64 single-model game records on seeds starting at
1,700,000,000. The single-model run also matched the independent reference path
on all 64 games with zero probability difference. Evidence:
`logs/exploration_1v1/audit_duplicate_output.json` and `audit_single_output.json`.
The registered output-ensemble screen completed and passed its CSV audit:
4,057 wins, 4,135 losses, no draws, score **49.5239%** versus Sweep-v1;
95% CI **[48.4412%, 50.6067%]**; runtime approximately 159 seconds. This
exploratory result supplies no demonstrated improvement and does not justify
an expensive confirmation of this candidate. It does not rule out small effects
or other ensembles. Evidence:
`logs/exploration_1v1/screen_output_sweeps_vs_sweepv1.analysis.json` and its raw
match JSON/CSV companions. Both averaging pilots are now complete; the next
distinct hypothesis is the historical-opponent terminal-target A/B above.

#### Frozen-policy historical-target pilot (registered before collection)

Purpose: test whether changing historical-opponent game targets merits an online
A/B. This pilot keeps the original V1 network layout and uses a shared offline
dataset, avoiding input widening and collecting two independent noisy datasets.
It is **not** a full online training-loop comparison and cannot establish the
effect of permanently changing self-play targets.

- Freeze Sweep-v1 as the learner policy; historical pool is SP10 steps 400k,
  425k, 450k, 475k, 500k, balanced across opponent identities and seats.
- Collect 8,000 complete games, seeds [1,810,000,000, 1,810,008,000), CPU,
  12 workers, real DP, Lucky Yams, greedy play. Exactly every fifth game is
  historical (20%). Preserve the acting policy's pre-roll bootstrap and the
  selected candidate tensor, matching the training worker's recording semantics.
- Exclude historical players' samples in both arms. Arm A uses TD(lambda=0.95)
  everywhere. Arm B uses terminal outcomes for historical games and the exact
  same TD targets elsewhere. Both see the same 1,123,200 training positions.
- Start both from Sweep-v1 weights with fresh Adam at learning rate 1e-5,
  sigmoid+BCE, 1,000 steps, batch 4,096, identical batch RNG seed 1,820,000,000.
  This intentionally tests a short fine-tune, not restoration of the original
  optimizer/replay state. Save checkpoints at steps 250 and 1,000 only.
- Screen all four checkpoints against Sweep-v1, 8,192 games each, with new
  seed ranges starting at 1,840,000,000 (A250), 1,850,000,000 (A1000),
  1,860,000,000 (B250), and 1,870,000,000 (B1000). Select by game score,
  never by training loss. A promising candidate requires fresh independent
  confirmation and the current 99% gate; a target-method claim additionally
  requires direct comparison with the ordinary-target control.

Before full collection, compare a 50-game smoke dataset across worker counts,
check all 50 reference games, independently reconstruct TD targets with a
forward weighted sum, and run a short training smoke. The collector fails on
changed candidate tensors during rerolls, invalid probabilities, nonterminal
games, or an A/B difference outside the intended target columns. Raw inputs,
targets, game margins and audited trajectories are retained under ignored logs.

##### Pilot implementation and validation

`tools/run_target_ab_pilot.py --phase smoke|collect|train|screen` records each
command and refuses duplicate launches. Source checkpoint hashes and the pilot
binary hash are frozen in `logs/exploration_1v1/target_ab_artifact_lock.json`.
The 50-game smoke produced identical states, targets, margins and audit records
with 1 and 3 workers; all 100 reference replays matched. The independent forward
TD calculation checked all 7,020 samples in each smoke dataset and rejected a
deliberately corrupted target. The two-step training smoke passed on CPU.

Full collection completed in 108.15 seconds: 8,000 games, 1,123,200 samples,
including 1,600 historical games and 124,800 learner samples from those games.
All other targets match exactly. The full audit reconstructed 2,184 targets from
16 retained trajectories; hashes cover the complete inputs, labels and margins.
Both 1,000-step GPU fine-tunes completed with the same minibatch sequence hash
`6409118023528225641`. Four candidate hashes were recorded before screening.
The four registered 8,192-game screens completed and passed their CSV audits:

| Target arm | Updates | Score vs Sweep-v1 | 95% CI |
|---|---:|---:|---:|
| Ordinary TD(lambda) | 250 | 50.3967% | [49.3140%, 51.4794%] |
| Ordinary TD(lambda) | 1,000 | 49.8779% | [48.7953%, 50.9606%] |
| MC only for historical games | 250 | 49.7864% | [48.7038%, 50.8690%] |
| MC only for historical games | 1,000 | 50.1831% | [49.1003%, 51.2659%] |

No candidate demonstrates an improvement over Sweep-v1, and there is no clear
screening signal warranting an expensive confirmation or longer training of
these candidates. This does not rule out small effects, other learning rates,
or a full online target change. In particular it does not establish that the
historical bootstrap inconsistency is harmless. The tested short offline
fine-tune did not produce a demonstrated strength gain. Evidence files are
`logs/exploration_1v1/target_ab_screen_*.analysis.json` and their raw companions.

#### Probability-scale diagnostic (registered before results)

A separate training-free hypothesis: Sweep-v1's probability scale might affect
reroll choices. Multiply its output-layer weights and bias by a positive scalar,
giving `sigmoid(scale * logit(p))`. This preserves individual afterstate rankings
mathematically, but the nonlinear transformation need not preserve averages over
dice outcomes. Numerical near-ties may still change individual rankings in code.

Fix two candidates, scale 0.85 and 1.15. Screen each against Sweep-v1 on 8,192
fresh games, seeds beginning 1,910,000,000 and 1,920,000,000 respectively. These
are exploratory screens; any selected winner still needs a fresh independent
confirmation under the current 99% gate. No claim of improved calibration is
made without outcome-based calibration measurements. First verify scale 1
preserves all parameters and reproduce reference games; verify candidate output
logits equal the specified scalar transform within floating-point tolerance.

Scale 1 reproduced all eight parameter tensors byte for byte and matched all
64 reference game records at the existing identity-audit seeds. For scales
0.85 and 1.15, hidden parameters are unchanged; output weights and bias match
the requested transform. On 128 real afterstates the maximum logit discrepancies
were 9.54e-7 and 1.91e-6. An initial synthetic-input check exceeded its numerical
tolerance; the final check uses real afterstates at the same tolerance. Candidate
and transform-binary hashes are frozen in `logs/exploration_1v1/logit_scale_lock.json`.

The two fixed 8,192-game probability-scale screens completed with no positive
signal: scale 0.85 scored 49.4568% (95% CI [48.3741%, 50.5395%]); scale 1.15
scored 49.8047% (95% CI [48.7219%, 50.8875%]). Both raw CSV audits passed.
This closes the parameter-tuning round. At the user's explicit direction,
prioritize the larger outcome-grounded midgame training idea now; do not extend
minor parameter sweeps or spend large evaluation budgets on marginal signals.

#### Main direction: outcome-grounded midgame branch training

The user reaffirmed this priority after the inexpensive probes failed to show
strength gains. Build a corpus of actual midgame decisions, propose reachable
alternatives, validate them with fresh full-game continuations, then train on
counterfactual afterstates with ordinary replay mixed in. The active benchmark
remains frozen Sweep-v1.

The first implementation is a proposal/capture tool, not yet a trusted teacher:
`final_placement_match_1v1` searches final-roll placements with 32--124 cells
remaining. It compares the top four native alternatives plus a lower-ranked
challenger from a different row when available. For each, it applies the real
placement and integrates the opponent's entire next turn using existing dice
DP with Sweep-v1 leaf values. Those bootstrapped values are **not independent
outcome evidence**. Retain original boards/dice, candidate scores and both
selected moves for subsequent independent rollout checks.

Before using active search, verify a top-one control produces the exact native
game records; verify backups do not depend on the incidental next first-roll
dice generated in copied states. No training or larger strength tournament is
justified solely by the proposal's backed-up value. The next milestone is a
reproducible decision benchmark with outcome-confirmed alternatives.

##### Corpus and independent branch pilot

Both search controls passed on the original 64 identity seeds. The top-one
control reproduced all native game records. Full top-four-plus-challenger
search in proposal-only mode also reproduced all native game records and all
64 independent reference margins, despite proposing 221 changes in 2,251
searched decisions. Checks with independently changed incidental next-roll
seeds found no dependence in pre-roll backups.

The proposal-only corpus used 512 fresh games, seeds starting at 2,010,000,000,
12 CPU workers, frozen Sweep-v1 on both sides. Collection took 14.87 seconds;
18,031 actual midgame decisions were searched, 2,035 had a different proposal,
and 1,002 decision records were saved. **Proposal disagreement is not a mistake
rate.** Records include first disagreements and a separate sample spread over
game progress; the latter supplies the next pilot.

Fix 16 distinct-game positions before any rollout outcomes: four positions in
each remaining-cell band [32,54], [55,77], [78,100], [101,124], selected by the
largest proposal backup improvement from the progress-stratified records.
Evaluate every retained alternative (up to five) with 256 frozen Sweep-v1
continuations, starting at seed 2,110,000,000. A root/trial seed is shared across
actions; compute empirical paired variance rather than assuming this coupling
aligns later dice. Reconstruct every source position and the native action
from its original full-game seed, retaining the live context's cache order.

Before the pilot, duplicate the native action in one root and verify identical
raw and adjusted results for every trial. Check that source reconstruction
rejects a modified board. During rollouts, compare the first two continuations
of every root/action against the existing native turn path.

##### Chance-noise control variate

For each continuation turn, let `pre` be the exact dice-DP expectation of the
frozen policy's NN afterstate value, and `post` its realized selected afterstate
value. Conditional on the board before that turn's first roll, `post - pre`
has expectation zero under that same greedy policy. In the root player's
perspective, sum these differences with a sign flip for opponent turns.
Report `terminal_score - control_sum` alongside the raw terminal outcome.
The forced initial branch action is conditioned on and excluded from this sum.
The model and coefficient (1.0) are frozen before observing any rollout outcomes;
adjusted samples and estimates are not clipped to [0,1]. This is intended as
unbiased variance reduction, not replacement of the real outcome by a bootstrap.
Its variance benefit and implementation still require measurement.

The control-variate principle is supported by
[Burch et al., AIVAT (AAAI 2018)](https://ojs.aaai.org/index.php/AAAI/article/view/11481).
Fixing the heuristic before evaluation also addresses the pathology discussed
by [Kim and Sandholm (2026)](https://arxiv.org/abs/2605.14261).
Our simpler perfect-information, whole-turn correction is not a full AIVAT
implementation and does not inherit the poker paper's measured speedup.

After the exploratory pilot, select at most eight positive alternative-vs-native
comparisons, at most one per source root. Confirm on 2,048 new continuations per
action, seed start 2,210,000,000. Use a family-wise 99% gate over at most eight
comparisons (Bonferroni normal intervals on paired adjusted outcomes). Retain raw
outcome estimates as well. Selecting and judging alternatives on the same pilot
outcomes does not establish an improvement. A confirmed local decision gain
still does not establish a stronger trained full-game policy.

##### Outcome pilot and independent confirmation results

The 20,480-continuation pilot passed its raw-record audit. The turn-level control
variate reduced summed paired comparison variance by **10.57x** on these cases.
The mean correction was -0.00149, with a 99% interval [-0.01065, +0.00766],
consistent with zero. This is a measured variance ratio, not an inference-speed
or full-game-strength gain.

For confirmation, choose the highest adjusted-mean alternative in each root,
then the eight positive comparisons with the highest standardized pilot gains.
The exact comparisons, model/binary identities and fresh seed schedule were
locked before running 32,768 further continuations. All source positions and
all checked native continuations reproduced. The independent audit passed the
original lock (archived immutable binaries preserve older evidence after builds).
One of eight comparisons passed the predeclared family-wise 99% gate:

- Original Sweep-v1 game seed **2,010,000,232**, player 0, 36 cells filled.
- Final dice **1, 3, 4, 5, 6**.
- Native move: scratch sixes in Down (column 0, coefficient 12).
- Confirmed alternative: scratch straight in Up (column 2, coefficient 18).
- Native NN predictions were nearly tied: 31.629% vs 31.537%, preferring native.
- Independent adjusted outcome estimates: **26.840% vs 29.763%**.
- Difference **+2.923 percentage points**, family-wise 99% interval
  **[+1.453, +4.392] points**. Raw outcomes point the same way (+3.198 points),
  with greater uncertainty. The other seven comparisons did not confirm.

Confirmation retained an **11.72x** paired variance reduction; the mean correction
was +0.00027 with 99% interval [-0.00616, +0.00670]. This establishes a local
improvement under frozen Sweep-v1 continuation, not optimal play, population
mistake frequency, or a stronger trained model. Evidence:
`logs/exploration_1v1/midgame_branch_confirmation.analysis.json` and its locked
positions/raw terminal samples.

##### First larger midgame training cycle (registered before labels)

Hold out all 16 diagnostic source games. Select 256 other progress-stratified
roots, 64 per remaining-cell band above, with native NN probability between
0.1 and 0.9. Within each band include up to 32 proposal disagreements, then fill
from a seeded shuffle of other eligible roots (seed 2,290,000,000). This yields
26 disagreement roots and 1,280 reachable alternative afterstates in total.
Label each action with **128 fresh terminal continuations**, seed start
2,310,000,000, the same frozen Sweep-v1 policy/control variate, 12 CPU workers.
Retain exact V1 afterstate tensors and verify they reproduce recorded parent
predictions. This is 163,840 continuations, not 163,840 full starting games.

Then fine-tune the original network on the branch outcomes. Use a root-relative
MSE term (center predictions and labels within each decision) plus 0.25 times
the squared error of their root means, retaining cardinal win probabilities.
Add an equally weighted MSE preservation term on ordinary replay positions
against frozen Sweep-v1 predictions. This provides direct alternative-action
supervision while limiting unrelated changes. Keep adjusted outcome labels
unclipped; MSE supports finite out-of-range estimates without pretending they
are individual terminal outcomes.

Fix Adam at 1e-5, 2,000 updates, 64 roots per batch plus 4,096 ordinary replay
positions. Save at updates 500 and 2,000. The ordinary positions come from the
earlier 1,123,200-position dataset, using fresh parent predictions rather than
its historical-game labels. Evaluate both checkpoints against frozen Sweep-v1
on 16,384 fresh games each, seeds starting 2,410,000,000 and 2,420,000,000.
These are screens; a selected winner still requires independent full-game
confirmation. Correcting the held-out example alone is insufficient.

##### First midgame cycle: data and training checks

All 163,840 continuations completed, and the independent raw-record audit
passed the original collection lock. Paired comparison variance fell by
11.06x with the frozen chance control variate. Its mean correction was
+0.000381 (99% interval [-0.002874, +0.003635]). The simulation phase took
about 662 seconds; throughput varies substantially with remaining game length.

The custom trainer passed a CPU save/load/gameplay smoke. Its optimizer archive
contained all eight Adam parameter states at step 2, rather than the unused
internal optimizer. A separate identical-feature fixture with targets -0.1 and
1.1 produced centered MSE 0.36, retained both out-of-range targets, and started
with zero preservation error. This checks the custom loss's centering and its
deliberate treatment of unbounded control-variate estimates.

The registered CUDA training completed all 2,000 updates and saved both
checkpoints. Updates and checkpoint writes took about 5.17 seconds after
data/model setup, based on protocol/completion file timestamps. Data generation
dominates this cycle's cost. `tools/run_midgame_cycle.py` retains input/model/tool
hashes, commands, training outputs, and the registered evaluation schedule.

Descriptive fit diagnostics show training decision-relative MSE dropping from
0.000211 to 0.000170, while root-mean MSE dropped from 0.002048 to 0.000515.
On the 16 held-out diagnostic roots, relative MSE was 0.0000782 for the parent,
0.0000755 at step 500, and 0.0000776 at step 2000. Neither checkpoint reverses
the independently confirmed scratch decision. These are small, selected
diagnostics with noisy outcome estimates, not a population strength test.

##### CPU versus GPU rollout work

The initial label generator ran both NN inference and the dice solver on CPU,
sharing one read-only Sweep-v1 model across 12 workers. This preserved the
already verified continuation policy; it was not established as the fastest
hardware choice. Following the user's challenge, measure complete-game
throughput on the same 1,024 seeds, sequentially with no other research job:

| Device | Workers | Games per worker batch | NN batch limit | Games/second |
| --- | ---: | ---: | ---: | ---: |
| CPU | 12 | 1 | 4,096 | 73.30 |
| CUDA | 12 | 16 | 4,096 | 100.83 |
| CUDA | 12 | 64 | 16,384 | 86.12 |

The best tested GPU configuration was 1.376x faster end to end. This is a
single short throughput comparison, not an exhaustive tuning result or an
NN-only speed measurement. Reports are retained under
`logs/exploration_1v1/throughput_*`.

The branch generator now accepts `--device cuda --cohort 16 --workers 12`.
It batches reachable afterstates across ongoing continuations, evaluates them
on GPU, and keeps dice DP, move resolution, and control-variate accounting on
CPU. Different game lengths and partially full batches are supported. Source
board reconstruction and exported feature checks retain the original CPU
policy. The report records the continuation device/batch settings and CPU
reference discrepancies, so GPU labels cannot silently be presented as
bit-identical CPU-policy continuations.

The default CPU path reproduced the original duplicate-action sample CSV and
feature file byte for byte. GPU duplicate actions produced identical raw and
adjusted results across all 16 trial seeds. A broader 1,280-continuation check
used batch size 7 to mix roots of different lengths and exercise partial
batches. It checked probabilities on 12,620 turns: maximum CPU/GPU difference
8.49e-6, within the fixed 1e-5 tolerance. Two of 160 checked terminal margins
differed from the CPU reference. Near-tied decisions can therefore diverge;
exact cross-device trajectory equivalence is not claimed. Both raw-record
audits passed. Original executables are archived under their SHA-256 hashes
to preserve the earlier locked evidence after rebuilds.

The actual branch-label workload was then benchmarked sequentially after the
strength screens finished: the same 16 roots, 64 continuations per action,
5,120 continuations total, seed start 2,540,000,000, 12 workers. CPU/cohort 1
took 20.52 seconds (249.49 continuations/sec); CUDA/cohort 16 took 13.05 seconds
(392.24/sec), a **1.572x throughput increase**, or 36.4% less simulation time.
Timers cover continuations and report writing, excluding source reconstruction
and initialization. Both independent sample audits passed. The GPU check's
maximum probability discrepancy was 7.03e-6; 4/160 checked terminal margins
differed from CPU. Both control means were consistent with zero at 99%, and
paired variance reductions were 9.30x CPU and 9.52x GPU on this benchmark.
Subsequent larger label collection should use the explicit GPU configuration.

##### First midgame cycle: full-game results

The two registered 16,384-game CPU screens against Sweep-v1 completed and
passed independent per-game audits:

| Checkpoint | Wins / losses / draws | Score | 95% interval |
| --- | --- | ---: | --- |
| Step 500 | 8,259 / 8,123 / 2 | 50.415% | [49.649%, 51.181%] |
| Step 2,000 | 8,168 / 8,215 / 1 | 49.857% | [49.091%, 50.622%] |

Neither demonstrates a strength improvement. No candidate is promoted, and
the Sweep-v1 improvement objective remains open. These results validate a
working data-to-training-to-evaluation pipeline, not the effectiveness of
outcome distillation at scale. Training covered only 256 distinct decisions;
163,840 continuations must not be mistaken for that many independent training
positions. The next substantial iteration should broaden decision coverage
using the validated GPU generator and assess whether it learns action
differences, which improved much less than root means in this pilot, before
spending more budget on full-game confirmations.

##### Expanded midgame cycle (in progress)

The preceding goal turn made concrete progress: it completed the first outcome
training cycle, ruled out a demonstrated gain in its two registered screens,
and implemented/benchmarked GPU continuations. The revised Sweep-v1 objective
remains open; the earlier SP10 comparison does not close it.

The first cycle's labels contribute an estimated 0.000102 of sampling-noise
variance to decision-relative MSE, compared with the frozen parent's observed
0.000211. This estimate centers individual adjusted rollout samples across
actions, computes their trial variance, and divides by 128. It is context for
the parent fit error, not a valid noise subtraction from a network fitted to
those same noisy labels.

Capture 6,144 fresh incumbent self-play games from seed 2,610,000,000. From
progress-stratified final-roll records with parent probability in [0.1,0.9],
shuffle using seed 2,620,000,000. Within each remaining-cell band above, reserve
64 validation roots and 512 training roots. The resulting **256 validation and
2,048 training decisions come from disjoint source games**. These source games
are also separate from the first cycle and its 16 selected diagnostic cases.
Sampling is fixed before rollout outcomes; no disagreement-based enrichment
is used in this larger split.

Generate 128 continuations/action for validation (seed 2,630,000,000) and
64/action for training (seed 2,640,000,000), with the same five retained
reachable actions (up to five) and frozen Sweep-v1 control model. Two training
roots have only four retained legal alternatives: 10,238 training afterstates
and 1,280 validation afterstates, for **819,072 continuations**. Use CUDA,
12 workers, cohort 16, max NN batch 4,096. Collection
and source identities are locked by `tools/run_midgame_scale.py`.

Keep the first cycle's loss and Adam learning rate, increase to 20,000 updates
with 256 roots and 4,096 ordinary positions per update, seed 2,650,000,000.
Save at 2,000/10,000/20,000 and select the checkpoint with the lowest
decision-relative MSE on the separate validation set; earlier step breaks ties.
This broadens coverage and tests longer learning without changing network
architecture or the relative/root-mean/preservation objective. The trainer
now computes held-out metrics and rejects source-game overlap. CPU smoke
checks covered checkpoint saves, an intentional overlap rejection, and
independent reproduction of the initial validation metrics from captured
parent probabilities.

Screen that single selected checkpoint on 32,768 fresh games against Sweep-v1,
seed 2,660,000,000, CUDA/12 workers/cohort 16, with 32 ordinary-reference
comparisons. If its two-sided 95% interval is entirely above 50%, independently
confirm on 100,000 new games, seed 2,670,000,000, using the original CPU
evaluation path. Only that independent CPU comparison's two-sided 99% interval
entirely above 50% can satisfy the strength objective. All settings are in
`midgame_scale_training_plan.json`, fixed before training and full-game screens.

##### Expanded GPU precision check and recovery

The first expanded validation collection stopped after roughly 53,248 of
163,840 continuations when a CPU/GPU probability difference exceeded 1e-5.
It produced no complete label report and was not used for training. Preserve
its command, log, exported features, original locks, and hashes under
`logs/exploration_1v1/midgame_scale_attempt1/`; preserve its executable by hash.

A bounded reproduction retained the actual failing tensors: root 83, trial 0,
152 filled cells, five afterstates. TF32 was already disabled. CPU and GPU
probabilities differed by 1.001358e-5 on the worst row. Independent CPU and GPU
FP64 calculations agreed to 4.82e-16. Relative to that reference, CPU FP32
erred by -4.841828e-6 and GPU FP32 by +5.171753e-6. The original cutoff had
mistaken opposite-direction rounding for an invalid GPU calculation.

The first recovery retained a 1e-5 error limit: when CPU/GPU FP32 disagreed
beyond it, it arbitrated against a frozen CPU FP64 copy of the model on
identical inputs, requiring both FP32 paths within 1e-5. This changed only
the numerical check, not the continuation policy or labels. That rule was
subsequently corrected after a second failure identified an inaccurate CPU
reference (below). This is not a claim of bit-identical policies.

The 61,440-continuation reproduction then completed and passed its independent
sample audit. It checked 48,430 live turns and required one arbitration, for
the diagnosed case. Twenty-one of 960 checked terminal margins differed from
the CPU reference, as near-tied decisions can diverge. The complete precision
evidence is retained in `midgame_gpu_precision_diagnosis.json` and
`midgame_gpu_precision_arbitrated.json`.

The expanded label/train/screen pipeline was restarted with unchanged source
positions, seeds, model, and sampling budgets, with new locks explicitly
referencing the preserved failed attempt. Its tool hashes are frozen in
`midgame_scale_pipeline_tools.json` and rechecked between phases. Do not rebuild
those tools during this pipeline. A running job or lower validation loss does
not establish a gameplay gain.

##### User guidance: DP features and historical opponents

The user reports that previous large strength gains came from adding
mathematically derived DP features, and that adding historical models to
self-play broke an early plateau. Treat this as evidence about the project's
successful mechanisms, not a reason to substitute longer generic training.
If the current grounded-data cycle does not generalize, representation work
is the next major direction; retain historical-opponent diversity in any
subsequent online self-play.

The current code gives a specific representation hypothesis:

- `get_E_raw_var` in `src/solver/dp_eval.cc` already combines upper, middle,
  and lower second moments under the existing approximate column DP. The
  heuristic's win-odds path uses this variance; the NN tensor does not.
- Group B's expected-crush features apply `crush_multiplier` to rounded
  expected raw scores. In general, a nonlinear multiplier applied to means
  does not equal its expectation over the score distributions. This leaves
  the MLP to infer threshold risk from other features.
- A first feature experiment should expose DP standard deviations and
  variance-scaled distances to the 2x/3x/4x/5x crush thresholds, at the existing
  three turn budgets. These are approximate risk descriptors, not exact
  crush probabilities: variance alone does not determine the tails, and the
  column DP uses an approximate section/turn allocation.
- Shared-turn budget pressure and future Golden Rule/ordered-column access
  are further candidates. Existing E/F features apportion turns proportionally
  across sections and expose only three budgets; cross-column competition
  remains largely the network's job.

Keep the full DP tables in such a prototype. `dp_t5_probe.cc` already documents
that the distilled backend omits second moments; it must not silently supply
zero variance to a model trained on dense-table features. Test feature utility
on the retained outcome dataset before investing in distribution tables or
deployment artifacts. This is a planned fallback, not a measured gain.

Historical-opponent diversity is complementary to these features. The current
branch experiment deliberately freezes Sweep-v1 for a controlled teacher.
Future pooled-opponent branches can still use real terminal outcomes, rather
than taking old models' bootstrap predictions as final labels. Their chance
correction must follow each actual acting policy. The earlier short target
pilot's null result does not justify removing the historical pool.

##### Turn-aligned continuation pilot

While the expanded GPU pipeline runs, a separate executable,
`branch_rollout_turn_coupled_1v1`, tests shared random streams by logical turn.
After each placement, it replaces the engine's as-yet-unobserved next-turn dice
using `RNG(root_trial_seed + 0x9e3779b97f4a7c15 * cells_filled)` modulo 2^64,
then uses that stream for the turn's rerolls. Thus different reroll counts do
not shift future turns. This does not align individual dice across different
hold masks within a turn; no variance reduction is assumed in advance.

The independent ordinary-policy reference uses the same turn-level chance
schedule. Duplicate actions produced identical terminal scores and control
sums, and all smoke reference margins matched. The already-running generator
and all other frozen pipeline binaries remain unchanged.

Compare sequential versus turn-aligned randomness on 32 predetermined roots,
eight per remaining-cell band from the larger training-source split, with
five actions and 128 continuations/action. Use seed 2,710,000,000 and four CPU
workers for each method, sequentially, alongside the GPU job. Primary diagnostic:
observed variance of paired adjusted action differences at equal sample count.
Also check mean outcome agreement and native-reference matches. This tests
label efficiency, not playing strength, and does not alter the current
training cycle's sampling or labels.


##### Second precision recovery and completed coupling comparison

Expanded validation completed: 163,840 continuations, independently audited,
11.1388x paired variance reduction, mean chance correction 0.00076515 with
99% CI [-0.00251266, 0.00404296], and two FP64 arbitrations. Preserve this
data and its original collection lock unchanged.

Training collection then stopped near 387,072 of 655,232 continuations at
root 1212, action 2, trial 0, 155 filled cells. It produced no complete
training report. Saved inputs show CPU FP32 error 1.204555e-5 versus FP64,
while GPU FP32 error was only 2.031971e-6. Independent CPU/GPU FP64 outputs
agreed to 1.804e-15. Requiring an inaccurate CPU reference to meet the same
cutoff incorrectly rejected an accurate GPU calculation.

The corrected guard retains the 1e-5 bound on the continuation/GPU output
when arbitration is triggered, recording both errors and leaving predictions
unchanged. The auditor recognizes the explicit `continuation_only` mode;
older reports retain their original two-path rule. Reference checks cover
the first two trials per action, not every prediction. A bounded reproduction
of the exact failed root and original 64 seeds completed all 320 continuations,
reproduced the discrepancy, and passed independent audit.

Failed training artifacts, original hashes, and locks are preserved under
`midgame_scale_attempt2/`; the old executable is archived by SHA256. The new
training lock explicitly supersedes that attempt. The restarted pipeline
re-audits and reuses complete validation data, then regenerates training labels
with unchanged positions, seeds, model, and budgets. Frozen tool hashes are
checked between label, train, and screen phases. No new strength result yet.

The separate turn-aligned pilot completed 20,480 continuations per method,
with both reports independently audited. Sequential/turn-aligned paired
variance ratios were 1.7521 for raw outcomes and 1.1273 after the existing
chance correction. Adjusted variance fell in 23 of 32 roots; centered label
noise MSE fell from 0.0000983853 to 0.0000850314. The adjusted mean outcome
shift was -0.00069442, with 99% CI [-0.00464010, 0.00325126]. Native CPU
reference terminal margins matched throughout. Results are retained in
`turn_coupling_comparison.json`. This is a modest efficiency gain beyond the
existing correction, not a strength improvement. It does not change the
current cycle; DP-derived features remain the next major direction.


##### Dense-DP risk feature prototype and linear diagnostic

Added a separate `export_dp_risk_1v1` tool and reusable experimental feature
function without changing the production tensor or frozen pipeline binaries.
For each column and each existing min/mid/max turn horizon it emits two DP
standard deviations, a standardized raw-score gap, and standardized distances
to each directional 2x/3x/4x/5x crush threshold: 198 features total. The gap
scales assume zero cross-player covariance, use a one-point floor, and clip
at eight standard deviations; they are descriptors, not calibrated tail
probabilities. The exporter uses the engine placement operation, including
SS/LS destruction, and checks actor/opponent symmetry on every afterstate.
It refuses a distilled backend or missing dense second moments.

A registered linear residual probe used the previous cycle's 256 training
roots and the expanded cycle's separate 256 validation roots, all with five
actions and 128 continuations/action. Both label sets were independently
re-audited. Four game-separated folds within training selected ridge penalties
from [0.01, 0.1, 1, 10, 100]; no validation labels selected penalties. Features
and residual labels were centered within each root, with scaling fitted only
on each training fold. All three methods selected the strongest penalty.

Held-out decision-relative MSE:

- Frozen parent: 0.0002196733.
- Linear correction using existing inputs: 0.0002336871.
- Linear correction using DP risk inputs: 0.0002194770 (0.0894% reduction).
- Linear correction using existing plus risk inputs: 0.0002336043.

The risk-only delta versus parent was -1.9630e-7, with an exploratory paired
source-game bootstrap 95% interval [-3.9398e-7, -3.9614e-9]. Its practical
magnitude is tiny, and multiple methods were inspected; this is not a playing
strength result. The augmented-versus-existing delta interval includes zero.
This small, strongly regularized linear probe does not establish substantial
feature utility or rule out nonlinear learning. Full details and hashes are
in `dp_risk_probe_lock.json` and `dp_risk_probe_result.json`.

Added `tools/confirm_midgame_scale.py` to execute the already registered
100,000-game independent CPU confirmation if the fixed GPU screen passes its
95% lower-bound gate. It re-audits the screen, verifies candidate/baseline and
frozen tools, writes a new confirmation lock before running, then independently
audits all terminal game samples. It has not run yet.


##### Third numerical diagnosis and chunked recovery

The next training-label attempt stopped at about 413,696 / 655,232
continuations, before any training, on root 1296 / trial 1 / 155 filled cells.
Independent CPU/GPU FP64 predictions agreed to 3.053e-15. Actual CPU FP32
error was 5.59446e-6; GPU FP32 error was 1.10054e-5. The GPU calculation was
ordinary FP32 rounding just outside the former 1e-5 limit. Failed artifacts
and the original binary identity are preserved under `midgame_scale_attempt3/`.

The new protocol keeps 1e-5 as the CPU/GPU disagreement trigger for FP64
inspection, but explicitly sets the continuation FP64 error bound to 1e-4.
This is a relaxed numerical tolerance, not evidence of better game decisions.
All arbitration errors remain recorded; no predictions or rollout outcomes
are replaced. Full strength confirmation still uses the independent CPU
policy evaluator. The new lock records this change before generating data.

Added `run_branch_shards.py`: generate and independently audit 128-root chunks,
retaining each completed report, raw samples, and features. Chunk trial seeds
preserve `base_seed + global_root * rollouts + trial`. Merge shifts only root
indices, concatenates feature rows, aggregates reference diagnostics, and
independently re-audits every merged sample. Batch composition at chunk
boundaries may change near-tied FP32 choices; bitwise equality is not claimed.
An incomplete chunk can be repeated without losing completed chunks.

A two-chunk GPU smoke (640 continuations) reproduced the exact third numerical
case, passed the new bound, and passed the merged independent audit. Calling
the collector again recognized the audited complete result without simulation.
The full label/train/screen pipeline has restarted with 16 chunks, unchanged
root selection and sampling budget, and preserved validation data. Do not
claim the previous failed attempts provided complete training labels.

##### DP feature preparation and explicit user pipeline preference

Added lossless V1-board reconstruction and `export_dp_risk_states_1v1` to
augment existing state datasets. All 1,280 pilot rows regenerated exactly the
original V1 tensors and produced byte-identical risk features to the separate
original-board exporter. All 1,123,200 ordinary replay rows now have risk
features; 1,026 evenly spaced full-tensor round trips had zero error. These
features require no further simulation and retain the historical-game data.

A two-update CPU smoke tested widening the parent from 986 to 1184 inputs
with the extra columns initialized to zero. Initial held-out loss agreed with
the parent within 1e-8. This was only a migration test, not a full training or
strength experiment. Its source and hashes are archived in
`dp_risk_trainer_smoke_archive.json`; the custom DP trainer source/target was
then removed from the worktree.

The user explicitly requests the existing, proven self-play training pipeline
for DP-feature experiments, including its historical-opponent pool. Follow
that instruction. The custom outcome-grounded pipeline is authorized for
midgame work only. Carry the reusable feature construction and migration
checks into the existing trainer; do not launch a custom DP fine-tuning run.


##### DP integration through the established self-play pipeline

Added optional CMake flag `PRO_YAMS_DP_RISK_EXPERIMENT` (default OFF). In its
separate `build-dp-risk` build, the existing 1v1 tensor gains V3: the 1010-entry
V2 prefix plus the 198 risk descriptors. The standard `pro_yams_ai --mode train`
loop, replay, TD(lambda), batching, optimizer, model swaps, and historical-pool
selection remain the training machinery. The normal build retains V2, and
2v2 retains its 2174-entry V2 layout in either build. Config loading selects
the latest supported layout per variant. Experimental V3 training rejects
missing dense second moments or a distilled DP backend.

Risk generation reuses the existing cached column DP queries, including
recomputing both players' affected column after Golden Rule changes. The
independent prototype comparison covered 1280 saved afterstates and 6396
subsequent candidate placements: V1 prefix error, risk-feature error, and
batch-versus-single full-tensor error were all exactly zero. Both tensor and
configuration test suites passed in the experimental build.

A standard-pipeline GPU smoke completed two updates and 49 self-play games,
with a deliberately small 16-game/2-worker configuration. It widened frozen
Sweep-v1 and a seeded historical SP10-400k opponent from 986 to 1208 inputs;
new first-layer columns start at zero. The smoke forced historical opponents
on recycled games to exercise that path. Its throughput is not a benchmark.
Evidence: `dp_risk_standard_smoke.log`, its training CSV, and the copied-pool
manifest. The subsequent config-printer fix now persists `tensor_version` in
both training and student blocks; a round-trip test preserves pinned V1/V2
versions even in a V3-default experimental build.

Prepared `config/exploration/dp_risk_selfplay.yaml`, derived from SP10's existing
configuration: 10000 updates, TD(lambda)=0.95, ordinary BCE, replay capacity
1M, batch 8192, train/collect ratio 0.041, historical probability 0.2, original
24-worker/3-coordinator/2048-game inference setup. Warm-start from Sweep-v1
with fresh Adam at 1e-5; save every 2000 updates. Disable heuristic evaluation
and its LR backoff for this bounded head-to-head experiment. Evaluate only
steps 2000 and 10000 in fixed independent 16384-game screens, then independently
confirm the selected candidate with 100000 games and a 99% lower-bound gate.
Seeds, source hashes, and protocol are fixed in `dp_risk_selfplay_plan.json`.

The existing pool loader scans the run's checkpoint directory. Seeded the new
experiment's directory with copies of SP10 400k/425k/450k/475k/500k weights,
named steps 0..4, so the historical path is available at startup. Ten retained
checkpoints cover these five plus the five scheduled new snapshots. No source
checkpoints were modified. This run is prepared, not started; finish the
current midgame experiment first. Since Sweep-v1 is V1, the warm-start adds
both Group G poison features and Group H risk features. Any gain from this
experiment alone cannot be attributed solely to Group H.

The same tensor/configuration suites also passed in the normal build with the
DP flag OFF. Frozen midgame executable and driver hashes remained unchanged
throughout both builds. No full DP self-play experiment has started yet.


##### V3 full-game evaluator integration checks

Built the existing `policy_match_1v1` evaluator in the separate DP-enabled
build. Sixty-four CPU Sweep-v1 self-games (seed 2810000000, two workers,
cohort one) produced byte-identical raw game samples in the frozen normal
build and the V3 build. Both matched all 64 independent reference games.
A further 64-game GPU integration check played the two-update V3 smoke model
against V1 Sweep-v1; 32 reference games were checked, with one terminal-margin
divergence and maximum identical-position probability difference 2.20537e-6.
All three reports passed raw-game audits. These checks establish compatibility,
not model strength. The prepared standard-training command, evaluator hash,
and screen/confirmation devices are frozen in
`dp_risk_selfplay_execution_lock.json`. Online DP training will generate its
features through the existing engine; it does not consume the earlier custom
branch-preservation dataset.


##### Expanded midgame dataset and training completed

All 16 chunks completed and merged into 655232 independently audited training
continuations from 2048 source games. Paired raw/adjusted comparison variance
ratio was 11.2953; mean control was 0.0007709025, with 99% interval
[-0.0008752662, 0.0024170711]. Six FP64 arbitrations were recorded; maximum
CPU/GPU disagreement was 1.659989e-5. Completed validation remains unchanged.

The planned 20000-update fine-tune completed. Held-out decision-relative MSE
was 0.0002196735 initially, 0.0002176141 at step 2000, 0.0002191998 at step
10000, and 0.0002205788 at step 20000. The fixed selection rule chose step
2000 (0.9375% lower observed loss than the parent). No strength claim follows
from these losses. Candidate SHA256 is
`fe214581a69e2192aa25cedbf1564bf5831e1f1b9caca0410e40f3e790815783`.
The fixed 32768-game GPU screen against Sweep-v1 has started at seed
2660000000. A positive screen still requires the registered independent
100000-game CPU confirmation.


##### Expanded midgame full-game screen: no demonstrated gain

The selected step-2000 model completed the fixed 32768-game GPU screen versus
Sweep-v1: 16433 wins, 16332 losses, 3 draws, score 50.1541%, 95% CI
[49.6128%, 50.6955%], 99% CI [49.4427%, 50.8656%]. All raw samples passed
the independent audit. The registered confirmation gate was not met; do not
run a confirmatory match or promote this model. The larger data collection
and fine-tune did not demonstrate a gameplay improvement.

A paired-seed label-noise diagnostic estimated noise MSE 0.0001987284 against
parent decision-relative training MSE 0.0003048553 (65.2%); corresponding
validation values were 0.0001007072 and 0.0002196733 (45.8%). These estimates
retain action correlations within each trial. They suggest usable signal
remains, not that this training recipe learned it. Do not subtract training
noise from fitted candidate training error as though they were independent.

Proceed to the already prepared DP-feature experiment via the standard
self-play trainer, preserving the fixed configuration, seed, snapshot
selection, and historical pool. Sweep-v1 remains the strength baseline.

The standard DP-feature self-play run has now started successfully. Startup
loaded Sweep-v1 and a historical opponent, both widened to V3; its process
uses the prepared command in `dp_risk_selfplay_train.command.json`. No DP
strength result is available yet. The previous midgame pipeline exited
successfully after its audited null screen.


##### First standard DP checkpoint and evaluation scheduling

The standard self-play run reached 2000 updates after 49391 games, with replay
size 1M, LR 1e-5, and reported average throughput 192.833 games/s. The complete
model, optimizer, replay buffer, and training CSV entry are saved. Started the
registered 16384-game GPU screen of this immutable checkpoint while training
continues toward 10000 updates; throughput during this overlap is contended.

Added an evaluation-only wrapper around the existing match executable and raw
sample auditor. It verifies training/evaluator/input hashes, waits for a
completed checkpoint save (as recorded by the training CSV), and freezes each
candidate before its screen. Before either DP screen ran, recorded the
confirmation gate in `dp_risk_evaluation_protocol.json`: select the higher
score from the two planned screens (earlier checkpoint breaks ties), and spend
100000 independent CPU confirmation games only if that screen's two-sided
95% lower bound exceeds 50%. Success still requires a 99% lower bound above
50%. No training recipe, checkpoint choice, or seed was changed.


##### DP step-2000 screen completed; training continues

The first standard-pipeline DP checkpoint completed its fixed 16384-game
screen against Sweep-v1: score 50.3326%, 95% CI [49.5670%, 51.0982%]. The
raw-game audit and candidate/evaluator/protocol hash checks passed. This is
inconclusive; do not claim a strength gain or select a final candidate before
the planned step-10000 screen.

Overlapping evaluation with the 24-worker training job reduced screen speed
to about 15 games/s. Temporarily stopped only the verified training process
in memory, with a separate automatic-resume guard watching the evaluator.
Recent screen speed recovered to about 95 games/s. The guard resumed training
after 123 seconds when the evaluator exited; optimizer/replay state and the
planned number of updates were preserved. Future throughput comparisons must
account for this pause and the earlier contention. Training remains active.

##### Standard DP training completed and network activity diagnostic

The standard trainer exited successfully after 10000 updates and 244522 games.
The registered step-10000 GPU screen is running. The existing self-play,
replay, TD-lambda, and historical-opponent machinery was used throughout.

Audited 256 evenly spaced rows from the immutable step-2000 replay buffer.
All targets/features were finite, and all 198 new risk features matched
independent dense-DP recomputation exactly. New risk inputs were nonzero in
97.8062% of sampled entries; 28.8648% of their first-layer weights were
nonzero, with RMS 0.00044749005. Evidence is recorded in
`logs/exploration_1v1/dp_risk_replay_and_weights_audit.json`.

A CPU diagnostic manually forwarded the archived three-layer ReLU networks
on 8192 replay states and differentiated summed output logits. Sweep-v1 had
184/256, 106/256, and 175/256 neurons inactive in those samples, respectively.
The corresponding step-10000 counts were 184, 106, and 174. A broader check
used 65536 randomly selected rows without replacement from each of the
step-2000 and step-10000 replay buffers (seeds 2800002000 and 2800010000).
The first layer had 183/256 sampled-inactive neurons in both models on both
datasets. Other-layer counts were approximately 103-104 and 171-172.
Detailed results, including inactive indices and maximum preactivations,
are in `dp_risk_network_activity.json` and
`dp_risk_network_activity_broad.json` under the same log directory.

This is evidence of limited activation on sampled self-play states, not proof
of globally dead neurons or a causal explanation of the strength plateau.
It motivates testing whether restoring trainable capacity helps, using the
standard pipeline and independent gameplay evaluation. No network or training
recipe was changed during the registered DP experiment.

##### Standard DP feature screen completed: no demonstrated gain

The final step-10000 checkpoint completed 16384 GPU games against Sweep-v1:
8213 wins, 8169 losses, 2 draws, score 50.1343%, 95% CI
[49.3687%, 50.8999%], 99% CI [49.1281%, 51.1404%]. The raw sample audit
and frozen artifact checks passed. Neither this screen nor the earlier
step-2000 screen demonstrated an improvement. The registered selection and
confirmation driver reaudited both results, selected step 2000 by score,
and correctly declined confirmation because the 95% lower bound was below
50%. No model was promoted; no training or evaluation job remains running
for this DP experiment. This bounded recipe has a null result, which does
not rule out all uses of these features or longer training.

##### Fresh-capacity experiment started through the standard trainer

The sampled inactivity diagnostic motivates a function-preserving expansion
of Sweep-v1 from 256 to 384 units in each of its three MLP layers. The
offline `expand_mlp_1v1` tool copies the original leading blocks exactly and
initializes new-to-old and new-to-output connections at zero. A new parallel
branch has random projections centered/scaled using 8192 replay rows, with
standard-deviation floor 0.05. These affine parameters are ordinary trainable
weights and biases; no runtime normalization or custom training is added.
The model consumes V3 inputs, including the previous DP-risk features. This
tests the combined expansion/initialization recipe, not width in isolation.

Structural zero/copy invariants passed. On 8192 verification states from a
separate replay snapshot, maximum initial probability differences versus
Sweep-v1 were 3.57628e-7 (CPU FP32) and 2.22045e-16 (CPU FP64). Saved-model
reload produced identical predictions. All 128 added units per layer activate
on both calibration and verification samples; zeroing the added activations
changes initial predictions by exactly zero. Historical opponents were also
expanded, using zero branches, so their policies remain mathematically intact
and match the standard historical-opponent loader's required model shape.

A two-update standard GPU training check completed 49 games with historical
opponent probability forced to 1.0. Added weights changed in all three layers,
including 94.08% of new first-layer weights and every added output weight.
A 64-game mixed-width GPU inference check completed with 32 reference games,
zero terminal-margin discrepancies, and maximum value discrepancy 3.24845e-6.
These are migration/integration checks, not strength measurements.

Started the full run using `config/exploration/capacity_expand_selfplay.yaml`:
10000 updates, existing replay/TD-lambda/self-play machinery, fresh Adam at
1e-5, historical-opponent probability 0.2, five migrated SP10 snapshots,
training seed 2840000000. The trainer executable itself is unchanged from the
completed DP experiment. PID at launch: 3622805. GPU utilization was 99% at
the initial hardware check. Training logs/checkpoints use the separate
`capacity_expand_selfplay_v1` directories.

The plan, initialization artifacts, historical pool, evaluator, and evaluation
script are frozen in the `capacity_expand_*` JSON records under
`logs/exploration_1v1/`. Screen steps 2000 and 10000 with 16384 games each,
seeds 2850000000 and 2860000000, against Sweep-v1. Higher score selects the
candidate, with earlier step breaking ties; a 95% lower bound above 50%
triggers 100000 independent CPU confirmation games, seed 2870000000. Success
still requires a 99% lower bound above 50%. The watcher
`tools/finish_capacity_cycle.py` verified the live training PID/command and
will run both screens serially after training exits successfully, followed
by the conditional confirmation. No full-run strength result exists yet.

##### Capacity expansion at 2000 updates

The first checkpoint completed after 49346 games, with a 1M-state replay,
loss 0.485886, and reported throughput 186.774 games/s. This is close to the
earlier DP run's initial 192.833 games/s; it is not a controlled throughput
benchmark. The registered run remains active toward 10000 updates.

On the same 8192 held-out diagnostic states, all 128 added neurons in each
layer remain active and receive nonzero logit gradients. Sampled-inactive
counts among the original 256 units are 184, 104, and 175. Disabling all
added activations changes probabilities with RMS 0.00225044, median absolute
change 0.00112735, and maximum 0.01702762. Every added output weight changed;
98.24% of added first-layer weights changed, with RMS update 0.00138705.
The expansion is being used, but this is not evidence of stronger play.
Evidence: `capacity_expand_step_2000_activity.json` and
`capacity_expand_step_2000_weights.json` under `logs/exploration_1v1/`.

##### Follow-up target/exploration investigation while capacity training runs

Training reached 6000 updates after 146929 games, at reported throughput
191.617 games/s. No strength screen has run yet; the automatic watcher is
still waiting for successful completion of the registered 10000 updates.

The standard solver samples actions using softmax of probability logits,
divided by temperature. For the previously independently confirmed mistake
(seed 2010000232), the frozen native/alternative probabilities are
0.316292584 and 0.315370560. Their logit gap is 0.004267013. At temperature
0.001, the alternative's two-choice probability is 0.01382966; this is an
upper bound when all 15 legal placements are included. This selected example
does not measure aggregate exploration or establish a cause of the plateau.
The existing TD-lambda target also cuts its trace at exploratory turns, so
increasing exploration has a learning-target trade-off. No current settings
were changed.

A possible larger follow-up is to integrate chance-corrected Monte Carlo
returns into the standard training pipeline. The previous rollout experiment
already validated this correction and its variance reduction on frozen-policy
continuations. For an afterstate at placement i, subtract only future turns'
realized-minus-expected NN values from the terminal result, consistently in
the trained player's perspective. The initial forced placement is excluded.
Controls must use the actual continuation policy and a full expectation before
its first roll, including Lucky Yams; the usual solver shortcut on an observed
Lucky Yams roll is not an unconditional first-roll expectation. A first test
would require greedy continuation (temperature zero, no heuristic mixture),
because the existing greedy expectation is not the expectation of a softmax
policy. Historical opponents can remain: each turn's control must correspond
to that turn's actual model/policy.

This would need an explicit unclipped regression path. Both existing sample
extraction and ModelTrainer currently clamp probability targets to [0,1].
In the completed 655232-continuation training dataset, 18125 corrected samples
(2.7662%) fall outside that interval. Clipping individual corrected returns
changes root/action means with RMS 0.00558104. An opt-in MSE target mode must
preserve these finite out-of-range returns; ordinary BCE/TD training behavior
must stay unchanged. Evidence is in
`confirmed_mistake_exploration_probability.json` and
`corrected_mc_clipping_diagnostic.json` under `logs/exploration_1v1/`.
This is a follow-up design investigation, not an implemented training mode
or a demonstrated strength improvement.

An isolated return helper is now implemented in
`src/self_play/chance_corrected_return.h`, without being connected to training.
Its five tests enumerate an independent toy game's chance outcomes to verify
unbiased expectations with inaccurate controls, zero future chance variance
with exact controls, exclusion of the conditioned placement, team relabeling,
unclipped out-of-range targets, and rejection of invalid inputs. The dedicated
`chance_corrected_return_tests` target passed; it links no model or GPU code.
All frozen capacity-training/evaluation hashes still match after this addition.
The capacity run has reached 8000 updates after 195688 games and remains live.

##### Capacity experiment completed: no demonstrated gain

Training completed 10000 updates and 244469 games, with reported throughput
192.369 games/s. Both scheduled 16384-game GPU screens completed and passed
their raw-game and artifact audits:

- Step 2000: 8186 wins, 8198 losses, no draws; score 49.9634%, 95% CI
  [49.1977%, 50.7290%], 99% CI [48.9572%, 50.9696%].
- Step 10000: 8176 wins, 8206 losses, 2 draws; score 49.9084%, 95% CI
  [49.1429%, 50.6740%], 99% CI [48.9023%, 50.9146%].

The watcher exited successfully; neither screen passed the confirmation gate,
so no 100000-game confirmation ran and no model was promoted. All added units
still activate at step 10000 on the held-out diagnostic states; ablating them
changes probabilities with RMS 0.00411563 and maximum 0.04409468. This capacity
recipe was learned but did not demonstrate stronger play. It does not prove
that all larger architectures or initialization/training recipes are useless.

Archived the 26 frozen source/binary/initialization/protocol artifacts in
`capacity_expand_frozen_archive.json` before changing the standard pipeline
for the next experiment. The original capacity binaries and all match evidence
remain available. Its old evaluation wrapper additionally checks live source
paths, so after subsequent source edits use the archive mapping when reviewing
historical source identity; do not mistake changed current sources for a change
to an already completed match.

##### Opt-in chance-corrected Monte Carlo mode being integrated

Added `td_mode: mc_control` to the existing standard trainer. It records the
actual turn model's full greedy pre-roll expectation and realized selected
afterstate value, includes future controls from historical opponents, and
trains on corrected terminal returns through an explicitly unclipped sigmoid
MSE path. Config/runtime guards require greedy, unshaped 1v1 probability play.
Ordinary MC/TD modes retain their existing target handling. Checkpoints record
the unclipped-target scheme so full resume cannot silently mix incompatible
replay targets; weights-only warm starts remain supported.

The code is building separately under `build-chance-return/`. Added integration
tests for Lucky Yams' unconditional expectation, historical-opponent control
inclusion, target preservation through the trainer, invalid configurations,
config round trips, and resume compatibility. Full regression tests and a GPU
smoke run are still required before the next full training run. Prepared
`config/exploration/chance_return_selfplay.yaml` and its smoke configuration;
no chance-return training has started yet.

##### Chance-return integration validated and full run started

The worker/trajectory, configuration, and isolated mathematical suites passed.
Two existing model parameter-count assertions assumed the V2 input width;
updated their analytical counts to use the active layout. The full model suite
then passed all 47 tests from the repository root, including the optional real
SP10 checkpoint widening check. Logs: `chance_return_regression_tests.log`
(initial two count failures) and `chance_return_model_tests_final.log` (all pass).

The GPU smoke run completed two updates and 50 games with historical-opponent
probability 1.0, greedy play, and finite MSE loss 0.0164331. Its saved replay
contains 4096 finite rows, with target range [-0.1444513, 1.3755990]; 291
targets are outside [0,1] and survive serialization. Its checkpoint records
the unclipped target scheme. The initial smoke configuration inherited a
heuristic weight and was rejected before collection; the corrected smoke
explicitly sets it to zero. Both attempt logs are retained.

The new evaluator reproduced all 64 frozen baseline game records byte for
byte (CSV SHA256 `e2f51f7df52c1275889559ab8dde4d05c2ae36ee4dbc2a0c6abc336844432956`).
A 64-game mixed-width GPU smoke match using the corrected-target checkpoint
passed its raw audit, with 32 reference games, zero terminal-margin mismatches,
and maximum probability discrepancy 2.98023e-6. These checks establish
integration and compatibility, not improved strength.

The full recipe starts from the same fresh 384-wide V3 Sweep-v1 expansion as
the capacity experiment, with five migrated historical opponents, probability
0.2 historical games, 1M replay, batch 8192, and fresh Adam at 1e-5. It uses
`mc_control`, unclipped sigmoid MSE, and greedy play. This is a combined
target/loss/collection change relative to TD-lambda+BCE, not an isolated
comparison of one scalar setting. No additional NN inference pass is needed
for the turn controls.

Full launch attempt 1 was rejected by configuration validation because an
inherited `temperature_decay_start_value` remained 0.001. No game or update
ran. Archived that configuration/plan/command/log under
`chance_return_launch_attempt1/`, corrected the reset to zero, and re-froze
the plan before starting. Seeds, training budget, checkpoint choices, and
evaluation gates are unchanged. The successful full run is live as PID
3670780, using `build-chance-return/pro_yams_ai`; GPU utilization was 97% at
the initial check. Its specific process has been verified by the automatic
watcher `tools/finish_chance_return_cycle.py`.

Plan: 10000 updates, training seed 2890000000, screens at steps 2000 and 10000
with 16384 GPU games each (seeds 2900000000, 2910000000) against Sweep-v1.
Select higher score, earlier step breaks ties. Only a selected screen's 95%
lower bound above 50% triggers 100000 independent CPU confirmation games at
seed 2920000000; success requires the 99% lower bound above 50%. The watcher
waits for training to finish before serial evaluations. Current frozen
artifacts are recorded in `chance_return_selfplay_plan.json`,
`chance_return_selfplay_execution_lock.json`, and
`chance_return_evaluation_protocol.json`. No full-run strength result exists.

##### Chance-return checkpoint at 2000 updates

The first complete checkpoint contains 2000 updates from 49367 games, reported
throughput 182.335 games/s, and MSE loss 0.014023. Its model SHA256 is
`d1bc3f2ba7c21344a14199e6dc18a325eafbc3388fd6186d314378c8757ac528`.
The training process and serial evaluation watcher remain live.

Audited every target in the saved 1M-row replay: all finite, range
[-0.7445394, 1.7148364], with 26779 below zero and 23225 above one. These
50004 out-of-range observations remain intact. All features in 8192 sampled
rows were finite (sample seed 2930002000). The new read-only auditor checks
checkpoint scheme/step, replay header/size, target bounds implied by the finite
number of probability controls, and sampled feature health. Evidence:
`chance_return_step_2000_replay_audit.json`.

All 128 added neurons in each layer remain active on the fixed held-out
diagnostic sample. Their ablation changes probabilities with RMS 0.00607175
and maximum 0.03559288, compared with RMS 0.00225044 at the same step in the
previous capacity recipe. This is a behavioral/numerical diagnostic, not a
strength claim or an unbiasedness measurement. The losses across these
recipes are not directly comparable. Both registered gameplay screens remain
scheduled after training completes; no checkpoint is selected from these
diagnostics.

##### Chance-return completed: no demonstrated strength gain

The run finished all 10000 updates from 244489 games, with reported final
throughput 190.067 games/s. Both planned 16384-game GPU screens completed
and passed their raw-record audits. Step 2000 scored 49.1913% against
Sweep-v1 (95% CI 48.4258–49.9568%; 99% CI 48.1852–50.1973%). Step 10000
scored 49.9542% (95% CI 49.1886–50.7198%; 99% CI 48.9480–50.9604%).
The fixed selection rule chose step 10000, but its confirmation gate failed.
No independent 100000-game confirmation ran and no model was promoted.
Completion is recorded in `chance_return_cycle.complete.json`; frozen
artifacts are archived through `chance_return_frozen_archive.json`.

##### Original starting learning rate: training complete, screens running

The preceding DP-feature, expanded-capacity, and chance-return runs used
fresh Adam at learning rate 0.00001. The original SP10 configuration starts
at 0.00045, a factor of 45 higher. Those conservative runs do not establish
whether the DP/capacity change helps at the original starting learning rate.
Restoring that rate does not reproduce the original optimizer history or
learning-rate backoff schedule.

Prepared and froze `original_lr_selfplay_plan.json`, execution lock, and
evaluation protocol before launch. This run repeats the combined 384-wide
V3 DP/capacity change in the standard self-play pipeline, with TD-lambda
0.95/BCE, historical-opponent probability 0.2, and the same function-preserving
Sweep-v1 initialization. Relative to the earlier capacity recipe, only the
learning rate and output paths change. The optional chance-return mode is
disabled. Training seed is 2950000000.

Verified from the completed log and training CSV: all 10000 updates finished,
244509 games, reported final throughput 198.633 games/s, learning rate
0.00045 throughout. At the status check, the automatic watcher had started
the step-2000 GPU screen (PID 3696251); GPU utilization was 59%. No completed
strength result from this run was available at that check. The two planned
screens each use 16384 games, seeds 2960000000 and 2970000000. A selected
screen's 95% lower bound above 50% triggers the independent fixed 100000-game
confirmation at seed 2980000000; success still requires its 99% lower bound
above 50%.

##### Follow-up DP lead: integrate the nonlinear crush payoff

The tensor code applies crush multipliers to rounded DP mean scores rather
than integrating the nonlinear payoff over score uncertainty. Existing risk
features expose standard deviations and threshold gaps, but do not directly
compute that expectation. `tools/prototype_crush_moments.py` checks analytic
first/second moments against three synthetic million-sample simulations;
all six-standard-error checks passed. This is only a mathematical prototype:
independent Gaussian scores, negligible negative tails in these fixtures,
and no clean bonuses. Actual scores are discrete and the approximation needs
further work before feature integration. No strength claim follows. This
lead is parked pending the original-learning-rate evaluation; any feature
training will use the established self-play pipeline with historical models.

Original-rate step-2000 screen subsequently completed: 16384 games, score 48.5413%, 95% CI 47.7760–49.3065%, 99% CI 47.5355–49.5470%. This early checkpoint underperformed Sweep-v1. The predeclared step-10000 screen remains pending; no final selection yet.

Original-rate final screen completed: 16384 games, score 48.6023%, 99% CI 47.5965–49.6081%. Both checkpoints regressed; confirmation gate failed, no promotion. Original-rate source/binary artifacts were verified and archived before beginning the next feature implementation.

##### V4 integrated DP duel descriptors: standard self-play launched

Implemented the next mathematical feature experiment behind
`PRO_YAMS_DP_DUEL_EXPERIMENT` (default OFF, implies the V3 risk inputs).
The isolated `build-dp-duel/` generates 1340-wide 1v1 V4 tensors: unchanged
1208-wide V3 prefix plus 132 descriptors. 2v2 retains its 2174-wide V2 layout.
Explicit version-3 consumers still receive exactly 1208 inputs in this build.

For each column and each of the three existing DP horizons, the new group
contains both raw-score means without the old 500-point clipping, integrated
expected duel margin, payoff standard deviation, each side's crush probability,
and expected signed directional crush. Six final features aggregate expected
margin and standard deviation over columns at the three horizons. Scaled
margin/standard-deviation features use tanh; raw means use /1000.

`src/engine/dp_duel_moments.h` matches each raw-score marginal's DP mean and
variance with a nonnegative lognormal distribution. Exponential tilting gives
threshold-restricted first and second payoff moments at each 2x–5x boundary.
The calculation includes the rule's change in clean-bonus value when crushing.
It assumes independent players' scores, independent clean indicators and their
independence from raw scores; aggregate variance additionally ignores column
covariance. These are approximations, not calibrated exact game probabilities.
Unlike the preceding Gaussian algebra prototype, this model has no negative
raw-score tail. It still ignores actual score discreteness and upper bounds.
Zero-score and fully deterministic cases use exact crush rules. An immutable
normal-CDF lookup has maximum interpolation error below 2.9e-8. Batch generation
caches all unaffected columns and recomputes the changed column for both players.

Validation before training:

- `tools/verify_dp_duel_moments.py` compared the C++ formula to 14 independent
  million-sample synthetic simulations, including independent clean bonuses,
  large relative variance, one deterministic side, zero scores, and exact
  thresholds. Six-standard-error checks passed. Perspective symmetry passed.
  Evidence: `dp_duel_lognormal_algebra.json`; standalone probe source saved as
  `dp_duel_math_probe.cc` in the log directory. This checks algebra, not strength.
- New engine tests compare deterministic moments directly against the engine's
  `crush_multiplier`, cover zero-opponent variance, perspective symmetry,
  invalid inputs, and a 200001-point CDF monotonicity/error check.
- Engine, tensor and configuration suites all passed. All 47 model tests passed
  from the repository root, including real old-checkpoint loading/widening.
- Offline export independently queried DP means, variances and clean chances
  on two 8192-state corpora. Every old V3 feature matched exactly; the new
  features differed from direct-DP/exact-erfc reference by at most 1.583e-7.
  All 2355 checked candidate afterstates matched single-state generation
  exactly. Player-swap checks were exact. Reports: `dp_duel_calibration.json`
  and `dp_duel_verification.json`.
- The new evaluator reproduced the previous 64 baseline games byte for byte;
  CSV SHA256 `e2f51f7df52c1275889559ab8dde4d05c2ae36ee4dbc2a0c6abc336844432956`.
- The existing offline expansion utility created a fresh 384-wide V4 parent
  from Sweep-v1 and five zero-branch historical opponents. The parent's
  maximum sampled FP32 probability difference was 3.57628e-7, FP64 2.22045e-16,
  and reload difference zero. All added units were active on initialization
  samples. Structural copied-block/zero-connection checks passed.
- A two-update GPU smoke run using standard TD-lambda/BCE and forced historical
  opponents completed 49 games. All 4096 replay rows had finite features and
  targets in [0,1], correct V4 metadata and aligned row size 5368 bytes.
  A subsequent 64-game GPU smoke match passed the raw audit and all 32 reference
  games, with zero terminal-margin mismatches and maximum probability error
  4.64916e-6. These small matches are integration checks only.

The initial build invocation stopped after building the trainer/evaluator/
expansion utility because the outer make process had loaded its target list
before CMake regenerated the newly added exporter target. Reinvoking the
remaining targets succeeded; all required tests then completed. No gameplay
experiment was launched from an incomplete build.

Full experiment: same standard TD-lambda 0.95/BCE capacity recipe, fresh Adam
at 1e-5, temperature 0.001, historical-opponent probability 0.2, 1M replay,
batch 8192, 0.041 updates/game, 10000 updates. The high original-rate recipe
regressed, so this test uses the lower-rate capacity recipe as its reference.
This combines the appended descriptors with a newly calibrated expanded branch;
it is not an isolated causal attribution of individual features. Training seed
3010000000. Plans, source/binary hashes and evaluation protocol were frozen
before launch in `dp_duel_selfplay_plan.json`,
`dp_duel_selfplay_execution_lock.json`, and `dp_duel_evaluation_protocol.json`.

Training launched successfully as PID 3703153 (exec session 55979), verified
live with 99% GPU utilization. The watcher (exec session 73811) verified that
specific process and will evaluate checkpoints 2000 and 10000 serially after
training exits successfully. Each screen uses 16384 GPU games against Sweep-v1,
seeds 3020000000 and 3030000000. Higher score selects the candidate, with the
usual 95%-lower-bound gate for independent fixed 100000-game CPU confirmation
(seed 3040000000). Success requires the independent 99% lower bound above 50%.
No full-run V4 strength result is available yet. Live serving weights remain
unchanged.

##### V4 checkpoint at 2000 updates

The first saved checkpoint completed 2000 updates from 49378 games, reported
throughput 177.321 games/s, BCE loss 0.487281. Training PID 3703153 remained
live at the status check with GPU utilization 98% and 3129 MiB GPU memory.

Read-only audit `dp_duel_step_2000_audit.json` checked all 1M replay targets:
finite and within [0,1]. All 8192 sampled replay feature rows were finite.
26526 of 50688 first-layer weights attached to the 132 new features differ
from initialization. Replacing the new features with their held-out sample
means changes predictions with RMS 0.00133692 (initial model RMS zero).
This is a sensitivity diagnostic, not evidence that the changed predictions
are better; the replacement can produce off-distribution feature combinations.
All 128 added units in each hidden layer remained active on the sample.
Their joint ablation changed probabilities with RMS 0.00391240.

A separate read-only descriptor comparison on 8192 held-out boards found a
median absolute total-margin estimate change of about 851.5 points in the
52–103-filled-cell middle-game subset. No input to the inverse-tanh calculation
was saturated. Evidence: `dp_duel_descriptor_differences.json`. This quantifies
how materially the new descriptors differ, not whether they are better
calibrated. The registered full-game screens remain scheduled after all
10000 updates; no V4 strength result or promotion yet.

##### Read-only follow-up: section opportunity allocation

While V4 training continued, `tools/probe_dp_turn_allocation.cc` queried the
same dense DP on 256 evenly sampled held-out boards (3072 player/column
queries per horizon). For each fixed opportunity budget it enumerated all
section allocations satisfying TU>=EU, TM>=EM, TL>=EL and the budget sum,
maximizing the sum of section raw-score expectations. This is a relaxation
using the existing section DPs, not a full-game strategy or allocation of
actual shared sheet turns. It ignores clean/crush objectives and cross-column
competition. It was compiled as a standalone probe against existing frozen
libraries, without rebuilding or changing the running experiment.

The minimum horizon is unchanged, as expected. At the middle horizon, median
raw EV difference was 2.9185 points per player/column, 90th percentile 15.197,
maximum 40.193. At the maximum horizon these were 2.4845, 12.4203, and 30.285.
Around 25–27% of queries gained over 10 raw points in this relaxed calculation.
An example with four empty upper and four empty lower cells changed its
24-opportunity allocation from 12/0/12 to 4/0/20, raising the sum from 166.174
to 206.367. These are descriptor changes, not gameplay gains. This is a
possible follow-up, with a smaller typical effect than the crush-payoff
integration; no new feature/training experiment is started from it yet.
Evidence: `dp_turn_allocation_probe.csv` and `dp_turn_allocation_probe.json`.
An initial standalone compile failed due to a missing tensor-header include;
adding the include fixed it. The initial empty output is retained separately.

Source review also confirmed another limitation of interpreting the existing
DP outputs as one joint score distribution: `scalar_rollback` and the
middle/lower placement loops maximize no-scratch probability separately from
expected points. The reported clean probabilities therefore need not arise
under the same policy as the reported raw means/variances. V4 is a descriptor
approximation using both summaries, not a joint-distribution calibration.
A future joint clean/score moment calculation would need to track both under
a common policy; this is not silently changed during the registered run.

Latest completed V4 checkpoint at this check: 4000 updates, 98166 games,
reported throughput 183.178 games/s, BCE loss 0.485788. The trainer remains
active and no registered full-game screen has run yet.

##### Maintained consolidated report requested by the user

Created `EXPLORATION_REPORT.md` as the canonical consolidated report. It includes
current status, all completed strength-screen/confirmation rows with 99%
intervals and artifact links, scope/hardware/working rules, experiment findings,
validation and limitations, this complete chronological journal, and the
complete initial repository/platform review. Interim journal statements are
explicitly historical; the current status/table supersede them.

`tools/update_exploration_report.py` regenerates the report from authoritative
CSV/analysis files and the two narrative documents. Its `--watch` process
(exec session 1256) refreshes once per minute while the current training or
registered evaluation watcher is verified live, then performs a final refresh.
It does not change training or frozen evaluation protocols. The user's ongoing
instruction is to keep the report current: update the journal and regenerate
after each experiment/milestone/result/decision, and register subsequent
experiments in the updater when starting them. The report's evidence links and
inclusion of both full source documents were checked.

At report creation, V4 had saved 8000 updates from 195720 games, reported
183.370 games/s, BCE loss 0.480761. Strength screens remain pending.

##### V4 training completed; registered screens started

The standard trainer exited successfully after 10000 updates and 244501 games,
with final reported throughput 182.022 games/s and BCE loss 0.482599. The
registered watcher started the step-2000 GPU screen; its process was verified
live as PID 3718540. The final checkpoint model SHA256 is
`490cf5f96a03269d4a4c76b608d8040ed83f3deb2c0ca745d3db81a16e98c820`.

The final checkpoint audit found all 1M replay targets finite and within
[0,1], and all 8192 sampled replay feature rows finite. 26532 of 50688 weights
connected to the new V4 features differ from initialization. Replacing the
new features with their sampled means changes predictions with RMS 0.00198699
(initial RMS zero). All 128 added units per layer remain active on the fixed
sample; their joint ablation gives probability RMS change 0.00498720. These
remain numerical/sensitivity diagnostics, not strength evidence. Reports:
`dp_duel_step_10000_audit.json` and `dp_duel_step_10000_activity.json`.
Both fixed gameplay results remain pending at this entry. The consolidated
report updater remains active and will add audited rows as they complete.

##### V4 integrated payoff experiment completed: no demonstrated gain

Step 2000: 8188 wins, 8194 losses, 2 draws in 16384 games; score 49.9817%, 95% CI 49.2161–50.7473%, 99% CI 48.9755–50.9878%.

Step 10000: 8202 wins, 8181 losses, 1 draws in 16384 games; score 50.0641%, 95% CI 49.2985–50.8297%, 99% CI 49.0579–51.0703%.

Both raw-record audits passed. The fixed selection rule chose step 10000, but its confirmation gate failed. No 100000-game confirmation ran, no model was promoted, and the Sweep-v1 improvement objective remains unfulfilled. The trainer and evaluation watcher exited successfully. Frozen source/binary/model artifacts were verified and archived through `dp_duel_frozen_archive.json` before further source changes. Numerical health and feature sensitivity did not translate into demonstrated full-game strength. This bounded run does not prove that integrated payoff features can never help under another training recipe.

##### Direct midgame lookahead: registered gameplay screen launched

The V4 feature cycle is closed without demonstrated strength gain. The next
experiment tests the already-developed midgame proposal search directly as a
playing policy. Previous uses collected proposals and trained networks from
rollout labels; those results did not measure this searched policy's own
full-game strength.

Sweep-v1 weights remain frozen on both sides. Only candidate-side final-roll
placements with 32–124 cells remaining use search. Candidate actions are the
top four native choices plus one lower-ranked challenger from a different row
when available. Each action integrates the opponent's whole next turn through
the existing dice DP with Sweep-v1 NN leaves. Choose the maximum backed-up
value (mix=1). This is a bounded one-turn lookahead policy with approximate
NN leaves, not independent rollout evidence or deeper exact minimax. No
training is involved; playing-time compute increases.

Built `build-dp-duel/src/tools/final_placement_match_1v1` after archiving the
completed V4 experiment. Correctness/throughput checks before registration:

- GPU top-one identity control: 64 games, 4 workers, cohort 8, seed 3060000000.
  No decisions changed; all incidental-future-dice checks passed. An initial
  assertion of zero unbatched-reference terminal differences failed: 2 of 32
  game margins differed, with maximum matched-position probability difference
  2.98023e-6. This is the previously observed near-tie/batch-shape limitation;
  exact cross-batch trajectory identity is not claimed.
- Ran the native policy at the identical CUDA/worker/cohort/seed settings.
  All 64 game CSV records matched the top-one search control byte for byte,
  SHA256 `1aa4cca85ad9bea11d48dfe7ba9c17d45128005626a35f021d274fee77c84316`.
  Thus the search identity path itself preserved the same CUDA native policy.
- Active top-four-plus-challenger smoke: 64 GPU games, seed 3070000000,
  12 workers, cohort 16, mix 1, 128 chance-independence checks. Searched 2262
  decisions, changed 269 (11.89%), evaluated 11300 candidate replies. Elapsed
  match time 2.423 seconds; this short throughput result does not predict
  steady-state cost exactly. Its 32/32 win count is not strength evidence.
- Audited all 126 captured decisions: only candidate-side final-roll states in
  the registered stage range; selected action maximizes the reply backup over
  the retained candidate set, and the native choice remains included. Raw
  game-record audits passed. Evidence: `direct_search_integration_audit.json`
  plus identity/native/active-smoke reports and captured decisions.

Frozen before the strength screen: `direct_search_plan.json`, binary/model/
source hashes, one fixed policy, 16384-game CUDA screen at seed 3080000000,
12 workers/cohort16. Only a two-sided 95% screen lower bound above 50%
triggers 100000 independent CUDA games at seed 3090000000; success requires
the confirmation's two-sided 99% lower bound above 50%. Active search cannot
be compared for exact trajectories with the native reference policy, so those
identity controls are separate; each match performs 256 incidental-dice checks
and preserves raw records. No exact CPU searched-policy equivalence is claimed.

Launched `tools/finish_direct_search_cycle.py` (exec session 50548). The full
screen was verified live as PID 3750200 with 61% GPU utilization; first 512
games reported 44.41 games/s. `tools/evaluate_direct_search.py` verifies frozen
artifacts, policy flags, protocol and raw records before accepting results.
The report updater was extended for this experiment and restarted in watch
mode (exec session 33802). No full-screen result is available at this entry.

##### Direct midgame-search screen completed: no demonstrated gain

The fixed 16384-game GPU screen finished with 8162 wins, 8220 losses and 2 draws: score 49.8230%, 95% CI 49.0574–50.5886%, 99% CI 48.8169–50.8291%. The gate failed, so no 100000-game confirmation ran. The raw-record audit and frozen-artifact/policy checks passed. Search changed 64314 of 577730 eligible decisions and evaluated 2886448 candidate replies; elapsed 328.957 seconds (about49.8 games/s). This bounded one-opponent-turn lookahead did not demonstrate improved full-game strength. Source/binary artifacts were verified and archived in `direct_search_frozen_archive.json`. No serving change or promotion.

Next mechanism being prepared: auxiliary prediction of the six terminal column margins during standard self-play training, alongside the existing win-probability target. This supplies more detailed actual-outcome supervision from the same games. Historical opponents remain included. The proposed auxiliary heads exist only in the trainer and share the model trunk; inference continues to use the single win-probability head. No auxiliary-target training experiment has run yet.

##### Auxiliary terminal column supervision: implementation and validation in progress

Added an opt-in auxiliary loss to the established self-play trainer. Each sampled
row retains the ordinary TD-lambda win target and six actor-perspective targets
`tanh(actual terminal column duel margin / 15000)`. The proposed weight is 0.25
on the mean of the six squared errors. Targets use the real engine outcome,
including crush and clean rules, and are never input features. Historical-player
sample exclusion and replay sampling apply to all labels together.

The extra linear head belongs to ModelTrainer, shares the existing trunk and is
saved in a separate `.auxiliary` sidecar. The playing network parameter graph is
unchanged; ordinary inference requires only `.model`. Full training resume checks
the auxiliary scheme and restores the head and optimizer. Experimental replay
uses version 2 with six additional floats per row; old buffers are explicitly
rejected. Default builds retain their existing replay layout.

Separate build directory: `build-aux-duel`, with V4 and auxiliary flags enabled.
Initial compilation failed because the terminal helper lacked `engine/scoring.h`;
the include is corrected and the rebuild is in progress. Tests cover actual
terminal labels, actor perspective, historical exclusion, replay alignment,
shared-trunk gradients, sidecar resume, inference loading and invalid targets.
These tests have not yet completed. No auxiliary GPU training or strength result
is available at this entry. The intended warm start is the same untrained V4
Sweep-v1 expansion as the previous V4 experiment.

##### Auxiliary terminal column experiment registered and launched

Validation completed: 49 model tests, 41 self-play tests, 28 replay/logging/LR tests
and 5 configuration tests passed. Tests include terminal engine column labels and
actor signs, historical exclusion, replay row alignment and version rejection,
auxiliary loss gradients reaching the shared trunk, exact CPU optimizer/head
resume, single-head inference loading without a sidecar, and invalid target/config
rejection. Both checkpoint-pruning paths now remove auxiliary sidecars together
with optimizer/replay files while retaining playing weights.

GPU smoke (seed 3100000000, forced historical probability 1.0): 49 games and two
updates. All 4096 saved primary targets are finite in [0,1]; all six auxiliary
labels per row are finite in [-1,1]. Replay version 2, 5392 bytes per V4 row. The
auxiliary weights changed from zero and sampled replay predictions are finite.
`aux_duel_smoke_audit.json` reports numerical health and in-sample fit only.

A separate GPU resume smoke (seed 3110000000) restored the head, Adam and replay
and advanced step 2 to step 3. The first attempt failed before gameplay because
this CLI loads `config.yaml` from the resume directory; adding that required file
fixed the invocation. Both attempt logs are retained. `aux_duel_resume_smoke_audit.json`
passed. The existing asynchronous logger reports the preceding finalized loss,
so a single resumed update reports zero in the progress line; the saved-checkpoint
audit verifies finite nonzero computed losses and changed auxiliary weights.

GPU compatibility: 64 Sweep-v1 mirror games at seed 3060000000, workers 4/cohort 8,
matched the prior native GPU CSV byte for byte, SHA256
`1aa4cca85ad9bea11d48dfe7ba9c17d45128005626a35f021d274fee77c84316`.
The same known 2/32 unbatched-reference margin differences and maximum probability
difference 2.98023e-6 remain. No exact cross-batch/CPU trajectory equivalence claim.

Frozen `aux_duel_selfplay_plan.json` records 223 source/config/binary/model/audit
artifacts. Starting weights are exactly the earlier untrained 384-wide V4 Sweep-v1
expansion, with five identical migrated historical SP10 policies. Standard trainer:
TD-lambda 0.95/BCE plus 0.25 times mean six-column MSE, fresh Adam 1e-5, temperature
0.001, historical probability 0.2, 1M replay, batch 8192, 0.041 updates/game,
24 workers/3 coordinators/2048 active games. Combined loss is not comparable with
older BCE-only loss logs. No custom feature-training pipeline.

Fixed run: 10000 updates, seed 3120000000. Screens: 16384 CUDA games each for steps
2000 and 10000, seeds 3130000000 and 3140000000, workers 12/cohort 16. Select higher
score (earlier step breaks ties). A selected 95% lower bound above 50% triggers
100000 fresh CUDA games at seed 3160000000. Success requires the independent
confirmation's two-sided 99% lower bound above 50% against Sweep-v1. Audit sampling
uses separate diagnostic seeds 3150000000+step; it is not a gameplay screen.

Training started as PID 3830068 (exec session 32247). The registered driver watches
that exact command, verifies completion and frozen files, then runs checkpoint
health audits and serial fixed evaluations. The consolidated report updater now
includes this experiment. No full-run strength result or serving change yet.

##### Auxiliary terminal column supervision completed: no demonstrated gain

Step 2000: 8159 wins, 8221 losses, 4 draws in 16384 games; score 49.8108%, 95% CI 49.0453–50.5763%, 99% CI 48.8047–50.8169%.

Step 10000: 8114 wins, 8268 losses, 2 draws in 16384 games; score 49.5300%, 95% CI 48.7645–50.2956%, 99% CI 48.5239–50.5361%.

Standard training completed 10000 updates and 244119 games, final reported throughput 163.216 games/sec. Both checkpoint/replay audits and raw-game audits passed. The fixed rule selected step 2000, but its confirmation gate failed, so no independent 100000-game test ran. No promotion or serving change.

At step 10000, all 1M replay rows had valid primary and auxiliary labels. On 8192 sampled training rows, auxiliary MSE was 0.0224304 versus 0.0495433 for zero predictions, and primary BCE was 0.4792675. These are in-sample fit diagnostics; the head learned, but no gameplay gain was demonstrated. Frozen artifacts were verified and copied to `frozen_aux_duel_artifacts/`, indexed by `aux_duel_frozen_archive.json`. The Sweep-v1 strength objective remains unfulfilled.

##### Structured column/duel residual: prototype being built

The auxiliary target run is closed. The next larger mechanism is shared game
structure, following the deferred `24_structured_encoder_next_avenue.md` proposal.
This prototype retains every existing V4 feature and the original MLP, and adds a
zero-output residual logit branch: a shared 83→64→32 player-column tower, a shared
139→64→32 duel tower, and a 212→128→1 ordered global mixer. GELU activations avoid
introducing another bank of hard-dead ReLUs. Each player-column keeps its 13 rows
in fixed order, cell features and DP groups B.1/C/E/F/G; each duel pairs self and
opponent tokens with B.2/H/I. Coefficient and six-way column identity condition
shared processing, preserving different column placement rules. D and global I
also enter the match mixer. No new tensor features or changed DP calculations.

The new final correction weights/bias start at exactly zero; migration copies
all existing MLP parameters exactly. Unlike the previous generic width increase,
this tests whether sharing column arithmetic generalizes better across the board.
It is a residual architecture experiment, not a full replacement of the original
MLP or the complete factorial study suggested in the old design note.

New build directory `build-column-residual` (V4 enabled, auxiliary replay disabled).
Implementation and tests are in progress; no new training or strength result yet.
Before launching standard self-play, require packed-feature mapping checks,
parent identity, gradient flow, inference cloning/checkpoint resume, and GPU
compatibility/throughput smoke tests. The intended training retains historical
opponents and the established pipeline. The full recipe and strength seeds are
not registered yet; they will be frozen after integration validation.

##### Shared column/duel residual experiment validated, registered and launched

The structured residual adds 45889 parameters to the 811009-parameter V4-expanded
parent. It uses existing features only and keeps the full flat branch trainable.
`add_column_residual_1v1` copied the parent and five historical policies exactly;
all six migrations had zero prediction differences over 8192 saved V4 states.
The output correction is initialized to zero. Migration evidence is in
`column_residual_migrations.json` and per-checkpoint `.migration.json` files.

Final validation: 52 model tests and 6 config tests passed. This includes every
packed player-column/duel feature offset, gradient propagation into the shared
column tower, parent identity, inference cloning, checkpoint weights and exact
CPU optimizer resume. The first checkpoint test caught a Torch serialization
reserved-name problem (`global`); renaming it `match_mixer` resolved the failure.
The failed test log is retained. An additional guard rejects loading between
column_residual and plain architectures, preventing silent omission of the
correction branch. That guard passed both weights-only and full-resume tests.

GPU smoke (seed 3200000000): two standard self-play updates with forced historical
opponents. All 4096 saved V4 replay rows passed the finite probability-target
checks; replay returned to ordinary version 1 (no auxiliary payload). The residual
head learned nonzero weights and affected predictions. A separate GPU resume
(seed 3205000000) restored the full checkpoint and advanced step 2 to step 3;
`column_residual_resume_smoke_audit.json` passed. As in earlier one-step resumes,
the existing delayed loss logger initially prints zero; saved-model audits check
actual computed predictions rather than interpreting that placeholder as a fit.

Playing-policy integration: 512 CUDA games at seed 3190000000, workers 12/cohort16,
against Sweep-v1, comparing the original V4-expanded parent with its zero-residual
migration. All raw game records were byte-identical, SHA256
`402d415f28e0b001c1eedec43212865627db26a46f630e15cd94f2345d837b57`.
Both runs had 0/32 reference margin mismatches and maximum probability difference
2.26498e-6. Native elapsed 6.63953s, structured elapsed 6.96817s, ratio 1.04950.
This short serial GPU comparison suggests about 5% added inference time on that
workload; it is neither a strength result nor a steady-state training forecast.

Frozen full-run plan: `column_residual_selfplay_plan.json`, 227 hashed artifacts;
seed 3210000000, 10000 updates. Standard TDlambda0.95/BCE, fresh Adam1e-5,
temperature0.001, historical probability0.2,1M replay,batch8192,0.041updates/game,
24 workers/3 coordinators/2048 active games. The original V4 expansion plus the
new zero-output residual is the initial checkpoint; auxiliary loss is disabled.
All historical policy migrations are seeded before training.

Fixed screens: steps 2000 and 10000, 16384 CUDA games each, seeds 3220000000 and
3230000000. Higher score wins selection (earlier checkpoint breaks ties). Only
selected two-sided95% lower bound above 50% triggers 100000 independent CUDA games
at seed 3250000000. Success requires the confirmation's two-sided99% lower bound
above 50% against Sweep-v1. Diagnostics use separate seeds 3240000000+step.

Training launched as PID 3944002 (exec session 69683); verified-command evaluation
driver session 38159 audits the two checkpoints and executes the fixed serial
screens after training. The report updater includes this architecture and its
actual recipe. No full-run strength result, promotion or serving change yet.

##### Structured run: step 2000 and component diagnostic

The registered trainer remains live. Step 2000 saved after 48920 games, reported
156.484 games/sec and BCE 0.485564. All 1M replay probability targets passed the
finite/range checks; 8192 sampled replay states were finite. The structured output
head has nonzero weight norm 0.0115879. No strength screen has run yet.

A standalone read-only diagnostic was compiled against the frozen C++ libraries,
without rebuilding or editing the registered trainer/evaluator. It exports the
initial, updated flat-branch and full-model logits on the existing 8192-state
verification set. Initial decomposition reproduced all three logits exactly.
At step 2000, full prediction change from initialization has RMS 0.00848224 in
probability, while removing the new structured branch changes probability by RMS
0.000277470. Flat-vs-structured logit-change cosine is 0.029775 overall and
-0.047863 in the 52–103-filled-cell band. The structured branch is contributing
much less than the flat branch; there is no strong overall cancellation in this
sample. Small prediction changes can still alter close decisions, so this is not
a strength conclusion. The independent parameter-based Python audit agrees with
the actual C++ residual probability RMS within 3.67e-11.

Evidence: `column_residual_step_2000_live_audit.json`,
`column_residual_step_2000_contributions.json`,
`column_residual_contribution_validation.json`, exported float predictions and
recorded standalone compile/link commands. The current training/evaluation plan
remains unchanged.

##### Reproducibility correction: standard-training CLI seeds were not effective

Read-only source inspection found that `pro_yams_ai --mode train --seed N` parses
N into AppConfig, but the training path never propagates it. Initial self-play
slots use the hard-coded base 0x1234567890ABCDEF plus slot times 6364136223846793005;
replay sampling uses 0xDEADBEEF12345678; opponent sampling uses
0xA5A5A5A5C3C3C3C3. Recycled games derive seeds from cumulative completed games
and training step. Completion order is asynchronous and affects this mapping.

This corrects earlier standard-training entries and frozen plans: their listed
training seed is the CLI argument that was supplied, not an effective independent
training RNG seed. Frozen records are retained as originally registered rather
than silently rewritten. This does not demonstrate the cause of the strength
plateau. The standalone policy_match evaluator explicitly initializes each game
from its registered seed, and the checkpoint migration utilities explicitly seed
Torch; their recorded seed behavior is unaffected. Independent strength-test
samples remain valid.

Evidence: `standard_training_seed_audit.json`, with hashes of main/config/
training/orchestrator/evaluator sources. Keep the live frozen run unchanged;
address seed propagation before registering a future standard-training run.
Another unresolved diagnostic lead is aggregate TD-lambda trace cutting under
temperature0.001: previous notes measured one action's exploration probability,
not trace-cut frequency across whole games. No trace-frequency probe has run.

##### TD trace measurement queued after the structured strength cycle

The current trainer remains unchanged. A standalone diagnostic now uses the
existing SelfPlayOrchestrator, workers, NN inference and training-sample extractor
to measure the aggregate trace-cut mechanism that earlier notes left unresolved.
No model is trained. It uses the frozen V4-expanded Sweep-v1 parent, CUDA inference,
12 workers/one coordinator and up to128 concurrent games. Historical opponents are
excluded in this bounded measurement; that limits interpretation relative to the
full training distribution.

The orchestrator's fixed-seed startup games are discarded. Measured games are
explicitly recycled with the registered seed range, so the newly discovered
standard-training CLI seed issue does not affect this probe. Each measured game
must have156 turns and each reconstructed TDlambda0.95 target must match the
actual standard extractor within1e-12. Synthetic cut/uncut recursion fixtures
passed before registration. The probe retains per-turn CSVs containing exploratory
flags, actual/uncut target values, direct terminal coefficient, weighted backup
horizon and trace span. Hypothetical uncut labels are a diagnostic comparison,
not a claim about the correct off-policy target or a stronger policy.

Frozen plan `td_trace_plan.json`: four-game GPU smoke at seed3265000000, then
512 games at temperature0.001/seed3260000000 and512 at temperature1e-9/seed3270000000.
These are separate samples, not paired game outcomes or strength tests. Source,
binary and parent hashes are fixed. `tools/finish_td_trace_cycle.py` verifies and
waits for the existing structured strength-cycle driver before using the GPU,
and skips further diagnostics if that cycle passes independent confirmation.
The diagnostic is queued (exec session46271); no GPU trace measurement has run yet.
The report updater is being extended to track its status and eventual summaries.

##### Structured training finished; fixed screens underway

The standard trainer completed 10000 updates and244041 games, final reported
155.166 games/sec and BCE0.484956; its launcher exited0. The registered driver
then began the step2000 screen, followed by step10000 and the unchanged conditional
confirmation. No completed strength result is available at this entry.

The final checkpoint's actual C++ contribution diagnostic on8192 held states
shows total probability change from initialization RMS0.0111982; removing the
structured branch changes probability by RMS0.000583920. Flat-vs-structured logit
change cosine is0.186814 overall and0.004872 in the middle52–103-filled-cell band.
The structured contribution roughly doubled since step2000 but remains small
relative to the flat branch; broad cancellation is not supported by this sample.
This diagnoses mechanism only, not decision quality or strength. Evidence:
`column_residual_step_10000_contributions.json` and the raw exported predictions.
The queued trace probe still waits until this strength cycle finishes.

##### Frozen-policy TD trace diagnostic completed

td_trace_smoke: 4 measured games, temperature 0.001, exploratory turns 5.288%, mean weighted backup horizon 9.4667, direct terminal-weight zero in 63.462% of afterstates. All 624 calculated targets matched the standard extractor.

td_trace_standard: 512 measured games, temperature 0.001, exploratory turns 6.463%, mean weighted backup horizon 8.6867, direct terminal-weight zero in 81.915% of afterstates. All 79872 calculated targets matched the standard extractor.

td_trace_near_greedy: 512 measured games, temperature 1e-09, exploratory turns 0.000%, mean weighted backup horizon 17.4368, direct terminal-weight zero in 0.000% of afterstates. All 79872 calculated targets matched the standard extractor.

These frozen expanded-Sweep-v1 self-play diagnostics exclude historical opponents and do not train a model. Per-turn CSVs and phase summaries are retained. Counterfactual uncut labels do not establish the correct off-policy target or stronger play. See `td_trace_cycle.complete.json` and the individual reports.

##### Shared column/duel residual cycle completed: no demonstrated gain

Step 2000: 8176 wins, 8206 losses, 2 draws in 16384 games; score 49.9084%, 95% CI 49.1429–50.6740%, 99% CI 48.9023–50.9146%.

Step 10000: 8098 wins, 8281 losses, 5 draws in 16384 games; score 49.4415%, 95% CI 48.6761–50.2070%, 99% CI 48.4355–50.4475%.

Both raw-record audits and checkpoint-health audits passed. The fixed rule selected step2000, but its confirmation gate failed; no100000-game confirmation ran. No promotion or serving change. The final standalone C++ contribution diagnostic agrees with the separate Python audit within1e-7 RMS probability. This run did not show that the new column/duel branch improves gameplay; its effect remained small relative to changes in the flat branch. The result does not reject every possible structured architecture or training schedule.

Frozen artifacts were verified and archived in `column_residual_frozen_archive.json` / `frozen_column_residual_artifacts/`. The queued trace diagnostic has begun after completion of both screens. Its smoke passed; larger diagnostic samples are still pending at this entry. The Sweep-v1 improvement objective remains unfulfilled.

##### Trace diagnostic interpretation and next controlled test

Both512-game samples passed all79872 standard-target checks each. At temperature
0.001,6.46284% of turns are marked exploratory, and the mean weighted backup
horizon is8.68672 turns. At1e-9 there were no marked exploratory turns and the
mean was17.43676. Under the standard temperature, first52-turn samples have
weighted horizon7.84431 versus19.96548 for nearly greedy play. The actual and
counterfactual uncut targets differ by RMS0.0749325 at the standard temperature.

Direct terminal coefficient is zero for81.9148% of standard-temperature samples,
including99.8235% in the first52 turns. This does NOT mean those states never learn
from outcomes: bootstrapped values can propagate outcome information indirectly
across training updates. It measures this particular finite trajectory target's
explicit terminal coefficient. The diagnostic is frozen self-play without the
historical pool, so its rates are not claimed as exact rates of the online mix.
No causal explanation of the plateau or stronger policy is established yet.

The independent CSV audit passed160368 turn records (including the four-game
smoke), checking game IDs/seeds, per-game alternating actors, trace recursions
and aggregate statistics. Its initial seat check incorrectly assumed player0
always starts; the engine randomizes the first actor. Correcting that audit
assumption resolved it; recorded game data and standard-target checks were
unchanged. Evidence: `td_trace_csv_audit.json`. Completed diagnostic artifacts
were verified and archived through `td_trace_frozen_archive.json` before future
source edits.

Next controlled mechanism: nearly greedy TDlambda self-play to avoid the hard
exploration-triggered trace cuts, retaining20% historical opponents for diversity.
This changes both exploration and resulting trace lengths; it is not a pure
causal isolation of trace cutting. Use the standard trainer and the original
V4-expanded Sweep-v1 parent, rather than the unsuccessful structured checkpoint.
First fix actual seed propagation, then validate and freeze a fresh bounded run.
No new training has launched at this entry.

##### Standard-training seed propagation implemented; validation in progress

After archiving both completed cycles, added an optional `training.seed` to the
existing trainer. In train mode, CLI `--seed` now sets that field; YAML load/save
preserves it, including zero. The seed reaches initial game creation, recycled
game creation, replay sampling and opponent sampling through deterministic
SplitMix-derived domains. Seeded game indices continue after the initial pool;
their derivation no longer depends on the training step. The train entry point
also seeds Torch before model initialization. Unset seeds preserve legacy RNG
streams. Other training mechanics are unchanged.

This is seed control, not a claim of bitwise reproducible asynchronous training
or resume. Completion order, GPU numerical behavior and non-persisted live RNG/
game states still limit exact replay of a run. Tests cover CLI routing, saved
resume configs, seeded versus legacy actual initial game coefficients/starting
actors, and domain/repeatability checks. Separate `build-seeded-v4` is compiling;
no seeded full training run has started yet.

Prepared `long_trace_smoke.yaml` and `long_trace_selfplay.yaml`: same V4-expanded
Sweep-v1 parent and standard TDlambda0.95/BCE recipe, with all exploration
 temperatures set to1e-9 and historical-opponent probability0.2 for the eventual
full run. The smoke forces historical probability1.0. Full-run registration and
strength seeds await build/tests/GPU validation.

##### Seeded trainer validated; nearly greedy self-play registered and launched

The separate seeded V4 build passed 52 model tests, 42 self-play tests and 10
config tests. The new config test initially lacked its gtest include; that build
failure was corrected before validation. Seeded and legacy actual initial game
states match their expected RNG streams. The GPU evaluator reproduced all 512
previously recorded native V4-parent-versus-Sweep-v1 game rows byte for byte
(seed 3190000000, 12 workers, cohort 16; CSV SHA256
`402d415f28e0b001c1eedec43212865627db26a46f630e15cd94f2345d837b57`).

The standard CUDA training smoke completed two updates and 51 games. Its 4096-row
V4 replay has finite probability targets in [0,1], and saved configs retain seed
3280000000 and temperature 1e-9. Historical probability was forced to 1.0;
after the 16 initial learner-only games, reduced replay row counts also agree
with excluding the historical player's samples.

The first resume smoke failed before training because a partial `--config`
replaced the saved config with defaults, producing a 256/384 width mismatch.
This pre-existing loader behavior contradicted its documented overlay semantics.
Fixed the loader to preserve omitted saved fields, including seed and pinned
training/student tensor layouts. The regression test covers that case. The same
resume command then loaded model, optimizer and replay and completed update 3,
retaining seed 3280000000 without any CLI seed override. Its replay audit passed.
The reported zero loss at the first post-resume save is the existing deferred
logger placeholder, not a measured zero training loss. The failed attempt and
successful retry logs are both retained.

Evidence: `seeded_v4_validation.json`, `long_trace_smoke_audit.json`,
`long_trace_resume_smoke_audit.json`. The seed fix controls initialization and
training RNG streams; asynchronous scheduling and non-persisted live game/RNG
states still prevent bitwise reproducibility or an exact training resume.
Earlier standard-training CLI seeds remain historically ineffective arguments;
prior frozen plans are not rewritten. Standalone strength evaluation seeds were
already effective, so their independent samples remain valid.

Registered `long_trace_selfplay_plan.json`, execution lock and evaluation protocol
before launch, freezing 330 artifacts. The new run uses the existing trainer,
original V4-expanded Sweep-v1 parent, fresh Adam 1e-5, TDlambda 0.95/BCE, temperature
1e-9, 20% historical opponents, 1M replay and batch 8192. Five historical weights
were copied with verified hashes. Actual training seed: 3290000000. Fixed GPU
screens: 16384 games each at steps 2000 and 10000, seeds 3300000000 and 3310000000.
Select the higher score (earlier step breaks ties); a 95% lower bound above 50%
triggers 100000 independent games at seed 3320000000. Success requires the final
two-sided 99% lower bound above 50% against Sweep-v1.

This experiment changes exploration and resulting trace lengths together; the
seed correction also changes its training streams relative to earlier runs.
It is an absolute strength test, not a paired causal isolation of trace cutting.
The trainer and serial evaluation driver are launched. No new strength result
is available at this entry, and the improvement objective remains unfulfilled.

##### Replay learning signal by game phase (read-only diagnostic)

While the registered nearly greedy run continued, audited 32768 uniformly sampled
rows from the completed V4 DP-duel 10000-update replay using CPU inference only
(two Torch threads; no new gameplay or training). The fixed diagnostic seed is
3330000000. `tools/audit_replay_learning_signal.py` compares that checkpoint and
its original V4-expanded Sweep-v1 parent on the same saved training rows.

Rows were evenly distributed across the three 52-turn phases: 10833 early,
10864 middle and 11071 late. Global progress agrees with the cell-occupancy flags
for every sampled row. Probability changes from the parent have RMS 0.004289
early, 0.009123 middle and 0.013642 late. Thus this particular null experiment
changed early predictions less, despite substantial early-state representation.

Overall soft-label entropy is 0.460355; parent BCE is 0.483727 and updated BCE
0.483439. Excess BCE above those labels' entropy is 0.023372 versus 0.023084.
Early excess BCE changed only from 0.0103903 to 0.0103757. Raw BCE includes the
entropy of the soft targets, so its absolute value is not all reducible fitting
error. Label entropy here is NOT irreducible game-outcome noise or an estimate
of the correct value function. The last phase contributes about 56.7% of the
sum of squared scalar logit derivatives (prediction minus label); this is not
the full shared-network gradient or proof of harmful late-game domination.

These are descriptive training-replay measurements, not held-out calibration,
a causal explanation of the plateau, or evidence of stronger play. They support
checking how much the nearly greedy experiment changes early learning signals;
they do not alter its frozen training or evaluation protocol. Evidence:
`dp_duel_learning_signal.json` and `dp_duel_learning_signal_validation.json`.
The validation also records hashes of the sampled state/target arrays and checks
that phase-weighted BCE reproduces the aggregate result.

##### Nearly greedy run: first saved checkpoint and learning-signal check

The trainer reached 2000 updates and 49376 games, with 1M replay rows, reported
158.322 games/sec, BCE 0.485855 and temperature 1e-9. Training continues toward the
registered 10000 updates; both strength screens remain queued after completion.

Read-only CPU audits sampled 32768 rows from each run's 2000-update replay,
comparing nearly greedy self-play with the earlier standard-temperature V4 run.
The samples and trajectories differ, so this is an unpaired descriptive check.
Early-phase prediction change from the common parent is RMS 0.005573 versus
0.003503; middle-phase change is 0.009923 versus 0.006231. Parent-to-target RMS is
also larger: 0.094702 versus 0.068660 early and 0.108976 versus 0.081015 middle.
That is consistent with a changed learning signal and more movement in early/
middle predictions. It does not establish better targets, generalization or
stronger actions. Effective seed streams also differ from the older run.

Both sampled phase fields match the actual cell-occupancy flags; sampled state
and target hashes are recorded. Evidence: `long_trace_step_2000_learning_signal.json`,
`dp_duel_step_2000_learning_signal.json`, and
`long_trace_step_2000_learning_signal_comparison.json`. The training/evaluation
protocol remains frozen and unchanged. No strength result is available yet.

##### Reconstructed exact-endgame holdout: no large early regression detected

Read-only review confirms SP10's standard self-play used TDlambda 0.95 and
historical probability 0.2, matching those aspects of our feature experiments.
Sweep-v1 itself used 148 outward shells with 400 updates each, a fixed all-horizon
buffer and LR 1e-4. Those recipes and prior sweep results do not prove that a
longer new self-play run would improve strength.

Built `tools/export_exact_sweep_holdout_1v1.cc` as a standalone CPU utility,
leaving frozen application source and binaries unchanged. The first link omitted
the corpus reader's decided-bound dependency; adding it fixed the build. The
utility reconstructs Sweep-v1's exact D1..D7 holdout ordering from the four
original pools and seed 1701. It matches all 1050000 exact training labels,
in order, against the original persisted `sweep_v1/labels.bin`, rather than
assuming that today's shuffle reproduces the old run.

Selected 2048 records per horizon, 14336 total, excluding 367 encountered
canonical states that also occur in the selected training buffers. This shows
that some original record-level holdout candidates duplicated training states;
it does not estimate contamination of the entire original holdout. Related
positions can still share a source game with training. This is a per-position
holdout, not game-disjoint validation. No new games or exact searches were run.
V4 tensors and exact targets are stored once, with input/label horizon and
cell-occupancy checks. Dataset, source, original pools and binary hashes are in
`exact_sweep_holdout_artifact_lock.json`.

CPU inference on the same 14336 rows gives:

| Checkpoint | Mean absolute value error | Mean clipped Bernoulli KL |
| --- | ---: | ---: |
| Sweep-v1 | 0.0177006 | 0.0106644 |
| Original V4-expanded parent | 0.0177006 | 0.0106644 |
| Standard V4 self-play, 2000 updates | 0.0175077 | 0.0106588 |
| Standard V4 self-play, 10000 updates | 0.0174366 | 0.0107757 |
| Nearly greedy self-play, 2000 updates | 0.0177712 | 0.0108526 |

The nearly greedy early checkpoint is slightly worse on these tail metrics,
with no large mean accuracy regression apparent in this sample. No significance
claim is made. The standard V4 run improved MAE slightly despite its null gameplay
result; these measurements must not substitute for strength evaluations.
Evidence: `long_trace_early_exact_holdout_audit.json`, including all horizon rows.
Training reached its 6000-update save during this diagnostic and continues under
the original fixed protocol.

##### Historical pool breadth checked on fixed midgame candidate groups

Source and artifact inspection confirms that original SP10 kept all 20 weight
checkpoints from 25000 through 500000 updates. Our short exploration runs were
seeded with five converted checkpoints from 400000 through 500000, then added
their own saved checkpoints. Historical-game probability remains 0.2, but the
initial pool is narrower. This is a recipe difference, not evidence that it
causes the plateau.

`tools/audit_historical_policy_diversity.py` evaluates all 20 original models and
Sweep-v1 on the existing 2048 midgame roots and their saved legal candidate
sets. It performs CPU inference only; it generates no games and uses no rollout
outcomes for model selection. A robust disagreement requires each model to
prefer its chosen candidate over the other's by more than 1e-5 probability.

Mean pairwise robust disagreement is 17.35% within the recent five and 20.10%
within all twenty. Their maximum pairwise values are 18.46% and 24.61%.
The recent five select multiple candidates on 32.03% of roots; all twenty do so
on 52.15%, but that union metric naturally grows with the number of models.
The pairwise comparison shows a more modest increase. The recent pool is
therefore not nearly identical in this diagnostic; broader history adds some
diversity without establishing a large missing source of it.

These are restricted candidate rankings on Sweep-v1-selected positions, not
complete-policy disagreement, match strength or a causal training comparison.
Evidence: `historical_policy_diversity.json` retains all model/data/script hashes
and per-model disagreement with Sweep-v1. No new historical-pool run is selected
from these diagnostics; await the currently registered strength screens.

##### Nearly greedy TD self-play completed: no demonstrated gain

Training completed 10000 updates and 244497 games, reported 161.629 games/sec,
final BCE 0.481665. Both checkpoint/replay audits and fixed raw-match audits passed.

| Checkpoint | Wins / losses / draws | Score | 95% interval | 99% interval |
| --- | --- | ---: | --- | --- |
| 2000 updates | 8079 / 8303 / 2 | 49.3164% | 48.5509–50.0819% | 48.3103–50.3225% |
| 10000 updates | 8241 / 8139 / 4 | 50.3113% | 49.5458–51.0768% | 49.3052–51.3174% |

The registered rule selected step 10000, but it failed the 95% confirmation gate.
No 100000-game confirmation ran. Longer traces and larger early/middle prediction
changes did not establish a gameplay gain in this run. This does not rule out a
small gain or every possible long-trace recipe. No promotion or serving change.
The current Sweep-v1 improvement objective remains unfulfilled.

The final exact-position holdout audit gives MAE 0.0175002 versus Sweep-v1
0.0177006, and clipped KL 0.0108201 versus 0.0106644. These mixed value metrics
again do not establish strength. See `long_trace_final_exact_holdout_audit.json`.
Frozen source/model/evaluator artifacts were verified and archived in
`long_trace_frozen_archive.json` / `frozen_long_trace_artifacts/` before further
application edits. Raw results and the cycle completion record are retained.

##### User steering for the overnight work

The user authorized continued overnight exploration and explicitly requested
periodic step-backs: examine what produced super-human performance, reason about
how training works for this game, and derive fresh ideas. Preserve that direction
rather than cycling only through small hyperparameter variants. Continue using
the proven trainer and historical opponents for representation/DP experiments,
GPU gameplay inference, fixed independent strength tests and this maintained
report. Super-human performance is the user's observed platform result, not a
new human-strength measurement made during this exploration.

##### Step-back assessment and next substantial hypothesis

What the repository supports: the current strength combines exact within-turn
dice expectimax, precomputed future-score/achievement DPs, a learned long-horizon
win value and historical-opponent self-play. The user reports that additions to
DP features and retaining prior opponents produced their earlier large gains.
Our experiments support a narrower conclusion: none of the new features, extra
capacity, structured residual, auxiliary column targets, chance-corrected MC,
longer traces or bounded lookahead has yet beaten Sweep-v1 with the required
confirmation. Their null results do not prove these directions impossible.

Three constraints guide the next round. First, a 156-turn game concentrates the
primary supervised signal into win/draw/loss, with many TD labels largely reusing
the existing value function. Second, improving average value error is not enough:
the full-game screens remain decisive. Third, the previous auxiliary experiment
shows that merely adding more targets is not a demonstrated solution. We need a
specific way for richer outcome information and the DP arithmetic to influence
how risk is represented while retaining the correct move objective.

Next hypothesis: a DP-conditioned distribution over final signed duel margin.
Use 16 negative/positive margin bins. Existing V4 global mean/variance forecasts
supply an approximate within-sign prior via a mixture of normal distributions;
learn corrections to it from actual final margins. The playing value remains the
sum of positive-bin probabilities. A draw gives half target mass to each of the
two bins beside zero. This exposes margin information during learning while
keeping win probability as the decision criterion.

The initial head is arranged to preserve the parent win logit: normalize the DP
prior separately within negative and positive bins, add the parent's logit only
to the positive group, and initialize learned corrections to zero. This is a
proposal about representation and supervision, not a claim that the normal
approximation models real score tails accurately. The distribution can correct
its approximate prior through training.

A read-only Torch mathematical prototype passed on 8192 saved V4 states: zero
correction preserves base logits exactly; positive-bin mass matches the computed
win probability within the recorded FP32 bound; multinomial gradients are finite.
An independent FP64 algebra check over 1024 states verifies that the gradient
with respect to the base win logit is p-win minus the win indicator, and p-win
minus 0.5 for draws (maximum error 3.25e-19). No model was fitted and no games were
played in this prototype. Evidence: `margin_distribution_math_prototype.json` and
`margin_distribution_loss_algebra.json`.

Implement through the standard trainer, replay, workers and historical-opponent
path. Use a matched ordinary terminal win/loss MC control because terminal margin
classification also changes TD bootstrapping to outcome-only supervision. Both
arms should use the same feature width, initialization, exploration recipe,
historical pool and update budget. Fixed seeds, model identities and strength
protocols will be registered after native tests and GPU integration checks.
No distributional training is running yet. Reassess the mechanism and the larger
strategy after this comparison rather than automatically extending a losing arm.

##### Distributional margin implementation in progress

Implemented an opt-in V4 margin-distribution head, symmetric 16-bin terminal-margin cross entropy, and raw-margin MC targets in the existing self-play trainer. Scalar move evaluation remains win probability. Added checks for draw targets, sign/magnitude boundaries, parent identity, inference probability consistency, checkpoint/Adam resume and configuration round trips. These checks are not yet run. No training or strength result exists for this experiment yet.

The first fresh-build configuration selected an unsupported default host GCC for CUDA; retrying with the previously validated GCC 13 host fixed that issue but exposed incomplete CMake compiler-feature cache state. The failed generated build was moved to `/tmp/pro_yams_margin_failed_config_3340000000`; configuring a clean directory with GCC 13 explicitly. All previous frozen builds remain untouched.

##### Registered matched distributional-margin and terminal-win experiments

Native validation passed: **57 model, 43 self-play and 12 configuration tests**. Six architecture migrations (parent and five historical opponents) preserve predictions exactly on 8,192 V4 states each. The distributional head adds 6,160 playing parameters. On GPU, the converted parent reproduced the 512-game native reference CSV exactly (`402d415f28e0b001c1eedec43212865627db26a46f630e15cd94f2345d837b57`). Both recipes completed two-update standard-pipeline GPU smoke runs with historical opponents forced on. The distributional run resumed model, Adam and raw-margin replay to update 3, retaining its seed and architecture; all three saved replay audits passed. These establish implementation compatibility, not improved strength. See `margin_distribution_native_validation.json`.

The registered paired recipe uses the same initial playing function, V4 features, width 384, Adam 1e-5, temperature .001, historical probability .2, 1M replay, batch 8192, .041 updates/game, 24 CPU workers, three GPU inference coordinators and 2,048 game slots. Each arm runs 10,000 updates. Distributional margins use `margin_mc`/`margin_ce`; the control uses ordinary `mc`/BCE. Both start with the same five SP10 400k–500k historical playing functions and add their own saves. The read-only diversity audit did not justify changing that pool in this comparison.

The distribution head learns sixteen symmetric signed-margin bins, using an approximate DP-derived normal-mixture prior within each sign. Parent win odds are retained at initialization; move selection continues maximizing win probability. A draw contributes half target mass to the bins adjacent to zero. The combined change tests margin labels, distributional architecture and a DP prior together; the control distinguishes it from simply removing TD bootstrap targets. It does not isolate those three components or provide multi-seed training replication.

Training seeds: 3380000000 (distribution), 3390000000 (control). Screens: distribution 3400000000/3410000000; control 3420000000/3430000000, **16,384 GPU games each at updates 2,000 and 10,000**. Select one candidate across all four screens; a 95% lower bound above 50% triggers **one fresh 100,000-game confirmation**, seed 3440000000. Final success requires its two-sided 99% score interval entirely above 50% vs Sweep-v1. Different training seeds and asynchronous trajectories mean this is a matched-recipe comparison, not paired training games. Protocol and source/binary/input hashes were locked before full training in `margin_outcome_experiment_plan.json`.

A serial driver runs both standard training jobs and all registered evaluations, audits saved checkpoint/replay health, refreshes this report every minute, and archives frozen inputs and screened weights. No deployment is part of this experiment.

##### First distributional checkpoint and step-back DP diagnostic

The distributional arm reached **2,000 updates / 48,970 games**, reporting **174.3 games/sec** and cross entropy **1.98998**. A read-only checkpoint/replay audit passed: all 1M margin labels are finite integers (range −71,706 to +71,706), sampled states and weights are finite, and the new head has learned. RMS probability change on the fixed V4 state set is **0.04629**, larger than the earlier feature/trace runs; this is not evidence of better play. The registered full-game screens remain pending until the run completes.

Stepping back through the actual DP implementation confirmed a representational limitation: section raw-score expectation and no-scratch probability are independently maximized, so combining both optima can describe an unattainable joint policy. An independent exact isolated-middle-section recursion measured this on 744 section instances / 153 unique section states from every 64th saved V4 board. It reproduces the dense DP maximum EV within 2.031e-5 and maximum no-scratch probability within 9.452e-7. With an illustrative effective clean bonus of 200, the independently combined envelope exceeds the achievable joint optimum by mean 0.147 raw points (maximum 0.479), and optimizing the joint utility gains mean 0.631 over following the raw-EV policy (maximum 2.262). These middle-section magnitudes are small; they do not justify a new feature run by themselves.

The probe isolates only the SS/LS section, uses its minimum required turns, holds opponent thresholds fixed, and assumes the illustrative section bonus; it is neither full-column clean probability nor game win utility. Correlated saved section counts are descriptive, not population mistake rates. I am extending the same check to the five-row lower section, where score/clean tradeoffs may be larger. Initial probe compilation needed the tensor constants header; the first copied-binary launch lacked executable mode and generated no data. Both were fixed before the completed calculation; the original failed build log and empty launch outputs remain available. An attempted pandas summary was replaced by standard CSV/NumPy because pandas is unavailable.

The lower-section follow-up also completed: **925 sampled section instances / 325 unique states**. Independent recurrence agrees with dense DP maximum EV within 0.000115 and no-scratch probability within 3.725e-7. At effective bonus 200 the unattainable-envelope excess is mean **0.01136** raw points (maximum **0.37286**); the joint policy improves the hypothetical utility over the raw-EV policy by mean **0.00384**, maximum **0.30063**. Both probes passed separate numerical checks: objective maxima, monotonic clean probability when its bonus rises, repeated-state identity and finite outputs. These small restricted-model magnitudes argue against spending a feature-training run on the middle/lower inconsistency alone. They do not bound whole-game losses or discrepancies at different opportunity budgets. The next read-only probe targets the upper section near its 60-point threshold, with at most three empty cells to keep the exact recursion cheap.

The targeted upper-section probe completed on **260 section instances / 237 unique states** (one to three empty upper cells, sum below 60). It reproduces dense-DP raw EV within 0.000159 and threshold probability within 2.477e-6. At effective bonus 200, combining separately optimal EV/clean probability overstates the joint optimum by mean **0.10277** raw points (maximum **1.90999**); optimizing the joint objective instead of raw EV gains mean **0.22637**, maximum **4.84614** in that hypothetical utility. The median gap and utility gain are zero. The upper probe is deliberately targeted, includes sections whose other cells may already rule out a full clean column, and freezes cross-player thresholds. It therefore supplies examples of a tradeoff, not estimates of actual game loss.

**Step-back conclusion:** the independently optimized DP descriptors are real approximations, but these restricted calculations do not show a large missing advantage worth prioritizing as another small feature patch. This narrows the search. Exact within-turn dice DP already handles substantial tactical computation; the larger remaining questions concern whole-board allocation, opponent-dependent score thresholds and learning reliable consequences of alternative actions. Recent low-loss or changed-prediction results repeatedly failed to establish stronger play. The active distributional-margin/control experiment tests a more substantial change to the information learned from each complete game. If it also ties, its null should shift attention toward policy-dependent full-column/whole-board forecasts or better alternative-action supervision, rather than another adjustment to the same scalar bootstrap recipe. None of these follow-ups has a registered strength claim yet.

Both standard-pipeline training arms and all evaluation/selection settings remain frozen. Latest distributional save: **4,000 updates / 97,751 games**, **174.46 games/sec**, CE **1.9616**. All three section probes, their independent analyses and source/binary/input evidence were archived with **33 verified artifacts** in `section_policy_consistency_frozen_archive.json`.

##### Native loss decomposition while the outcome experiment runs

The actual C++ distributional model was evaluated on **32,768 uniformly sampled rows of the saved update-2,000 replay**, seed **3460000000**, without training or gameplay. Native scalar win probabilities agree with the positive-bin probability sum within 2.981e-7. Full margin cross entropy was decomposed exactly into sign (win/loss) cross entropy plus conditional magnitude cross entropy, including half-mass draw labels. Input/target/row-index hashes, native outputs and an executable/source archive are retained in `margin_learning_signal.json` and `margin_learning_frozen_archive.json`.

| Model on the same old training-replay sample | Full margin CE | Win/loss BCE | Conditional magnitude CE |
| --- | ---: | ---: | ---: |
| Initial parent + zero distribution correction | 2.255525 | 0.466489 | 1.789037 |
| Update 2,000 | 1.991141 | 0.466123 | 1.525018 |
| Update 4,000 | 1.985137 | 0.466426 | 1.518711 |

Most of the observed loss reduction concerns margin magnitude; sign prediction changes little in aggregate. Phase-specific changes are mixed. This is fit to an earlier **training** replay, not independent calibration or gameplay strength, and does not establish why the policy will win or lose. It cautions against reading the large full-CE decline as a comparable improvement in win prediction. The registered strength screens and joint selection remain unchanged. Training has reached **6,000 updates / 146,526 games**, **174.06 games/sec**, CE **1.96073**.

Another substantial follow-up to consider if both outcome arms fail is standard-pipeline best-response training against a genuinely frozen strong opponent, with outcome-only targets. Current self-play changes both players as the learner changes, and the historical opponent itself is sampled at checkpoint refreshes; the five-model pool is not five simultaneously active opponents. A fixed-opponent experiment would stabilize the transition policy and ask whether the learner can discover and retain a useful response to Sweep-v1. It would require additional cross-play against other strong frozen policies before claiming broad playing improvement. This is an unregistered follow-up idea, not a running job or a proven diagnosis. Core source and current experiment settings remain frozen.

##### Distributional checkpoint accuracy on the exact position holdout

Native C++ forward outputs were also checked against the existing reconstructed **14,336-position exact D1–D7 holdout** (2,048 positions per horizon). Parent identity is preserved: initial MAE **0.0177005742631**, KL **0.0106644183284**, matching the prior native-compatible V4-parent result. Update 2,000 has MAE **0.0198642120441**, KL **0.0149521433059**; update 4,000 has MAE **0.0204864515691**, KL **0.0158459089369**. Both aggregate metrics worsen. The target is exact optimal-play value, while the new replay supervises outcomes under evolving imperfect policies; these are different target distributions. Neither discrepancy alone establishes the direction of full-game strength.

This holdout is position-disjoint from the original Sweep exact training set, not game-disjoint, and was reconstructed/validated before the distributional experiment. No tuning decision or checkpoint selection was made from these diagnostics; full-game protocol remains fixed. Evidence is in `margin_early_exact_holdout_audit.json` and `margin_exact_frozen_archive.json`. It shows why retaining and rechecking the earlier exact-value foundation matters when trying a new training objective.

Distributional training finished normally at **10,000 updates / 244,087 games**, reported **172.75 games/sec**, CE **1.98895**. The native final checkpoint also worsens exact-holdout aggregate accuracy relative to the parent: MAE **0.0208796952499**, KL **0.0155803202025** (parent 0.0177005742631 / 0.0106644183284). Final native outputs and input/source/weight evidence are retained in `margin_final_exact_holdout_audit.json` and `margin_final_exact_frozen_archive.json`. The serial driver has transitioned to the registered 16,384-game CUDA screens; no partial result is used for selection or stopping. The outcome-MC control remains queued after these two screens.

##### Distributional strength screens: large regression; MC control now running

Both predeclared distributional screens completed and passed raw-record/protocol audits:

| Distributional checkpoint | Games vs Sweep-v1 | W / L / D | Score | Two-sided 99% interval |
| --- | ---: | --- | ---: | --- |
| 2,000 updates | 16,384 | 6,504 / 9,879 / 1 | **39.7003%** | **38.7157–40.6849%** |
| 10,000 updates | 16,384 | 6,430 / 9,952 / 2 | **39.2517%** | **38.2691–40.2343%** |

This distributional recipe clearly regresses and neither checkpoint passes the confirmation gate. Joint selection remains pending until the ordinary outcome-MC control completes; it started automatically as PID 4088194 with training seed 3390000000. No weights were promoted or deployed.

Given the size of the loss, the terminal target path was rechecked: both normal and fallback terminal placement paths set `final_duel_margin` from `get_game_result`, then derive `result` directly from the same margin's sign. The extractor flips that margin by the recorded acting player. The earlier draw/bin-boundary and native forward/sign-mass tests passed. There is no observed sign reversal explaining this result.

An exploratory read-only flat-subnetwork reconstruction on the same 32,768 old replay sample gives update-2,000 flat-only BCE **0.472863**, versus **0.466123** with the full head; full-versus-flat probability RMS difference is **0.05996**. Removing the head changes calibration, so a head ablation must be evaluated rather than assumed to restore strength. A native offline conversion tool is being prepared to isolate that question, without changing the running control or frozen source. No ablation gameplay result exists yet.

The native flat-head ablation was created at `checkpoints/exploration_1v1/margin_flat_ablation/step_2000`: all **811,009 trained flat-network parameters** are preserved, and the **6,160 distribution-head parameters** are removed. It exactly reproduces the source checkpoint's flat-network probabilities on **8,192** saved V4 states and survives native checkpoint reload. This intentionally changes the playing function; it does not preserve the full distributional model. Migration seed 3480000000 controls discarded initialization only. On the same exact position holdout, this flat-only network has MAE **0.020015338299**, KL **0.016059792661**. No gameplay screen or promotion is claimed; the candidate is prepared for a diagnostic after the matched control experiment. Conversion evidence and weights are frozen in `margin_flat_ablation_preparation_archive.json`. The source-level sign/target re-audit is in `margin_target_semantics_reaudit.json`.

##### Registered one diagnostic gameplay ablation after the matched control

A single **4,096-game CUDA screen** is registered for the preserved flat subnetwork from distributional update 2,000, seed **3470000000**. This is a post-result diagnostic chosen to isolate the large distribution-head regression, not a pretraining arm or part of the earlier four-screen joint selection. The source checkpoint was the less poor of the two full-head screens. No retraining, averaging or additional head settings are searched.

The new driver verifies and waits for the already-live matched-outcome driver PID 4081193; it requires normal completion before using the GPU. If that preceding experiment independently confirms an improvement, the ablation is skipped. Otherwise it runs the fixed screen. An unexpectedly strong screen with its 95% lower bound above 50% triggers one independent **100,000-game confirmation**, seed **3490000000**, with the usual two-sided 99% lower-bound success criterion. No promotion follows a diagnostic screen alone. Plan and executable/script/weight hashes are locked and archived in `margin_flat_ablation_plan.json` and `margin_flat_ablation_protocol_archive.json`.

##### Isolated preparation for a fixed-opponent standard-training experiment

While the matched control continues, a copy of the current standard trainer was made at `/tmp/pro_yams_fixed_opponent_src`; original `src/`, `tests/`, `proto/` and `CMakeLists.txt` hashes were verified unchanged. The copy adds a YAML `fixed_opponent_checkpoint` option. When enabled, the configured model is loaded once, and checkpoint refreshes retain it as the opponent. Invalid/missing fixed models fail visibly before collecting games; the existing historical-rotation path remains the default. The option round-trips through saved configs and validates its probability/path. The initial game cohort keeps the existing self-play initialization; the fixed opponent applies to recycled games. This qualification matters when describing the eventual experiment.

The isolated build is `build-fixed-opponent`, with the same V4/GCC13/CUDA toolchain. Configuration succeeded; compilation and added tests are in progress. A reviewable patch is saved at `logs/exploration_1v1/fixed_opponent_isolated_changes.patch`. No fixed-opponent training run, choice of full recipe, gameplay result or merge back into the working source has occurred. This preparation allows us to test a stable transition opponent through the proven pipeline if the active experiments do not deliver an improvement; it does not establish that changing opponents caused the plateau.

The isolated fixed-opponent build completed. **All 14 configuration tests** passed, plus **three focused training-loop checks**: legacy training still runs, a missing explicit opponent fails before any self-play game is collected, and zero opponent probability cannot silently disable an explicitly fixed model. The new loader logs its explicit checkpoint once, enabling the GPU smoke test to verify that checkpoint refreshes do not rotate it. Snapshot and source hashes are retained in `fixed_opponent_isolated_validation.json`; original working-source hashes still match the running experiment. GPU identity, fixed-opponent gameplay/replay checks and save/resume validation are pending behind the registered control and ablation.

The ordinary outcome-MC control completed **10,000 updates / 244,337 games**, reporting **182.65 games/sec**, BCE **0.48501**. Its earlier update-2,000 exact-holdout audit has MAE **0.0179193868553**, KL **0.0114360973977**, a smaller degradation than the distributional arm; this is not a strength result. Registered gameplay screens now determine whether either outcome-trained candidate improves over Sweep-v1.

Fixed-opponent GPU validation is now registered and queued behind the verified head-ablation driver. It checks 512 native identity games using the existing seed-3190000000 reference, then a two-update greedy MC-control smoke run (seed **3500000000**) and a full resume to update 3. The smoke checkpoint directory will contain a deliberately incompatible historical architecture; the explicit fixed opponent must override that directory. The replay audit checks that post-initial-cohort games exclude the historical seat, using complete 78-row versus 156-row trajectories, and that the fixed model loads exactly once per process. Inputs, isolated source and binaries are frozen in `fixed_opponent_gpu_validation_plan.json`. No long training recipe is registered yet.

##### Matched outcome experiment completed: both recipes regress

The final ordinary-MC screen scored **48.6389%** vs Sweep-v1, **7,968 wins / 8,414 losses / 2 draws** in 16,384 games; 99% interval **47.6331–49.6447%**. Its 2,000-update screen was **47.1161%**, 99% interval **46.1116–48.1206%**. Both ordinary-MC checkpoints regress, though less than the distributional checkpoints. The predeclared joint selection chose ordinary MC at 10,000 updates; its 95% lower bound did not pass 50%. **No confirmation ran; seed 3440000000 remains unused. No candidate was promoted.**

After completing both training runs and all four audited screens, the original driver failed during archival because joining an absolute source path discarded the archive directory, producing `SameFileError` before copying that source. The original sources and completed game records were not overwritten. The dependent ablation driver correctly stopped because it could not find a normal completion record; the newly queued validation driver likewise exited before starting any sample because its predecessor was no longer live. Host process inspection confirmed all those research drivers had stopped and no research CUDA process remained.

`finalize_margin_outcome_cycle.py` independently rechecked the frozen input hashes, completed training artifacts, all raw match metadata, regenerated all four analyses, and reproduced the registered selection. It normalized source paths beneath the archive root, verified **384 archived artifacts**, and wrote the recovered completion records. **No training or completed gameplay was rerun.** Original failed logs remain intact. The recovery script is archived with the evidence.

`recover_margin_followups.py` now continues the original untouched head-ablation and fixed-opponent-validation samples, with their original seeds, sizes, models and gates. It verifies the old driver PIDs are absent, checks both frozen plans and refuses any sample with an existing command record. The only changed execution detail is resuming after verified completed predecessors instead of waiting for PIDs that had already exited. Recovery is recorded in `margin_followups_recovery.lock.json` and its driver log.

##### Head ablation failed; fixed-opponent implementation validated and integrated

The preserved flat subnetwork scored **33.6182%** vs Sweep-v1: **1,376 wins / 2,718 losses / 2 draws**, 4,096 games, 99% interval **31.7172–35.5192%**. No confirmation ran; seed 3490000000 remains unused. Removing the distribution head therefore does not recover strength. This ablation and the replay-loss check show substantial co-adaptation of the trained backbone and correction head; the full recipe, not only the added inference term in isolation, needs to be judged. The distributional and ordinary-MC recipes tested here are both rejected as upgrades.

Fixed-opponent GPU validation completed successfully using the original registered samples. Native 512-game baseline identity exactly matches the existing reference CSV. The two-update MC-control smoke generated **55 complete games** and **5,538 replay rows**: 16 initial self-play games plus 39 recycled games with the historical seat excluded. All data are finite, and corrected targets outside [0,1] remain unclipped (6.16% of rows; range −0.14782 to 1.43507). The fixed model loaded exactly once despite per-update checkpoints and an incompatible historical-architecture fixture in the output directory. Full resume to update 3 retained model/Adam/replay/config and seed 3500000000, producing 84 accumulated complete replay games / 9,048 rows. Its final printed loss 0 is the existing deferred first-resume logging placeholder, not a measured zero training error.

All preceding research processes were verified terminal. The follow-up evidence was archived with **401 verified artifacts** in `margin_followups_frozen_archive.json`. The **eight validated files** for the fixed-opponent option were then copied from the isolated source into the working tree, after checking every original-source hash against the isolation manifest. Integration is recorded in `fixed_opponent_source_integration.json`. The already validated `build-fixed-opponent` binary is built from exactly those source contents; the source copy remains under `/tmp` and is archived. Live inference binaries and serving weights were not rebuilt or changed. No full fixed-opponent run has started yet.

#### 2026-09-05T22:07:16.819176+00:00 — Registered fixed-opponent best-response experiment

Taking stock: DP risk features, added capacity, column structure, longer TD traces and midgame rollout fitting have not produced an independently confirmed gain over Sweep-v1. The matched terminal-outcome runs regressed, especially the margin-distribution model. Lower fitted loss therefore remains a poor guide to playing strength. The historical gains suggest we should examine the relationship between accurate mathematical targets, opponent stability and policy improvement, rather than repeat small feature sweeps.

The next full run uses the established GPU self-play trainer with a frozen Sweep-v1 opponent, greedy chance-corrected terminal outcomes and sigmoid MSE. The opt-in opponent setting passed config, training, 512-game identity and GPU smoke/resume checks before integration. Initial learner and opponent share the function-preserving V4-expanded Sweep policy. Fresh Adam uses 1e-5; batch 8192, 1M replay, 10,000 updates. The update/game ratio is 0.041*78/140.4 to preserve expected updates per learner sample when historical games increase from 20% to 100%. The original 2048-game initial cohort still uses self-play; recycled games use the explicit fixed checkpoint.

This tests a combined practical recipe, not a clean causal test of opponent freezing, because greedy corrected returns also differ from the recent ordinary MC control. Training seed 3510000000; two fixed 16,384-game screens at updates 2000 and 10000 use seeds 3520000000 and 3530000000. Highest score wins selection, earlier step breaks ties. A 95% lower bound above 50% triggers one independent 100,000-game confirmation, seed 3540000000. If its 99% lower bound exceeds 50%, two fixed 16,384-game crossplay screens follow against SP10-500k and Sweep-v2s3, seeds 3550000000 and 3560000000. Any clear loss (99% upper bound below 50%) prevents treating the result as a general improvement. Passing these checks would not establish universal improvement or noninferiority.

Registered source/config/binary/model hashes and all gates: `logs/exploration_1v1/fixed_opponent_experiment_plan.json`. Build `build-fixed-opponent` is now frozen. The driver refreshes this report once per minute while children run and archives inputs/results after completion. No live serving changes.

#### 2026-09-05T22:17:25.707429+00:00 — Step back: what the historical gains actually imply

Re-read the original DP tensor design, SP10 recipe, commit b8226cc (DP heuristic and historical-opponent integration), and the completed sweep results. The historical evidence supports the importance of useful mathematical structure and diverse opponents, but these historical commits changed multiple things and do not provide isolated causal effect sizes for individual components. The sweep record is especially instructive: the first pass preserved all horizons, while repeated passes progressively lost strength despite improved fitted accuracy.

A qualification to the older fixed-point explanation: terminal Monte Carlo outcomes are real observations under the continuation policy; they do not merely copy the critic opinion. With adequate action coverage and accurate policy evaluation, greedy policy improvement can progress. In this implementation each ordinary trajectory stores only the played afterstate. Rejected alternatives are evaluated by the network but generally do not receive a direct outcome label at that root. Thus poor alternative coverage and noisy comparative targets remain plausible bottlenecks; neither is established as the sole cause.

Two read-only diagnostics reused the already audited 2048 training and 256 validation midgame roots, retaining all raw-artifact hashes. Both splits had been used previously, so these are retrospective evidence, not fresh confirmation. The metadata-group audit grouped alternatives by row, column, scratch status, coefficient change, phase and NN gap, averaging siblings within each source game before computing uncertainty. No relative-value-bias group had a same-direction family-adjusted interval excluding zero in both splits. There is no supported simple instruction such as always scratch a particular category. See `logs/exploration_1v1/midgame_action_bias.json`.

The stronger diagnostic cross-fitted the rollout move selector: even/odd trials formed disjoint selection/evaluation halves, preserving common chance seeds across actions; both directions were averaged within each source-game cluster. Budgets and two rules were recorded before calculation. The 99% normal cluster intervals were Bonferroni-adjusted across all 14 displayed means. Selecting the highest corrected rollout mean with 32 trials/action lost **0.3111 percentage points** of local win probability on the 2048-root set, family interval **[-0.4711,-0.1510] pp**; the 256-root set lost **0.5804 pp**, interval **[-0.8742,-0.2867] pp**. At 64 trials/action on the smaller set the estimate was **-0.2731 pp**, interval **[-0.5582,+0.0121] pp**. A rule requiring the selected paired 95% lower bound above zero avoided clear losses, but none of its budgets demonstrated a positive local effect.

This shows that cheaply choosing the apparent rollout winner was not a demonstrated stronger teacher on these candidate sets, even after chance correction. The previous NN experiment fitted cardinal values rather than directly copying these winners, so this diagnostic does not prove its failure mechanism. It does explain why lower rollout fitting loss or optimistic same-sample action gains are insufficient. Local effects under frozen continuation also cannot be summed into full-game gains without accounting for changed visitation. See `logs/exploration_1v1/midgame_teacher_crossfit.json` and its plan. Source/results archived under `frozen_midgame_retrospective_diagnostics`.

A concrete next direction, pending the fixed-opponent result, is broad online supervision of counterfactual decisions through the standard training pipeline: make at most one legal near-greedy placement intervention in a game, then resume greedy continuation and learn from its real corrected outcome. Drop pre-intervention samples so future exploratory decisions cannot bias a greedy return target; the intervention afterstate excludes its own turn control by definition. This differs from adding temperature throughout the game and from spending many trials on only a few thousand frozen roots. It needs explicit legality/Lucky-Yams/Turbo checks, replay phase-composition control and fresh fixed gameplay evaluation before any strength claim. This is a design lead, not an implemented or scheduled training arm. No new DP feature will bypass the established training pipeline.

##### Fixed-opponent first saved milestone — 2026-09-05T22:20:13.769692+00:00

Update 2000 saved normally: 88,349 completed games, 1M replay rows, reported 187.644 games/sec, MSE 0.0154169, learning rate 1e-5 and zero temperature. Host inspection verified the training process and CUDA utilization around 96–97%. These are health/progress measurements only. The registered driver completes the 10,000-update run before its two fixed checkpoint screens; no strength result yet.

#### 2026-09-05T22:33:02.777260+00:00 — Regularized rollout teacher and counterfactual-start implementation

A single fixed covariance-aware teacher combined centered NN predictions with corrected rollout means. Its prior error variance was estimated only from the 2048 training roots after subtracting sampling covariance (tau squared 0.0001326758). Selection used 64 trials/action from one half of each old validation root; the other 64 judged the choice, then the halves were reversed and averaged within source game. The estimated local gain was **-0.0470 pp**, 99% interval **[-0.1894,+0.0953] pp**, with 27.15% of fold decisions changed. It did not demonstrate a stronger teacher. This was one estimator and budget, not a validation-tuned sweep. Both datasets were used earlier, so this remains retrospective evidence. Finite-value, centering, common-offset and limiting-case checks passed. Files: `midgame_shrinkage_teacher_plan.json`, `midgame_shrinkage_teacher.json`; source/results archived in `frozen_midgame_shrinkage_diagnostic`.

Implemented an opt-in counterfactual-start path in a **separate, not-yet-integrated source copy** `/tmp/pro_yams_counterfactual_src`, building into `build-counterfactual-start`. The registered fixed-opponent source/binaries remain unchanged. An enabled game samples a midgame threshold in 32..124 filled cells, then may replace one learner final-roll placement by one of up to three legal alternatives within a fixed NN value gap. Lucky first rolls, Turbo final-roll placements and historical-opponent turns are excluded. The intervention afterstate and subsequent greedy suffix receive ordinary chance-corrected outcome labels; earlier rows are discarded. Optional exact copies of the root row set its loss weight, not its independent sample count. A per-game collection log supports replay accounting. Defaults disable the feature and preserve RNG consumption.

Added exact branched-game target-mean checks for both seats, prefix/control rejection checks, legal-placement/actual-score checks, one-intervention enforcement, disabled RNG identity and config validation/roundtrip checks. Build and integration verification are still in progress; no full counterfactual training is registered. GPU smoke/resume configs and a replay auditor are prepared. The initial isolated configure failed on the existing yaml-cpp minimum CMake policy; a recorded retry added `CMAKE_POLICY_VERSION_MINIMUM=3.5` without editing the dependency.

The fixed-opponent run has saved update 6000: 263,959 games, 190.679 games/sec, MSE 0.0159959. The process was reverified live; no strength result yet.

##### Counterfactual native checks passed; GPU validation queued — 2026-09-05T22:40:32.272814+00:00

The isolated build completed and **16 config tests plus 48 self-play tests passed**. The latter include independent branched-game target-mean checks for both seats, discarding an invalid prefix/root control, retaining historical future controls, actual-engine legal placement/score checks over 64 prepared games, one-intervention enforcement, historical-seat/earlier-roll exclusions and disabled RNG identity. Source snapshot and hashes: `counterfactual_isolated_validation.json`; reviewable diff: `counterfactual_isolated_changes.patch`. All main-worktree source hashes still match the baseline used for the copy. These changes are not integrated yet.

`counterfactual_validation_plan.json` freezes the isolated source/binaries and two GPU smoke configurations. The verified driver waits for the complete fixed-opponent strength cycle, then checks 512-game initial GPU identity (canonical seed 3190000000), a two-update standard training run (seed 3600000000), and a full resume to update 3 without a seed override. Smoke settings force intervention attempts and use 20 root copies so replay accounting can be checked exhaustively; this is not a full training recipe. The auditor verifies every saved feature/target, suffix occupancy, historical-seat exclusion through row strides, duplicate-root identity, total learner rows and resume preservation. No full counterfactual strength run has been scheduled.

Fixed-opponent training saved update **8000**, **351,764 games**, **189.732 games/sec**, MSE **0.0145895**. Host inspection verified both that training process and the queued counterfactual validation driver. No new strength result yet.

##### Fixed-opponent training complete; first strength screen null — 2026-09-05T22:49:35.421421+00:00

Standard training completed normally at **10,000 updates, 439,569 games, 190.224 games/sec**, final printed MSE **0.0141467**. Its loaded fixed opponent was logged exactly once. The 2,000-update checkpoint passed its serialization/numerical audit and scored **8205 W / 8178 L / 1 D** in the registered 16,384-game CUDA screen: **50.0824%**, two-sided 99% interval **[49.0762,51.0886]%**. No demonstrated gain; update 10,000 is still being evaluated.

Prepared, but have not registered or launched, a full counterfactual-start recipe and driver. It retains the fixed-opponent run’s parent, opponent, learning rate, update/game ratio and planned update count, adds intervention attempts in half the games and 20 total copies of each intervention root, and records the changed effective replay mixture. A new read-only replay verifier reconciles full checkpoints, including an evicted prefix, with the per-game collection ledger. Source inspection confirmed that the native ring buffer serializes in chronological order, despite retaining the physical write index in its header. The verifier will be checked on the GPU smoke data before use in a full experiment.

#### 2026-09-05T22:58:27.566973+00:00 — Fixed-opponent result closed; online counterfactual experiment launched

The final fixed-opponent screen completed at **8235 W / 8147 L / 2 D**, **50.2686%** over 16,384 fresh CUDA games, 99% interval **[49.2624,51.2747]%**. It was selected over update 2000 but failed the 95% screen gate, so no 100,000-game confirmation or crossplay ran. Seeds 3540000000, 3550000000 and 3560000000 remain unused. The driver exited normally and archived **388 verified artifacts**. Freezing the opponent with this corrected-outcome recipe did not demonstrate an improvement over Sweep-v1; this does not exclude smaller gains or establish that all fixed-opponent methods fail.

The queued counterfactual GPU validation then completed normally. Initial gameplay matched the canonical 512-game CUDA CSV exactly. The two-update smoke completed **49 games**, intervened in **44**, retained **3790 replay rows** including **836 additional root copies**, and preserved finite targets in [-0.0831924,1.2249670]. Full resume to update 3 retained the seed and recipe and accumulated **78 games / 71 interventions / 6364 rows / 1349 additional root copies**, with targets [-0.2215894,1.2249670]. Every saved feature/target, suffix occupancy, duplicate row and old replay prefix was checked. Native configuration and self-play tests had already passed (16 and 48). The validation archive contains **388 verified artifacts**.

The full-run ledger auditor also passed on the smoke checkpoint and on two small buffers emitted by the actual native serializer after inserting the same smoke rows: capacities **17** (retained duplicated-root tail after eviction of the original root) and **85** (partial learner suffix plus later rows). This checks wraparound accounting before a million-row training replay depends on it. Source, fixtures and results are retained under `counterfactual_replay_wrap_validation.json` and `counterfactual_replay_fixtures`. Both prior archives were reverified before integrating the **16 validated source/test files** into the worktree. The compiled isolated build is byte-consistent with the integrated source; no rebuild was required.

Registered and launched **counterfactual_selfplay_v1** through the standard GPU training binary, starting from the original V4-expanded Sweep-v1 parent against frozen Sweep-v1. Keep fresh Adam 1e-5, 1M replay, batch 8192, 10,000 updates, 0.02277777777777778 updates/game and the established 24-worker/3-coordinator/2048-game setup. Attempt one eligible near-greedy learner placement intervention in 50% of games; maximum NN gap 0.01, top three non-native legal alternatives, 20 total root copies. Learn the intervention afterstate and subsequent greedy suffix, with the prefix excluded. The initial cohort still uses learner self-play. Screens use each saved checkpoint’s ordinary greedy playing policy.

This tests the combined alternative-coverage, suffix selection and root-weighting scheme. It retains the preceding fixed-opponent run’s game/update budget, but changes effective replay weight and phase composition, which will be reported from the ledger. Repeated rows are not additional outcome observations. Training seed **3620000000**; fixed 16,384-game screens at steps 2000/10000 use **3630000000 / 3640000000**. Highest score/earlier-step tie-break; selected 95% lower bound above 50% triggers one independent 100,000-game confirmation, seed **3650000000**, with final 99% lower bound above 50%. A primary pass triggers two fixed crossplay screens, SP10-500k and Sweep-v2s3, seeds **3660000000 / 3670000000**, guarding against clear opponent-specific regressions. The complete source/config/model/binary identities and gates are in `counterfactual_experiment_plan.json`. Build `build-counterfactual-start` is now frozen. No deployment or live-serving changes.

##### Counterfactual collection is active — 2026-09-05T23:02:30.289282+00:00

An immutable early ledger snapshot covers **43,008 completed games** through collection-time update 970. Interventions occurred in **17,285 games (40.19%)**, consistent with 50% attempts followed by eligibility checks. The mean intervention was at **75.11 filled cells**. These games generated **3,165,926 weighted replay rows**, **73.61 per game**; intervention roots and their copies account for **10.92%** of the rows. This verifies that the intended new data path is materially exercised. It is not strength evidence or a completed training checkpoint. Snapshot and hash: `counterfactual_collection_early.csv/.json`. Host inspection verified CUDA training at approximately 97% GPU utilization.

##### Counterfactual saved replay and retrospective choice check — 2026-09-05T23:25:11.585934+00:00

At update 2000 the run saved **88,214 games**, MSE **0.0141437**, and 188.86 games/sec. The early ledger audit reconciled all **1,000,000 retained replay rows** against 6,360,509 inserted rows from those games, including **107,274 retained additional root copies**. There were **35,246 interventions (39.96%)** and 72.10 weighted rows/game. Exact hash-matching prefixes of the growing logs were saved separately; the registered post-training audits will still run. This checks data integrity, not strength.

On the previously used 2048/256 midgame candidate sets, the counterfactual 2000 checkpoint changes **12.94% / 14.45%** of restricted choices relative to Sweep-v1. Old frozen-Sweep rollout outcomes estimate local gains of **-0.0344 / -0.1014 percentage points**, family-adjusted 99% intervals **[-0.0926,+0.0237] / [-0.2465,+0.0437] pp**. No positive effect is demonstrated. The fixed-opponent checkpoints also change decisions without supported positive local effects. These are retrospective limited-action comparisons under a different continuation policy, not fresh gameplay strength measurements or checkpoint-selection criteria. Original raw output is preserved; a companion JSON corrects only a mislabeled 1e-5 threshold key. All 21 early diagnostic artifacts are hash-verified in `counterfactual_early_diagnostics_archive.json`.

Training has since saved update **6000**, **263,824 games**, reported **192.41 games/sec**, MSE **0.0133531**. Host inspection verified the original training process and 99% GPU utilization. The fixed 10,000-update budget and predeclared strength screens remain unchanged.

##### Step back: a concrete cross-column DP feature lead — 2026-09-05T23:31:39.817576+00:00

The existing features expose individual-cell probabilities and relaxed column/section forecasts. A new read-only probe measures the exact probability of achieving a binary scoring objective in the next turn, respecting native legal frontiers, Golden Rule, SS/LS restrictions, Turbo timing and Lucky Yams, with current opponent thresholds frozen. It compares the objective anywhere on the board with the best single-column objective; their difference describes the benefit of keeping multiple scoring options available. This is a one-turn proxy, not full-game win probability. Index-only selection retained every eighth old training root and every second validation root, all candidate siblings: **1280/640 afterstates** from **256/128 roots**. No rollout outcomes were used.

The any-positive-score objective is nearly saturated (mean about 99.6%); actor candidate spans exceed one percentage point at only **4.69% / 3.91%** of roots. The fixed higher objective, scoring at least 80% of that row's maximum, varies more: actor probability is about **53.3% / 53.6%**, with median within-root span **2.05 / 3.31 pp**, and spans above 1 pp at **68.75% / 72.66%** of roots. Its mean anywhere-minus-best-column premium is **8.72 / 8.59 pp**. This supports investigating a representation of scoring flexibility; it does not demonstrate predictive information beyond the existing tensor, a better action rule, or improved strength.

The native 28-query probe costs approximately **621 / 562 microseconds per board** for both objectives and players. A separate binary-mask memoization prototype for the higher objective matched all **17,920 / 8,960** native first-pass queries **exactly**. It needed **2148 / 1190** distinct dice-opportunity keys. Including request construction, first-pass cost was **27.8 / 27.0 microseconds per board** and repeated-corpus warm cost **2.92 / 2.75 microseconds per board**. These are small saved-corpus measurements, not production throughput; a bounded cache and fresh gameplay throughput check are still needed. Constant-objective, probability-range and monotonicity checks passed in the original probe. All sources, binaries, inputs and results are archived in `turn_flexibility_archive.json`. No DP feature has been integrated or trained. Any training arm will use the existing standard pipeline and historical opponents.

##### Counterfactual training complete; V5 preparation isolated — 2026-09-05T23:37:25.194584+00:00

The counterfactual-start run completed **10,000 updates / 439,434 games**, reported **192.607 games/sec**, final MSE **0.0132687**. Its registered update-2000 screen scored **49.3774%** in 16,384 games, 99% interval **[48.3713,50.3836]%**. No improvement is demonstrated. The final checkpoint screen is running; the registered gates remain unchanged.

Prepared a separate source copy `/tmp/pro_yams_turn_flexibility_src` for an opt-in V5 tensor with **16 appended high-score opportunity features**: anywhere, six individual columns, and their flexibility premium, for each canonical player. V1-V4 widths and input prefixes remain explicitly versioned. New feature weights will start at zero with the same hidden architecture. A bounded 8192-entry cache per worker uses complete exact keys including Lucky-Yams rule state. The batch tensor path now requires full legal caches because these features read legal frontiers; that change is isolated and must pass batch/single and native-operator checks, including exhausted sheets, Turbo-only turns, rule toggles and SS/LS constraints. Configuration succeeded and selected native targets are building. This is preparation only: no V5 training is registered, no production changes, and the ongoing counterfactual binary/source hashes remain frozen.

##### Counterfactual cycle complete: no demonstrated gain — 2026-09-05T23:41:03.917805+00:00

The final update-10000 checkpoint scored **8171 W / 8210 L / 3 D**, **49.8810%**, in its independent 16,384-game screen, 99% interval **[48.8749,50.8871]%**. It was the higher of the two fixed screens but failed the 95% promotion gate; no 100k confirmation or field screens ran. Seeds **3650000000 / 3660000000 / 3670000000** remain unused. The driver exited normally, and all **422 archived artifacts** were independently hash-verified. The combined alternative-placement/suffix/root-weighting recipe did not demonstrate an improvement at this budget. This is not evidence that alternative coverage can never help, and does not isolate which of the combined changes mattered. Sweep-v1 remains the target; no independently confirmed improvement over it exists yet.

The isolated V5 implementation passed **44 tensor tests, 57 model tests and 48 self-play tests**. Exports of all **1280/640** selected afterstates preserved the old 1340-feature prefix and batch/single/seat-swap identities exactly. The bounded-cache high-score features matched the earlier native-probability probe within **2.974e-8**, consistent with conversion to float. V5 still needs completed executable builds, configuration checks, initial GPU identity, training/resume validation and actual throughput measurement before registration of any full training run.

#### 2026-09-05T23:53:22.542113+00:00 — V5 scoring-flexibility training registered and launched

The isolated build completed. **44 tensor, 57 model, 48 self-play and 16 config tests passed**. Parent and five historical model expansions preserved existing weights and added zero input weights; the parent had zero CPU FP32/FP64 prediction difference and zero reload difference. Its **512-game CUDA identity CSV exactly matched the canonical hash**. Runtime was 6.760 seconds versus the earlier V4 check's 6.636 seconds, a small non-concurrent workload comparison, not a controlled throughput benchmark.

The two-update GPU smoke completed **49 games / 5070 replay rows**, including **33 historical games**, and verified all finite bounded features/targets and nonzero learned new-feature weights. Resume preserved the old replay byte-for-byte and settings, but its newly selected output directory initially had no historical model files, so it added only self-play games. This was a validation coverage gap, not evidence that the original run's historical opponents disappeared. A separately recorded resume to update 5 explicitly seeded the new directory with the five historical models: it accumulated **123 games / 12090 rows / 91 historical games**, adding **58 historical games** after resume, and passed the same replay and learning checks. No original result was overwritten.

A fixed **100-update standard-workload pilot** used 24 workers, three coordinators, 2048 games, 1M replay, batch 8192, TD-lambda .95/BCE, temperature .001 and historical probability .2, seed **3700000000**. It completed **2848 games**, **432198 replay rows**, loss **0.476002**, and reported **85.6294 games/sec**. This short pilot includes warm-up and does not establish steady-state cost relative to prior long runs; its checkpoint is not a strength candidate. Serialization/target/feature/gradient checks passed. **513 validation artifacts were archived and hash-verified** before integrating the **8 validated source/test/build files**. Reviewable patch: `turn_flexibility_isolated_changes.patch`; integration: `turn_flexibility_source_integration.json`.

Registered **turn_flexibility_selfplay_v1** with the same standard recipe and **10,000 updates**, starting fresh from the function-preserving V5 expansion of Sweep-v1; five expanded historical SP10 models seed the opponent pool. The model remains a 384-by-3 MLP. V5 adds 16 exact next-turn high-score opportunity features; this binary objective is a scoring proxy, not win probability. No counterfactual-start intervention is enabled. Training seed **3710000000**; fixed 16,384-game screens at updates **2000/10000** use **3720000000/3730000000**. Select the higher screen, earlier update on a tie; selected 95% lower bound above 50% triggers one independent 100,000-game confirmation, seed **3740000000**, requiring final 99% lower bound above 50%. A primary pass triggers fixed SP10-500k and Sweep-v2 crossplay, seeds **3750000000/3760000000**, guarding against clear losses. The full source/config/binary/model hashes and gates are in `turn_flexibility_experiment_plan.json`. Build `build-turn-flexibility` is now frozen. No full-run strength result yet, no independently confirmed improvement over Sweep-v1, and no serving/deployment changes.

##### Step back: coverage and paired supervision remain distinct leads — 2026-09-06T00:17:07.376013+00:00

Re-read the original sweep code/report and current midgame collectors. The sweep's clearest structural success was preventing the shell-march regression by keeping all horizons represented. Repeated passes then failed to add reliable strength; the old report's target-drift mechanism is a plausible interpretation rather than an isolated causal experiment. Ordinary self-play already covers full trajectories, so this history alone does not establish missing phase coverage in the current trainer.

The completed experiments leave a specific untested combination: the old paired-rollout fit had only **2048 distinct training roots** and 64 continuations/action, while the online counterfactual run covered many more alternatives but trained individual cardinal outcomes. A broader paired dataset with fewer repeats/root could trade label precision for state coverage. Anchoring each root's mean prediction to the incumbent while fitting only outcome differences would additionally remove noisy common outcome shifts from the comparative update. This combined recipe is a hypothesis, not an established cure or a registered full experiment. It changes several things and would require fresh gameplay validation. It concerns custom midgame training; the V5 DP-feature run continues through the standard pipeline.

Prepared an isolated copy `/tmp/pro_yams_broad_pairs_src` with a capture-only GPU gameplay tool, a legal-action tape replayer, a paired continuation tool, and a variant of the existing midgame fitter whose root means remain anchored to the frozen parent. The collector avoids the old capture path's extra NN lookahead and records every prior hold/placement. Replaying the tape from the source seed can verify a saved board/dice/cache order without a second neural-network simulation of the source game. This establishes engine reachability; it does not independently re-evaluate every source NN choice. Small fixed CPU continuation checks remain as a numerical reference, capped at the first 64 roots to avoid reference simulation dominating a broad dataset. Native tape tests and GPU identity/rollout/training validation are required before use. No changes have been integrated from this copy and no broad-data strength run is scheduled. The first build command found no rule for a test target added after configuration; the recorded retry reconfigured before building.

V5 saved update **2000 / 49,048 games**, reported **129.333 games/sec**, loss **0.482676**, then update **6000 / 146,611 games**, **129.403 games/sec**, loss **0.485026**. This is progress and health evidence, not playing strength; its registered full-budget screens remain pending.

##### Broad paired-data tools built; GPU validation queued — 2026-09-06T00:25:11.323209+00:00

The isolated capture, continuation and paired fitter targets built successfully. **Two native action-tape tests passed**, replaying every action of **32 complete games** and comparing board, dice, turn state, remaining-cell counts and incremental legal order. Invalid encodings, illegal placements/rerolls and moves after terminal were rejected. The main worktree sources and frozen V5 binaries remain unchanged.

`broad_pairs_validation_plan.json` freezes **361 inputs**. The verified driver PID **4131524** waits for the entire live V5 strength driver PID **4125531**, and skips new GPU work if that cycle confirms an improvement. Otherwise it checks canonical 512-game GPU identity while collecting reachable roots, selects one near-greedy alternative per captured root using a separate fixed RNG, runs four paired CUDA continuations/action, audits raw outcomes and controls, and runs two tiny training fixtures. The second fixture adds a common shift to both labels at each root; the parent-mean-anchored objective should give equivalent parameter updates while the actual training update remains nonzero. This is an implementation/metamorphic check, not new empirical target data or a strength experiment. No full broad-data training is registered.

V5 has saved update **8000 / 195,389 games**, reported **128.661 games/sec**, loss **0.480824**. Host inspection reverified both its training process and the queued validation driver.

##### V5 training complete; first fixed screen null — 2026-09-06T00:29:35.640270+00:00

V5 completed **10,000 updates / 244,168 games**, reported **128.621 games/sec**, final BCE **0.479722**. The registered update-2000 checkpoint passed its numerical/replay audit and scored **8196 W / 8187 L / 1 D**, **50.0275%**, in 16,384 games, 99% interval **[49.0213,51.0336]%**. No improvement is demonstrated. The update-10000 screen is running; the paired-tool validation driver remains queued behind the complete strength cycle.

##### V5 null; broader paired-data implementation validated — 2026-09-06T00:51:24.519857+00:00

V5 completed 10,000 updates / 244,168 games. Its final screen scored **8212 W / 8171 L / 1 D**, **50.1251%**, 99% interval **[49.1189,51.1313]%** over 16,384 games. Neither fixed checkpoint passed the 95% gate. No confirmation or field tests ran; seeds 3740000000–3760000000 remain unused. All **425** archived artifacts were independently reverified. The scoring-flexibility feature hypothesis did not demonstrate a gain at this training budget.

Broad-data validation exposed two issues, both preserved with their original logs. The initial identity reference used an expanded model on one seat, while the collector used the original Sweep on both. A matched ordinary-evaluator reference exactly reproduced every one of the collector’s 512 game margins (CSV SHA `9f09090794913d1ec0ae244eafc4b36698895e8b6fc55ef4bda48b2b69cbf40e`). Separately, the tape verifier rebuilt request indices at the final roll, excluding Turbo, although capture created them at turn start. It failed before exporting outcomes. A corrected standalone verifier reconstructs only the request map at rolls_left=2, preserving the real final-roll continuation state.

Corrected validation passed **417 roots / 3336 CUDA continuations / 256 CPU reference continuations**. A two-update paired fit moved parameters by up to 2.0027e-5; adding a synthetic common ±0.25 shift to both labels per root changed the final parameters by at most **5.9605e-8**, supporting the intended relative-only supervision. These are numerical and implementation checks, not strength evidence. A metadata-only collector revision exactly reproduced all 512 game margins and all 417 captured roots. Archived and verified **448 artifacts**, then integrated the eight validated source/build/test files with explicit revision provenance. No full broad-data strength result yet.

##### Broad paired midgame strength experiment registered — 2026-09-06T00:55:51.862106+00:00

The new custom midgame recipe uses **16,384 game-disjoint training roots**, one native/one uniformly sampled near-greedy alternative, **8 paired continuations/action**, plus **1024 separate validation roots / 64 continuations/action**: **393,216 continuations** in total. Four remaining-cell bands receive equal counts, interleaved for balanced numerical reference checks. Capture stops solely on per-band eligibility counts, using at most three 32,768-game GPU chunks. All selected roots and both rollout budgets are locked before outcome generation.

The original Sweep-v1 (986 inputs, 256 hidden width) is the parent. The relative-only fit uses root means anchored to that frozen parent and the existing 1,123,200 ordinary preservation positions. Train **10,000 updates**, 64 roots / 4096 anchors per batch, fresh Adam **1e-5**, save **2000/10000**. This combines broader coverage, fewer repeats and a different mean anchor; a positive result would need later ablation to identify the cause. GPU gameplay and training, with CPU continuation/reference work capped at 64 interleaved roots per split. No new DP features or standard-pipeline changes in this arm.

Capture seed **3800000000**, root selection **3801000000**, alternative selection **3802000000**; validation/train rollout seeds **3810000000/3820000000**, training **3830000000**. Fixed independent 16,384-game screens **3840000000/3850000000**; select higher score, earlier step on ties. Selected 95% lower bound >50% triggers one fresh 100,000-game confirmation **3860000000**, requiring final 99% lower >50%. A primary pass triggers 16,384-game SP10-500k and Sweep-v2 field checks **3870000000/3880000000**, avoiding clear 99% losses. `broad_pairs_experiment_plan.json` freezes **396 inputs**, including validated binary/source revisions, full anchor data and evaluation gates. No strength result yet.

##### Step back: mechanisms and limits of the current budget — 2026-09-06T01:00:43.054149+00:00

Re-read the original sweep results, DP descriptors, historical-opponent integration and current turn-control implementation. The useful distinction is between **representation** (DP supplies difficult probability/score arithmetic), **coverage** (historical opponents and all-horizon replay expose more situations), and **supervision** (which estimates actually distinguish actions). The historical integration commit bundled DP-related changes and past-opponent support; it cannot isolate their individual contributions. The standard pipeline and all-horizon data already retain these mechanisms, so we should not assume their mere absence explains the plateau.

The DP still approximates independent section/column forecasts with frozen opponent score thresholds and proportional opportunity budgets. Future opponent score races and competition between columns remain plausible structural gaps, but prior allocation/proxy probes and the completed V5 run provide no strength evidence for a fix. A further DP proposal should model a specific missing interaction and show how it changes relevant action comparisons; any resulting features will again use standard self-play with historical opponents.

Current 16,384-game screens have roughly ±1.01 percentage-point 99% intervals near parity. In a simple independent-win normal approximation, a true 50.4% checkpoint passes its 95% screen gate only about **17.5%** of the time; a true 51% checkpoint passes about **72.6%**. Exact computed values are in `screen_budget_stepback.json` (draws neglected). These budgets prioritize sizeable gains. Null screens do not rule out small improvements or prove that 10,000 updates exhaust a new representation. Gates for already registered experiments remain unchanged.

##### Broad paired corpus selected; rollout generation live — 2026-09-06T01:02:03.598886+00:00

The first **32,768** original-Sweep GPU source games supplied enough eligible roots: **[5382, 6553, 7359, 7530]** by the four registered remaining-cell bands. Selected **16,384 training + 1024 validation** roots with no source-game overlap. Both positions files and rollout locks were written before any continuation outcomes. No further capture chunks are needed. Validation continuations are running on CUDA at about **390 continuations/sec** early in the batch; the driver will audit raw outcomes, generate training outcomes, fit, and apply the fixed gameplay gates automatically. Host driver PID **4137950** and its child were verified live. No trained broad-data candidate or new strength claim yet.

##### Broader data audit and fixed-checkpoint generalization checks — 2026-09-06T01:15:11.421550+00:00

Fresh validation labeling completed **131,072 continuations / 1024 source roots** in **322.902 seconds** (~406/sec). All **256** reference game margins matched. Maximum CPU/GPU value discrepancy was **6.4671e-6**, saved-feature NN discrepancy **1.0133e-6**. Raw samples and controls independently reconciled. Chance correction reduced paired variance by **7.786×**. Training continuations are live; no broad-data checkpoint exists yet.

The selected training pairs cover different columns in **86.47%** of roots and different rows in **84.61%**. Both choices scratch in **32.64%**, exactly one scratches in **37.51%**, and both score positively in **29.86%**. Their mean incumbent NN gap is **0.005253**. Thus the corpus includes both scratch allocation and positive-score tradeoffs. Descriptive coverage is in `broad_pairs_coverage_audit.json`; it uses no rollout outcomes and does not establish that these are the most consequential mistakes.

Before any trained checkpoint existed, registered `broad_pairs_generalization_plan.json`: report both fixed 2k/10k checkpoints on the 1024 held-out roots, measuring local rollout gain of their restricted two-action choices and paired action-gap MSE improvement. Four primary diagnostic means use family-wise 99% normal source-game intervals. The loss difference cancels the shared label-noise square. Held-out labels neither fit the model nor select a checkpoint. This diagnostic is separate from the unchanged full-game gates; its continuations stay frozen at Sweep-v1.

##### Exact restricted Golden Rule race probe — 2026-09-06T01:15:11.421584+00:00

Built a read-only two-turn subgame: both players commit to the same initially empty row, one plays first, the second sees its Golden Rule threshold, and the objective is raw-score difference. Eleven rows, one/two/three roll budgets and Lucky Yams on/off give **66 cases**. SS/LS rows are excluded; so are ordered access, competing cells, upper/clean/crush bonuses and whole-board strategy. Native raw scoring is exported directly from the engine. An independent Python kernel enumerates all **252 dice states / 462 held-dice transition kernels**, checked against ordered dice enumeration. Additional **36 analytic number-row expectations** and **22 direct one-roll joint-outcome checks** agree within **3.553e-15 / 9.437e-16**. All **14 artifacts** archived and hash-verified in `golden_race_probe_archive.json`.

With three rolls and Lucky enabled, taking the 6s row first yields an expected raw-score lead of **2.9600** in this restricted game: own EV **12.6523**, second-player EV **9.6922**. Full House gives about **1.4573** under a selfish first policy. However, changing the first player’s reroll objective from own raw EV to net duel EV adds only **0.02238** for Full House, **0.00353** for Under Eight, and zero to numerical precision for the other tested rows. This is evidence of a forecast/ordering effect in the restricted model, not evidence that a new reroll rule would materially improve actual play. It supports keeping future opponent thresholds and placement timing on the list, while avoiding another full training arm based only on this small local policy difference. No DP feature was added or trained.

##### Broader paired fit complete; strength evaluation resumed after metadata audit fix — 2026-09-06T01:27:28.754550+00:00

Training labels completed **262,144 continuations / 16,384 roots**, about **401.6 continuations/sec**. All **256** numerical-reference game margins matched; maximum CPU/GPU value error **5.1856e-6**. Chance correction reduced paired variance by **7.482×**. The full fit then completed **10,000 updates** and saved both registered checkpoints.

The original driver stopped before gameplay evaluation because its audit required identical serialized parameter keys. The current writer adds exactly three disabled metadata fields absent from the older Sweep file: `auxiliary_duel_weight`, `margin_distribution_targets`, `unclipped_regression_targets`; all are zero in both saved candidates and the already-validated smoke. Recovery `finish_broad_pairs_cycle.py` explicitly permits only these disabled additions and still requires identical playing-parameter names/shapes, finite values, correct step/version and actual updates. Original failure/driver artifacts remain intact. `broad_pairs_evaluation_recovery_plan.json` freezes the correction and completed checkpoints. No retraining, target changes or altered gameplay gates. Recovery PID **4143380** was verified live.

Both predeclared held-out diagnostics completed. At 2k/10k, restricted choice-change fractions are **0.9766% / 2.9297%**. Local outcome gains under frozen Sweep continuation are **+0.00414 / +0.01215 percentage points**, with family-wise 99% intervals **[-0.02472,+0.03300] / [-0.02834,+0.05264] pp**. Neither establishes a gain. Held-out relative MSE falls from **0.00011715684** to **0.00011670968 / 0.00011651592**; the paired action-gap MSE improvement intervals also include zero. A lower fitting loss has not demonstrated better decisions.

The first fixed 16,384-game strength screen scored **49.5178%**, 99% **[48.5117,50.5239]%**. The final checkpoint screen is live.

##### Loss-gradient balance and next objective hypothesis — 2026-09-06T01:27:28.754572+00:00

A read-only audit on eight fixed training minibatches (64 roots / 4096 anchors, seed 3910000000) computed each actual loss component’s raw gradient at the parent, 2k and 10k. At 10k, mean relative, weighted-root-mean and ordinary-preservation gradient norms are **0.002288 / 0.001077 / 0.001785**. The mean cosine between the combined preservation gradient and relative gradient is **-0.0168**, with total norm **0.003437**. This does not show strong average opposing-gradient cancellation. It does not reconstruct Adam’s update or isolate training causality. About 83.6% of relative-gradient entries are below 1e-8; prior activation/capacity work already documented many sampled-inactive units, so this is not new proof of a dead-neuron bottleneck. Evidence: `broad_pairs_gradient_audit.json`.

If the fixed full-game cycle is null, the reusable broad corpus enables a different custom midgame objective cheaply: optimize the expected paired action outcome through a soft policy, constrained toward the parent, while preserving ordinary value calibration. That would directly test decision optimization rather than another value-regression or DP-feature adjustment. Noise, selection among only two candidates, and effects on reroll value calibration are unresolved risks to test, not assumed benefits. No such objective is implemented or registered yet; future strength seeds must be fresh, and reused validation diagnostics must be labeled as development data. New DP features, if pursued separately, still belong in the proven standard self-play pipeline.

##### Broad paired learning passes its screen; independent confirmation live — 2026-09-06T01:30:41.599601+00:00

The final 10,000-update checkpoint scored **8413 W / 7968 L / 3 D**, **51.3580%**, against original Sweep-v1 in the fixed 16,384-game screen (seed **3850000000**), 99% interval **[50.3523,52.3638]%**. This is a positive screen and it passes the predeclared 95% promotion gate. It is not yet an independently confirmed improvement. The already-registered independent **100,000-game** match against Sweep-v1 is running with seed **3860000000**, CUDA / 12 workers / cohort 16 / 32 numerical-reference games. Recovery driver PID **4143380** and confirmation PID **4144512** were verified live with the exact registered command. The confirmation will finish at its fixed game count; no interim outcome-based stopping.

The 2k screen and local held-out diagnostics were inconclusive, so there is no established causal explanation for the final screen. The combined broad-coverage/paired-outcome/frozen-parent-mean recipe is the candidate being tested. A primary confirmation pass will trigger the registered SP10-500k and Sweep-v2 field checks. Further training-objective experiments are deferred while this candidate is being confirmed. No serving or deployment changes.

##### Confirmation evidence preparation and legacy-build compatibility — 2026-09-06T01:41:23.655802+00:00

The independent 100k match continues at its fixed budget. Re-audited both completed screen CSVs against the exact registered model paths, binary hashes, seed ranges, seat alternation and aggregate results. Prepared `audit_broad_pairs_completion.py` to reconcile the entire original plan, metadata-only recovery, saved checkpoints, selection rule, primary/field gates, raw match data and every archived artifact after normal completion. The queued read-only driver `finish_broad_pairs_audit.py` waits for the existing recovery process; `broad_pairs_completion_audit_plan.json` freezes its inputs. It does not deploy or mark the thread goal complete.

A separate **128-game CPU compatibility fixture**, seed **3890000000**, loaded the selected V1 checkpoint with both the existing frozen `build/src/tools/policy_match_1v1` and the current frozen V5 evaluator. Every game record matched exactly; both CSVs have SHA **77a9595a5b788192ab8802cb085dc76cd5d714c5b44b364ff381fce41887537d**. These are compatibility games, not strength evidence. The candidate retains the original **986-input / three-by-256 MLP**, with no new feature or search computation in the playing path. No AI server was started or re-registered, and serving defaults were not edited. Evidence: `broad_pairs_legacy_compatibility.complete.json`.

##### Evaluation-efficiency follow-up identified while confirmation runs — 2026-09-06T01:45:43.804355+00:00

The ordinary full-game evaluator alternates candidate seats but uses a different source seed for every game (`seed + game_index`). The paired chance-control work so far applies to local continuation labels. A possible future full-game evaluator could instead play each seed twice, once per candidate seat, and analyze the average **per seed pair**. Identical policies would then produce complementary outcomes and exactly 50% per pair under deterministic matched inference. Aligning future dice streams by logical turn, as already tested for local rollouts, may retain more correlation after policies diverge. Any confidence interval must treat pairs, not individual games, as independent observations. This could improve screening precision for near-identical checkpoints; it is a variance-reduction hypothesis, not new playing strength. No paired full-game evaluator or protocol has been implemented. The active independent 100k confirmation and its field checks retain their original distinct seeds and fixed gates.

##### Broad paired cycle complete: positive screen did not confirm — 2026-09-06T01:48:04.220303+00:00

The fixed independent 100,000-game match completed **50,064 W / 49,926 L / 10 D**, **50.0690%**, 99% interval **[49.6617,50.4763]%**, mean raw margin **+22.9544**. It does not establish an advantage over Sweep-v1. The earlier **51.3580%** screen was not reproduced and is not a promotion result. No SP10-500k or Sweep-v2 field tests ran; their registered seeds **3870000000/3880000000** remain unused. Both the recovery driver and the queued final auditor exited normally. The independent completion audit reconciled the full protocol, raw games, selection, gates and **541 archived artifacts**. Evidence: `broad_pairs_completion_audit.json`.

The corpus and paired fitter are usable, but this broad value-regression recipe is null at its fixed budget. The goal remains open. The next custom midgame investigation will use the same frozen corpus to test direct action-policy optimization; reused validation outcomes will be treated as development diagnostics, and all strength evidence will require new seeds. No playing checkpoint was promoted and serving remains unchanged.

##### Direct paired-policy objective validated and registered — 2026-09-06T02:00:17.309627+00:00

Prepared standalone `tools/train_midgame_policy_1v1.cc` and `build-midgame-policy-v1/train_midgame_policy_1v1`, linked against unchanged frozen broad-pairs libraries. The standard self-play pipeline and all prior binaries/sources remain frozen. The playing network is still the original Sweep-v1 V1 MLP (986 inputs, three 256-wide hidden layers).

For each pair, the new objective maximizes the measured expected outcome of a soft action policy with temperature **0.01**, adds a **0.005 KL penalty** toward the frozen parent’s paired policy, and preserves root means / ordinary values with squared-error weights **2.5 / 10**. It does not regress the paired outcome values directly; relative MSE remains a diagnostic only. These coefficients belong to a different objective scale, so this is a combined recipe rather than an isolated one-coefficient ablation. Targets remain unclipped and centered per root.

An independently derived two-action gradient check passed. Two tiny CUDA fits on the original and common-label-shift fixtures completed, with finite parameters and KL values. The maximum parameter update was **2.2888e-5**; adding ±0.25 to both outcome labels at each root changed parameters by at most **5.9605e-8**. **27 new validation artifacts** were archived, with inherited core/data inputs referenced to the already verified broad-pairs archive. Evidence: `midgame_policy_validation.complete.json` and `midgame_policy_validation_archive.json`. These are implementation checks, not strength evidence.

Registered **midgame_policy_v1** using the same **16,384-root / 8-trial paired corpus** and 1,123,200 ordinary anchors. Reused 1024-root validation labels are explicitly development diagnostics. Fresh Adam **1e-5**, **10,000 updates**, **64 roots / 4096 anchors** per batch, training seed **4000000000**. Fixed 16,384-game screens at updates **2000/10000**, seeds **4010000000/4020000000**; higher score wins, earlier step on ties. A selected 95% lower bound >50% triggers one fresh 100,000-game confirmation **4030000000**, requiring final 99% lower >50%. A primary pass triggers SP10-500k and Sweep-v2 field checks **4040000000/4050000000**, avoiding clear 99% losses. `midgame_policy_experiment_plan.json` freezes **419 inputs**. The GPU driver has been launched; no new rollout collection, no strength result yet.

##### Direct-policy training complete; fixed screens live — 2026-09-06T02:01:03.888178+00:00

The direct-policy fit completed **10,000 updates** and both checkpoint saves, with all logged losses/KL values finite. The saved protocol matches the registered objective, weights, seed and batch sizes. Its 2k numerical checkpoint audit passed, and the fixed first strength screen is running. Host driver PID **4150304** was verified live. The full 10k development relative MSE is **0.00011605725**; this reused-data diagnostic is not independent strength evidence. No positive gameplay claim yet.

##### Direct-policy screens pass; earlier checkpoint selected by the fixed tie rule — 2026-09-06T02:17:18.820226+00:00

Both registered direct-policy screens scored **50.9338%** in 16,384 games. At 2k: **8344 W / 8038 L / 2 D**, 99% interval **[49.9279,51.9398]%**. At 10k: **8343 W / 8037 L / 4 D**, 99% **[49.9279,51.9398]%**. Both 95% lower bounds exceed 50%; neither 99% screen interval does. The exact score tie selects **update 2000**, as registered. Its independent 100,000-game confirmation is running on seed **4030000000**. This is still screening evidence, not a confirmed improvement.

A descriptive comparison on the reused 1024 development roots finds choice changes of **1.6602% / 4.9805%** at 2k/10k, versus **2.9297%** for the null broad-value 10k fit. Local frozen-continuation gain point estimates are **+0.00409 / +0.02342 pp**, versus **+0.01215 pp**. These repeatedly used outcomes are development data and do not supply fresh generalization evidence or alter model selection. Evidence: `midgame_policy_development_comparison.json`.

##### Duplicate-seed evaluator prototype: CPU validation passed; GPU work deferred — 2026-09-06T02:17:18.820258+00:00

Built separate `tools/policy_match_paired_1v1.cc` / `build-paired-match-v1/policy_match_paired_1v1`, using the frozen broad-pairs core libraries. It plays each source seed twice, one game per candidate seat, and computes intervals from **seed-pair means**. Native continuous RNG and logical-turn-aligned RNG are explicit separate modes. The initial coefficient shuffle and first roll retain the native RNG path; optional later-turn alignment uses the previously validated turn-stream scheme. Existing evaluators and the active strength protocol remain unchanged.

CPU fixtures on seed **4060000000** reproduced every physical margin of **64 ordinary native games**, with the matching negative margin in the opposite candidate seat. Both RNG modes produced exact complementary margins over **128 identity games** each. The independent auditor rejects deliberately changed second-game seeds and a deliberately incorrect per-game interval. These are implementation checks. Driver PID **4152807** was verified live, waiting for the complete direct-policy strength cycle; it skips GPU work if primary confirmation passes. Otherwise it runs 512-game GPU identity fixtures per mode (seed **4070000000**) and 4096-game variance benchmarks per mode (seed **4080000000**) on the **already-null broad-value 10k** model. Benchmark scores are non-promoting diagnostics. Evidence: `paired_match_cpu_validation.complete.json`, `paired_match_validation_plan.json`.

##### Direct-policy confirmation complete: no confirmed gain — 2026-09-06T02:38:26.547506+00:00

The selected 2k checkpoint completed its fixed independent 100,000 games against Sweep-v1: **50,037 W / 49,948 L / 15 D**, **50.0445%**, 99% interval **[49.6373,50.4517]%**, mean margin **−7.74884**. The positive 16k screens did not confirm. No field tests ran (4040000000/4050000000 remain unused), and no model was promoted. Both cycle and independent completion audit finished normally; **461 archived artifacts** verified. Evidence: `midgame_policy_completion_audit.json`. This closes the registered direct-policy recipe as null at its fixed budget; it does not rule out every policy-learning approach.

##### Paired whole-game variance benchmark completed — 2026-09-06T02:38:26.547518+00:00

CPU and GPU identical-policy fixtures passed exact complementary margins in both RNG modes. On the already-null broad-value 10k model, 4096-game / 2048-pair benchmarks estimated variance reductions of **1.175×** (continuous RNG) and **1.859×** (logical-turn alignment), at approximately **109 games/s** in both modes. Pair-level score standard errors were **0.7200 / 0.5732 percentage points**. These are non-promoting efficiency benchmarks; their scores are not fresh confirmation of either playing model. Both modes share source seeds for comparison. The turn-aligned benchmark has one CPU/GPU reference-margin mismatch with maximum value error 2.44e-6, so exact trajectory identity is established for the identity fixtures, not every differing-policy reference. The independent pair estimator remains a prototype, and no existing strength protocol was changed. The completed driver exited; all **56 archived artifacts** were independently hash-verified. Evidence: `paired_match_validation.complete.json`, `paired_match_validation_archive.json`.

##### Structural stepback: coupled Small Sum / Large Sum race

The recent broad value and direct policy fits both failed fresh 100k confirmation. Earlier Golden-row analysis found substantial first-mover forecast effects but little reroll-policy advantage in its isolated rows; it excluded SS/LS. Next investigate the coupled two-player SS/LS subgame with exact native scoring: compare a policy maximizing its own projected section utility against joint minimax and unilateral best responses. This is a restricted diagnostic, not a playing-strength claim. Only a useful measured gap would justify further feature work, which must use the standard historical-opponent self-play pipeline.

##### Coupled SS/LS probe: corrected native transitions, structural gap — 2026-09-06T02:50:17.192199+00:00

The first standalone prototype called native scoring and terminal payoff functions but only wrote its chosen cell. It missed native mutual destruction of an already-positive partner on a scratch. Its numerical results are **invalidated**, including the preliminary figures communicated during work; original source, outputs and `middle_duel_race_probe/INVALIDATED.json` are preserved. Corrected `tools/probe_middle_duel_race_v2.cc` calls native `apply_placement` for every child. Explicit SS→LS and LS→SS destruction fixtures pass. An initial corpus-audit assertion also exposed that the saved data include terminal afterstates; the final phase band correctly includes zero remaining cells.

The corrected exact probe covers Free/Turbo, clean bonus 0/200, Lucky on/off, and native/opponent-threshold-removed rules: **16 cases**. It compares both players maximizing their own projected utility under frozen future opponent thresholds, either player's unilateral best response, and joint minimax. The comparator is a mathematical restricted policy, not Sweep and not claimed identical to the existing DP implementation. Native terminal-column identities were checked on **51,720 leaves**; ordered-dice one-roll oracle error **6.04e-14**, player-swap error **0**, no-opponent control maximum margin **3.13e-14**. The independent audit also checks minimax bounds. **29 artifacts** frozen and hash-verified. Evidence: `middle_duel_race_probe_v2/analysis.json` and `archive.json`.

With Lucky and clean bonus 200, Free-column own-utility play yields a first-player margin **+5.32786**; best responses give **+13.38481 / −21.99322**, i.e. improvements **+8.05695 / +27.32108** for first/second movers before the coefficient. Joint minimax is **−5.96129**. Turbo unilateral gains are **+3.72808 / +7.25635**. These are expected column points, not win percentages. Other columns are symmetric synthetic fixed scores; four forced section turns exclude controllable timing and competing columns. The legal optimum permits forfeiting Lucky by rerolling; the native playing solver currently forces its wildcard placement.

Read-only counts over **1,123,200** existing Sweep/historical afterstates found both SS/LS cells open for both players in Free or Turbo in **3.98% / 19.90% / 46.86% / 76.36%** of the four middle-game remaining-cell bands 32–54 / 55–77 / 78–100 / 101–124. Broader live races (each player has an open middle cell and neither has a middle scratch) occur in **37.16% / 69.09% / 89.86% / 98.19%**. These are correlated state frequencies, not independent game rates, legal immediate access or proven profitable opportunities. **Zero** sampled afterstates have exactly the four remaining Free/Turbo middle cells of the synthetic fixture.

Existing Group G/V2 features already encode immediate SS/LS poison exposure/opportunity, so that flag is not a new idea. The possible extension is an evolving joint-race forecast. Before feature training, a separate native-Sweep diagnostic is being built: CUDA checkpoint evaluation, exact native solver action tables, and full restricted best responses for both margin and terminal win/half-draw score. This will test whether Sweep compensates for the individual-player approximation; synthetic findings alone cannot justify a strength claim. Any new DP-feature fit must use standard historical-opponent self-play.

##### Native Sweep diagnostic: extreme-board saturation isolated; realistic-score restricted errors remain — 2026-09-06T02:58:02.033776+00:00

Completed the native-policy follow-up. All playing values use the frozen Sweep-v1 checkpoint on **CUDA**, and every fixed policy action comes from the unchanged native `solver_resolve_greedy`, including its Lucky wildcard behavior. Each of four column/bonus fixtures enumerates **2,602 reachable turn states**, **11,598 NN afterstate rows**, and **1,967,112 Free / 1,311,408 Turbo native decisions** over dice states and legal reroll stages. Exact continuation evaluation measures both expected column margin and terminal win/half-draw score. Unilateral response bounds, joint-minimax bounds and player-swap identities pass; theoretical margin values match the corrected mathematical probe.

The first all-max surrounding-board fixture produced very large apparent exploitation gaps. A diagnostic-only rerun reproduced its result CSV byte-for-byte (SHA **5972509c12f94734c5e55911aa9c1b89211c1437648a5b6841b754bb623f364f**) and showed **every prediction exactly 1.0** in all four conditions. That is saturation on an extreme constructed input, not useful evidence of ordinary gameplay weakness. Original results are retained and explicitly qualified rather than promoted.

A follow-up selected the **first qualifying terminal corpus row, index 10373**, using only board conditions: player 0 has upper sum ≥60 and positive rows8–12 in both Free and Turbo. It mirrors that player's actual scores into both sheets, retains its coefficients, opens SS/LS only in the target column and optionally scratches Yams for the no-clean control. Selection inspected no outcome labels or new NN results. This is still a synthetic symmetric ending, not an unmodified sampled game. Full native terminal-board payoffs equal the normalized restricted payoff times its coefficient. All values now lie strictly between 0 and 1; no exact saturation remains.

With clean bonus available, Free Sweep-vs-Sweep first-player win score is **46.90584%**, joint optimal **47.16481%**. Replacing the first player's policy by its exact win-score best response gives **48.15386%**, a restricted **+1.24802 pp**; the second player's best response improves its own score by **+0.88134 pp**. Turbo starts at **46.86746%**, joint optimal **48.36376%**; unilateral improvements are **+1.78152 / +0.27650 pp** for first/second movers. With clean disabled, Free gains are **+0.27092 / +3.86293 pp**, Turbo **+0.48686 / +0.19243 pp**. First-mover baseline scores below 50% reflect an asymmetric turn-order subgame, not seat-biased evaluation. Margin-optimal and win-optimal best responses are evaluated separately.

Evidence: `middle_duel_native_realistic/fixture.json`, `results.csv`, `run.log`; consolidated `middle_duel_native_audit.json`. All three native runs exited normally, **24 result rows** reconciled, **28 artifacts** archived and independently hash-checked. The included but uncalled renamed original diagnostic main produces a compiler return-type warning; the executed main returns normally and all runtime checks passed.

**Stepback conclusion:** coupled SS/LS race values remain a plausible structural lead, and the actual network compensates for much of the weakness of the individual-utility comparator. Saturated extreme inputs are not a useful guide to regular-play strength. Next test joint-race information on actual middle-game decisions with normal continuations and competing columns before committing feature training. No new playing model, deployment or full-game improvement from this work. DP-feature training, if justified, stays in the proven historical-opponent self-play pipeline.

##### Actual middle-game descriptor check: inconclusive; targeted fresh continuations launched — 2026-09-06T03:11:35.945025+00:00

Extended the corrected native middle-race probe to unequal section empty counts (finished players skip their remaining section turns) and independent illustrative clean bonuses of 0/200 per player. Native payoff checks account for the fixed outside-score offset introduced by asymmetric clean eligibility. Equal-bonus roots reproduce the previous exact minimax values; asymmetric player/bonus swap checks and finished-opponent controls agree within **4.8317e-13**. Actor-canonical features agree on every saved afterstate. New files `tools/middle_race_dp_probe.h` and `tools/export_midgame_middle_race.cc` are standalone diagnostics. Existing training code and binaries remain frozen.

Four coefficient-weighted Free/Turbo descriptors: mean joint forecast minus individual forecasts for raw score; additional correction from eligible clean bonuses; raw next-section-starter effect; additional clean-related order effect. Eligibility only means no lower scratch and upper potential ≥60; competing columns, actual clean completion probabilities, crush and access delays are omitted. Two fixed possible section starters are averaged for mean corrections. No policy or regression weights were fitted.

The frozen broad paired corpus yielded feature differences on **1,045/16,384 training** and **74/1,024 development** roots. All **eight** Bonferroni family-wise 99% covariance intervals include zero. The strongest training-direction point estimate is eligible-clean mean correction, covariance per feature SD **+0.0009699**, interval **[−0.0005237,+0.0024635]**; its reused-development estimate is **−0.0004554**, interval **[−0.0027902,+0.0018795]**. This is inconclusive association evidence, not a feature or policy improvement. Existing labels use 8/64 paired trials, and both splits have prior development use. These are final-roll decisions, so candidate Turbo placements are not represented. **17 artifacts** frozen and verified. Evidence: `midgame_middle_race/analysis.json`, `archive.json`.

A focused fresh-continuation plan was frozen before outcomes. From captured source games excluded from both prior broad labelled splits, **609 roots** have a Free SS/LS candidate pair within NN disadvantage **0.005**. The fixed selector chooses each root's largest improvement in mean joint correction (raw plus eligible-clean; ignores uncertain section order), ties by smaller request index, requires at least **100 weighted column points**, and retains at most 256 roots sorted by forecast gain then source seed. **147 qualify**, so all 147 are retained; forecast differences range **112.28–1656.66** points. No capture outcome or old rollout label enters selection.

The immutable selected positions and execution lock launch **256 paired trials per action**, **75,264 CUDA continuations**, fresh seed **4100000000**, frozen Sweep parent and validated broad-pairs generator, 12 workers/cohort16/maxbatch4096. Primary: mean paired adjusted win-score difference and normal 99% uncertainty for the fixed root set, plus raw difference and empirical source-game interval. No interim stopping or whole-game promotion. Driver PID **4162780** was verified live with the exact command; seed range is **[4100000000,4100037632)**. Evidence: `midgame_middle_race_targeted/plan.json`, `selection.json`, `labels_lock.json`, `command.json`.

##### Targeted middle-race continuation test complete: no demonstrated local gain — 2026-09-06T03:18:14.107306+00:00

All **75,264 fresh CUDA continuations** completed normally. The fixed 147-root alternative rule gives adjusted mean local win-score change **−0.18904 percentage points**, conditional fixed-root-set 99% interval **[−0.41415,+0.03608] pp**. The empirical source-game interval, which includes between-root heterogeneity, is **[−0.50592,+0.12784] pp**. Raw unadjusted mean is **−0.49027 pp**. The predeclared local-positive criterion did not pass. This rule has no demonstrated local improvement, and no feature model was trained or promoted.

The rollout audit verified seeded legal-action reconstruction for every source root and recomputed all terminal samples. There were **2 CPU/GPU reference trajectory-margin mismatches**, with maximum checked value discrepancy **5.1558e-6**; small numerical policy divergences are retained in the record. The independent completion checker reconstructed the selector from the original 609-root pool and feature CSV, verified exclusion of prior labelled source games, recomputed paired statistics directly from all samples, and hash-verified **28 archived artifacts**. Driver session85275 exited normally; PID4162780 is no longer the active experiment. Evidence: `midgame_middle_race_targeted/complete.json`, `completion_audit.json`, `archive.json`.

The selected roots are mainly early middle game: remaining-cell bands **101–124:94**, **78–100:42**, **55–77:10**, **32–54:1**. Native plays Free SS/LS in **116/147** roots; the alternative does so in **39/147**. Mean recorded NN disadvantage is **0.25490 pp**. Thus this targeted rule often defers a middle-section placement in favor of another column, but its restricted forecast did not yield better ordinary continuation results.

**Reassessment:** the current joint race forces each remaining section cell to consume the player's next section turn. Real middle-game players have many opportunities to use other columns before completing SS/LS. Existing individual DPs explicitly include additional opportunities (T_mid/T_max); this first joint prototype uses only the minimum. That is a concrete approximation to test next, not a proven cause of the null. A bounded follow-up can add one/two spare opportunities per player, allowing a bad roll to be used elsewhere, and compare against the zero-spare exact oracle and separate-player controls before any further data collection. The previously tested one-opponent-turn NN lookahead and proportional-vs-optimal section budget probe are already documented, so they are not new proposals. Any feature-training run remains contingent on a useful diagnostic and must use the proven historical-opponent pipeline.

##### Spare-opportunity race: validated sensitivity, no demonstrated transfer — 2026-09-06T03:39:46.620160+00:00

Added a separate native-scoring recurrence with **0/1/2 optional spare opportunities per player**. A spare lets the player pass the section turn (zero section payoff, opponent acts next), approximating use of another column. It omits that other column's actual value, access constraints and candidate-dependent global opportunity counts. The joint game includes actor-specific 0/200 clean bonuses, Lucky, native mutual destruction and skipped finished players. **144 root configurations** were evaluated. Zero-spare recurrence error **0**, actor/bonus/budget swap error **0**, no-opponent control error **4.8317e-13**; optional-spare minimax monotonicity passed. An independent ordered-dice last-cell recurrence verified **96 pass cases**, maximum error **1.1312e-11**. Native terminal identities covered **100,352 leaves**.

For symmetric clean-bonus roots, Free first-mover margin changes **−5.96129 → +6.28781 → +7.82673** for 0/1/2 spares each; Turbo **−4.25830 → +2.88366 → +6.55277**. Thus opportunity budgets matter in the restricted game. This is not a playing-strength result.

Read-only feature exports used the old 1024 development roots and the now-used 147 targeted roots at one/two spares. A zero-spare export reproduced every selected old feature exactly. One/two spares change the combined mean-forecast preference on **2/4** development roots and **0/1** targeted roots. All **16** Bonferroni family-wise 99% covariance intervals with paired residuals include zero. No policy was fitted, no fresh outcomes collected, and no feature-training run launched. **35 artifacts** frozen and verified. Evidence: `midgame_middle_race_spare/analysis.json`, `archive.json`, `middle_race_spare/results.csv`. All five export sessions and the kernel/oracle runs completed normally. This direct-correction family is set aside for now.

##### Learning stepback and frozen-incumbent residual prototype

Re-reading the initial records confirms that output averaging (not only weight soup) was already tested: Sweep-v1 plus Sweep-v2 scored 49.5239% in 8192 games against Sweep-v1, no demonstrated gain. It is not being repeated as a new idea. Prior width/capacity and column-residual experiments trained the original backbone as well as new parameters.

Prepared an isolated source copy **`/tmp/pro_yams_frozen_residual_src`**, derived from the frozen broad-pairs source, with new architecture **`frozen_residual`**: original V1 986-input MLP logits are frozen/detached; a separate full-board two-hidden-layer ReLU correction (256×256 for the original parent) is trainable and has a zero final layer. This preserves the incumbent function at initialization while giving the correction separate parameters. The combined policy can still regress, so this is a hypothesis rather than guaranteed improvement. No new DP features, auxiliary targets or custom self-play pipeline. Intended learning uses the standard historical-opponent loop.

The isolated implementation adds architecture validation/checkpoint mismatch guards, function-preserving migration and tests that verify exact parent weights after Adam updates, live correction learning, inference cloning, checkpoint reload/resume and wrong-layout rejection. The source/build recipe is frozen in `frozen_residual/build_plan.json`; original repository source and earlier binaries remain unchanged. New build **`build-frozen-residual`** was configured and compilation launched. Initial configuration failures from an unspecified nvcc path and the local CMake compatibility floor are preserved; recovery uses the same explicit nvcc/host compiler, architecture52 configuration check and policy floor3.5 as the prior successful build. There are no custom CUDA kernels; neural execution uses libtorch's GPU kernels.

Full strength training is not registered yet. Required next checks are native tests, exact migration of Sweep and historical models, CUDA gameplay identity, and a small standard-pipeline smoke confirming the incumbent stays frozen while corrections update.

##### Frozen-incumbent residual: corrected interface validated; full standard run registered — 2026-09-06T04:13:47.549399+00:00

The first V1-input prototype passed standalone migration and native tests but aborted at standard-trainer startup: the trainer emits native V2 width1010, while that model declared986. No training updates occurred. Original failure and recovery artifacts remain in `frozen_residual/`. Corrected implementation uses the native V2 interface and slices its986-prefix for both branches, preserving standard tensor generation/training. Source is isolated in `/tmp/pro_yams_frozen_residual_v2_src`, with350 preserved source files and a manifest under `frozen_residual_v2/source_snapshot/`; build `build-frozen-residual-v2` is frozen.

Validation:59 model and16 config tests passed; all six migrations preserve4096 CPU predictions exactly;512 CUDA game records and32 CPU records exactly match their unchanged legacy-evaluator counterparts. Both CUDA evaluators inherit the same two CPU-reference trajectory differences, max value error2.68221e-6. The128-update standard smoke completed4181 games and617058 replay rows at162.811 games/sec. All8 incumbent tensors (384513 elements) stayed exactly equal at64/128 updates; the318721-parameter correction learned in every layer. Historical sample accounting implies451 historical games before replay wrap (derived, not a separate per-game flag).77 validation artifacts and350 source files independently checked. Smoke checkpoints are excluded from full initialization.

The registered full recipe trains10000 updates from zero correction using standard TD-lambda.95/BCE, temp.001, historical probability.2, five late SP10 models, fresh Adam1e-4, replay1M/batch8192/.041 updates per game,24 workers/3 coordinators/2048 game slots. Seed4200000000. Fixed16384-game CUDA screens at2000/10000 use4210000000/4220000000; higher score wins, earlier checkpoint breaks ties. Selected95% lower>50% triggers fresh100000 games seed4230000000; primary99% lower>50% then triggers16384-game fields versusSP10-500k/Sweep-v2 seeds4240000000/4250000000, requiring neither99% upper<50%. No interim stopping, deployment or guaranteed improvement.372 inputs frozen in `frozen_residual_v2/experiment_plan.json`. Driver session96464 launched.

This recipe tests whether a separate trainable correction can learn without overwriting the incumbent evaluator. Earlier wider and column-residual models also trained the original backbone. It is one architecture/seed recipe, not a matched causal ablation of freezing, and a frozen backbone does not prevent the combined policy from regressing.

##### Stepback: established learning mechanisms and section-access approximation — 2026-09-06T04:27:09.871065+00:00

Revisited the original DP design, SP10 recipe, sweep history and actual legal-move/DP recurrence code. The user's reported large gains from mathematical features and historical opponents remain the guiding evidence. Sweep itself was a comparatively small late gain; repeated sweeps and better endgame prediction did not reliably improve play. Existing broad/local outcome supervision and extra capacity likewise failed independent whole-game confirmation. These findings do not identify one proven training defect. The current frozen-residual run tests optimization/preservation with unchanged targets; it does not create new strategic information.

At2000 updates, a label-free correction diagnostic on4096 reused ordinary states measures probability-change RMS1.25029 percentage points. On1024 saved two-action development roots,85 rankings change (all exceed1e-5 logit preference in both directions); common logit correction RMS.07202 versus differential RMS.01440. This rules out a purely common-offset correction on these pairs, but says nothing about whether the changes help. No labels were read by the diagnostic, and it does not alter checkpoint selection. Evidence: `frozen_residual_v2/outputs_step_2000.json`. Training reached6000 updates/146537 games,220.322 games/sec in the last observed checkpoint.

A new bounded source/descriptor audit measures **section access**. Native Mid starts at6s/SS and grows through neighboring cells on the full13-row circular column; UpDown starts anywhere then grows similarly. Existing section DPs use only each section's own filled mask. An empty section permits any starting row, even when the full column currently exposes only an edge. Conversely, a section DP does not see an external filled neighbor that opens its opposite edge. This is an approximation in forecasting opportunities, not an illegal playing action or an engine defect; the native move picker still enforces full rules. Inaccessible sections may legitimately forecast later turns.

On4096 reused ordinary afterstates, **95307** nonempty-section queries were reconstructed independently in Python and all native/DP masks matched the C++ output. Of78366 currently accessible sections,5676 have extra DP choices and1134 have native choices missing from the DP; differences are confined toMid/UpDown. Mid counts3392extra/672missing out of12282 accessible queries; UpDown2284/462 out of12916. These are correlated query counts, not independent game prevalence. In2259 cases an entirely empty upper section is currently entered from a single edge. Existing any-start UPDOWN upper EV exceeds the feasible fixed-direction UP/DOWN comparator by mean**15.20539** raw upper points (including upper bonus), median15.7711,max15.7712, under the same fixed Golden thresholds and minimum6 section opportunities. This is a restricted forecast spread, not measured regret, a clean-bonus estimate or a full-game value bound.

Potential next DP family: condition section forecasts on which external boundary neighbors are filled, allowing currently available entry edges and retaining them as the section fills. Such a recurrence can represent both premature starting freedom and omitted wrap access. It would still approximate future outside-column choices and evolving opponent thresholds; unchanged baseline descriptors should remain available. Validate the recurrence against native restricted policies before exposing features, and train any resulting feature model through the proven historical-opponent pipeline. No feature-training run is registered yet. Evidence: `section_access/plan.json`, `results.csv`, `analysis.json`, `archive.json`.

Historical opponents also need precise interpretation: the standard loop selects one historical model at startup/checkpoint refresh, then uses it for historical games until the next refresh; it does not independently draw a model from the pool per game. Current screens use save interval2000, while originalSP10 used25000. Thus this is an established training design, not a newly introduced bug or a demonstrated cause of the plateau.

##### Frozen residual training complete; screens running; access topology checked — 2026-09-06T04:33:55.106794+00:00

Standard training completed10000 updates,244100 games,81.92M sampled training rows, final loss.482680 and220.738 games/sec. The registered2000/10000 GPU strength screens have started; no result is being inferred from training loss. At10000 updates the label-free ordinary-state probability-change RMS is1.62503pp;139/1024 saved pair rankings change, compared with85 at2000. Evidence: `frozen_residual_v2/outputs_step_10000.json`.

The section-access follow-up exhaustively verifies49152 full-mask versus boundary-mask identities across both columns and all8192 fill masks, including unreachable ones. It also checks2434 empty-section single-edge cases through6152 successive placements: holding surrounding cells fixed forces exactly the existing UP/DOWN table order. The separate native C++ corpus comparison previously validated95307 masks, so the exhaustive checker is explicitly a mathematical extension of that independently checked rule. In the saved corpus,5458 mismatches are empty-section single-edge cases;370 have at most two empty cells;982 require more general boundary-aware continuation with more than two cells. Current-mask equality alone is not asserted to prove continuation equality. The topology result supports reusing directional tables for a bounded feature prototype, not claiming full-game exactness. Output/topology diagnostics and their model/input/source bytes are preserved in `frozen_residual_v2/diagnostic_archive.json`.

##### Frozen-incumbent residual cycle complete: no demonstrated improvement — 2026-09-06T04:37:53.812992+00:00

The fixed16384-game CUDA screens scored **49.27673%** at2000 updates (95%[48.51120,50.04226],99%[48.27066,50.28281]) and **49.28894%** at10000 (95%[48.52345,50.05443],99%[48.28292,50.29496]). The predeclared rule selects10000, but its95% lower bound is below50%, so no100k confirmation or field match ran. Seeds4230000000–4250000000 were reserved but unused. This recipe has no demonstrated gain and is set aside; its point estimates are worse, but neither individual interval excludes parity. Do not pool the two different checkpoints as one policy result.

Both checkpoints preserve all8 incumbent tensors/384513 elements exactly and update every correction layer. The independent completion audit reconciled372 registered inputs, legal per-game seed/seat records, raw score statistics, checkpoint selection/conditional gates, and **431 archived artifacts**. Driver session96464 exited0. Final standard training:10000 updates,244100 games,loss.482680,220.738 games/sec. Output differences and changed rankings do not establish helpful corrections; freezing the incumbent did not demonstrate a strength benefit under this recipe.

Reference checks (2000 then10000): [{"verified_reference_games": 32, "reference_margin_mismatches": 1, "max_reference_value_error": 3.337860107421875e-06}, {"verified_reference_games": 32, "reference_margin_mismatches": 1, "max_reference_value_error": 2.4437904357910156e-06}]. These small CPU/GPU divergences are retained, within the fixed value-error tolerance. Evidence: `frozen_residual_v2/complete.json`, `completion_audit.json`, `experiment_archive.json`; full screens in `frozen_residual_v2_screen_step_*.analysis.json`. No model was deployed.

The next representation lead is the independently checked section-access approximation described above. Start with a bounded directional-table prototype for empty sections exposed at a single edge, retain the incumbent descriptors, and validate before a standard historical-opponent feature-training run. The current work establishes a forecasting discrepancy, not that Sweep fails to compensate for it.

##### Boundary-access feature implementation prepared in isolated standard trainer — 2026-09-06T04:49:00.477162+00:00

Created `/tmp/pro_yams_boundary_access_v1_src` from the frozen standard broad-pairs source. New build `build-boundary-access-v1` has72 additive features: for each canonical player, Mid/UpDown column, and existing min/mid/max section-opportunity budget, directional-minus-relaxed upperP60/EV, middlePclean/EV and lowerPclean/EV. It applies only to entirely empty sections currently exposed at one edge. Probability differences are bounded[-1,1]; EV differences use tanh scales100/60/250. The outside filled mask and opponent Golden thresholds remain fixed in this approximation. Both-edge entry and delayed access stay out of scope; original descriptors remain available.

The features use existing dense tables and are cached in standard per-column tensor data, so candidate batches recompute only affected columns. The standard training loop, target extraction and opponent selection are unchanged. Native layout is an explicitly separate **V6 branch:1082 inputs, exact V1/V2 prefixes**. Previous experimental V3/V4/V5 layouts are not prefixes and are rejected in this build; they are not silently truncated or replaced. 2v2 remains nativeV2. This avoids paying for unrelated earlier feature families while retaining unambiguous checkpoint metadata.

Build-only plan records351 source files. The playing/training binaries compiled, but a standalone export utility initially failed because its new include no longer indirectly provided the tensor API. The missing explicit `engine/tensor.h` include was added; original failed source/log and recovery hash/command are preserved in `boundary_access_v1/`. The native engine/NN behavior was unaffected by that export-only fix. Remaining checks: native exhaustive topology tests, full tensor single/batch and canonical consistency, V1/V2 prefix identity, function-preserving parent/history migrations, GPU gameplay identity and a small standard-training smoke. No full feature strength recipe registered yet.

##### Boundary-access validation complete with explicit numerical recovery; full standard training registered — 2026-09-06T05:11:47.660566+00:00

Four native suites passed (engine, tensor, model, config), including exhaustive native-mask/forced-order checks. Exported4096 ordinary V6 tensors have an exactly matching1010-input V2 prefix against the unchanged library; single/batch and canonical-swap errors are0. All72 new feature columns activate,2381/4096 rows have nonzero additions, range[-.477225,0].2259 upper-section comparisons match the separately compiled prior probe within9.23e-7 after accounting for its rounded CSV. The standalone exporter also needed an explicit static engine/solver rescan group; its original linker failure and build-only fix are preserved.

Six migrated models retain the original256×3 MLP weights exactly and zero all96 appended input weights (24 oldGroupG plus72 new). CPU FP32/FP64 prediction and reload errors are0. The strict512-game CUDA record-identity gate failed on five margins, so the original validation driver stopped before training. Same win/loss totals are observed but are not used as a strength claim. Follow-up: original Sweep in the new binary reproduces all512 legacy records exactly; repeating the expanded match reproduces its own512 records exactly;32 CPU records match exactly. A separately built diagnostic using the native libtorch tests4096 inputs at batch1/16/64/256/1024: max original-versus-expanded FP32 probability error **1.3411045e-6** atbatch256 and0 atother sizes; zeroing the added feature values changes nothing at any size; GPU FP64 error0. This isolates a numerical consequence of the wider matrix and supports a mathematical function-preserving migration, while the initial playing trajectories are explicitly **not bit-identical**.

A separate frozen recovery plan accepts the previously specified1e-5 value tolerance plus these controls and completes the original128-update standard smoke from the same untrained initial model, seed4263000000. Smoke:3430 games,517530 replay rows,loss.485932,153.33 games/sec including warm-up,1048576 sampled training rows. New boundary input weights learn: max.000538945 at64 and.000925652 at128;4794/4860 nonzero weights. Independently regenerate512 evenly spaced stored replay tensors: all1082 values exact,286 rows with active new features. Untruncated156/78-row accounting implies225 historical games; this is derived, not a separately logged flag. **459 validation artifacts**,351 preserved source files and40 byte-identical standard self-play/training/model source files independently audited. Smoke weights are excluded from full training initialization.

**Reference terminology correction:** in `policy_match_1v1`, `--verify-reference` compares pooled versus single-game inference and complete replays on the **same selected device**. Earlier chronological notes sometimes incorrectly called those CPU/GPU references. The separately launched `--device cpu` matches are the actual CPU comparisons. This wording correction does not change raw records, margins, interval calculations or decisions; branch-rollout tools have their own explicit reference-device settings. In the all512 GPU-reference checks here, original/expanded had8/13 pooled-versus-reference margin mismatches, both maxvalue5.78165e-6. Original32-reference checks had0 each, max4.18723e-6.

The full feature recipe is locked with381 inputs: **10000 updates**, original Sweep256×3 MLP plus zero input extension, standard TD-lambda.95/BCE,temp.001,pastopponents.2,five late SP10 models, fresh Adam**1e-5**, replay1M/batch8192/.041 updates per game,24workers/3coordinators/2048slots. Trainingseed**4270000000**. Fixed16384-game screens at2000/10000 use**4280000000/4290000000**; higher score wins, earlier save breaks ties. Selected95% lower>50% triggers fresh100k seed**4300000000**; primary99% lower>50% then triggers16384-game SP10-500k/Sweep-v2 fields seeds**4310000000/4320000000**, requiring neither99% upper<50%. RNG and seed parsers use64-bit seeds. No interim stopping, custom training pipeline, deployment or feature-attribution claim. Driver session49046 launched. Evidence: `boundary_access_v1/experiment_plan.json`, `validation_recovery.complete.json`, `validation_audit.json`, `replay_probe_audit.json`.

##### Boundary run underway; early label-free ablation shows weak use of added inputs — 2026-09-06T05:22:28.609745+00:00

The first two standard saves report2000/4000 updates,49383/98164 games,222.445/227.461 games/sec. The run remains on its original10000-update protocol. A separately frozen label-free export on1024 reused legal candidate pairs finds boundary feature differences on286 roots (284 above1e-3); per-tier counts above1e-6 are191/277/286. Max feature difference.369833. This measures available representation contrast, not better action values. `boundary_access_v1/paired_feature_coverage/` stores the source command, exact-prefix/swap/batch checks and a5-artifact archive.

At2000 updates, the full model changes37 pair rankings versus original Sweep. However, zeroing only the72 boundary inputs changes **0** rankings; zeroing the24GroupG inputs also changes0. The boundary-input probability contribution has RMS**.000129577** (=.01296 percentage points), common-component RMS.000127268 and differential RMS.000048708 (=.00487pp). Full-model change versus Sweep has RMS.00651196 (=.65120pp). Thus the new descriptors are present and their weights learn, but they have only a small direct effect on these pairs at this early save. The diagnostic reads no outcome labels, uses fixed CPU batches, and does not alter selection or stopping. `boundary_access_v1/feature_use_step_2000.json`.

A possible learning-interface bottleneck is that zero-initialized inputs with the same small learning rate as the mature backbone are slow to influence choices. Weak utility or existing compensation could also explain small contributions; this is not causal proof. Inspect the fixed10000 save before deciding. If weak use persists, a small dedicated DP-input correction with independent trainable capacity/learning rate and a preserved incumbent would distinguish feature learning from backbone drift more directly than immediately adding another feature family. The previous frozen residual used the entire original986-input board and a318k-parameter branch, so it did not test this narrow new-DP correction. No such follow-up recipe has been registered.

##### Boundary-access standard cycle complete: no gain; new inputs barely influence choices — 2026-09-06T05:34:51.748304+00:00

The fixed16384-game screens scored **49.93591%** at2000 updates (95%[49.17035,50.70148],99%[48.92979,50.94203]) and **49.62769%** at10000 (95%[48.86217,50.39321],99%[48.62162,50.63375]). The registered selector picks2000; its95% lower bound is below50%, so no confirmation or field games ran. Seeds4300000000/4310000000/4320000000 remain reserved but unused. Neither screen establishes a gain or a loss. No model was deployed.

Training completed10000 updates,244533 games,81.92M sampled training rows,loss.479629,229.866 games/sec. Both new-input audits pass; maximum boundary weight change is.00593182 at2000 and.01687785 at10000, with5034/5082 nonzero new weights. ModelSHAs:2000 **f35a2a93e6024b01f492121f3fa2150ee858fc933a45563855f1bdb32962f92f**;10000 **0fc240febe2159336a22442c8987f7f894a345bf55fe294439a994c1d8164880**. Independent completion audit reconciled381 registered inputs, training hyperparameter/sample accounting, raw game records, selection/gates and **460 archived artifacts**. Driver session49046 exited0. Reference checks (same-device pooled/single-game,2000 then10000): [{"verified_reference_games": 32, "reference_margin_mismatches": 0, "max_reference_value_error": 3.337860107421875e-06}, {"verified_reference_games": 32, "reference_margin_mismatches": 0, "max_reference_value_error": 2.9206275939941406e-06}].

At10000 updates, full-model predictions change57/1024 saved pair rankings versus Sweep, but zeroing only the new72 inputs changes **1** ranking. Zeroing the initially untrained24GroupG inputs changes0. Boundary-input probability contribution RMS**.000280797** (=.02808pp); differential RMS**.0000998553** (=.00999pp), versus full-model change RMS.00892122 (=.89212pp). This extends the early weak-use finding; it does not show the mathematical feature is useful or prove an optimization defect. Diagnostic labels were never read, no selection rule changed, and the input-ablation outputs/source/model/data bytes have their own archive.

**Next bounded hypothesis:** preserve the original Sweep MLP and let a small correction depend explicitly on these new DP features. A proposed form is `logit = frozen_Sweep_logit + sum(DP_features * learned_coefficients(DP_features, phase, frozen_logit, Mid/UpDown coefficients))`. With72 features plus4 context scalars, a76→64→72 coefficient network has9608 parameters. Zero-initialize its final layer; freeze/detach the original8 parameter tensors. This makes the correction exactly zero when all new DP features are zero, avoids unrelated GroupG learning and gives the new information independent learning capacity. Proposed branch learning rate1e-3 through the unchanged standard TD-lambda/BCE historical-opponent loop. The earlier frozen residual used a318k-parameter full-board branch, so it did not test this narrow feature-dependent correction. This is a design proposal only: no such implementation, validation or strength recipe is registered yet.

Evidence: `boundary_access_v1/complete.json`, `completion_audit.json`, `experiment_archive.json`, `feature_use_step_10000.json`, `diagnostic_archive.json`. The recipe is set aside; the next step changes how the tested mathematical information is learned, rather than treating this largely unused input extension as a definitive rejection of section-access reasoning.


##### Dedicated boundary correction implementation

The dense boundary DP feature cycle completed without a screen gate. Its1024-pair inference ablation changed0/1 rankings via new features at2k/10k, though286 pairs differ in those inputs. We now test whether dedicated learning capacity uses this information better: preserve the original986-input Sweep256x3 MLP exactly and freeze/detach its384513 parameters. A76→64→72 coefficient network (9608 parameters) seesDP72, phase, tanh(parent logit/4), Mid/UpDown coefficients; its dot product withDP72 is the additive logit correction. Final coefficient layer zero initializes; no DP feature implies exactly no correction even after training. GroupG24 ignored. Native V6 tensor1082 is unchanged from the validated boundary-feature build. Same historical-opponent self-play trainer; proposed1e-3 branch LR and10k standard updates, pending build/migration/smoke validation. Isolated source `/tmp/pro_yams_boundary_residual_v1_src`, new build `build-boundary-residual-v1`. No strength result or deployment.


##### Boundary-only residual validated and standard strength cycle launched

Four native suites passed.353 source files preserved;77 engine, solver, self-play and training-loop files byte-identical to validated boundary-access source. Six exact migrations:4096 CPU predictions,384513 copied parent elements,9608 added parameters.512 CUDA and32 CPU game records exactly match respective legacy runs. Same-device reference diagnostics unchanged.128 standard smoke updates:4178 games,615342 replay rows,loss.483860,173.719gps; all parent tensors exact, both branch layers learn.80 validation artifacts reconciled. The full cycle starts from the untrained migration, not the smoke.

Registered375 inputs, fresh Adam1e-3,TD-lambda.95/BCE,temp.001,pHist.2,five original lateSP10 models,10k updates. Trainingseed4340000000; fixed16384-game screens4350000000/4360000000 at2k/10k; conditional100k seed4370000000 requiring99%lower>50%; fields4380000000/4390000000. Driver session43080. Separate fixed label-free1024-pair diagnostic at2k/10k measures DP use; never used for promotion or retuning this run. No strength results yet.

##### Step back: learning signal, feature use and historical experience

[STRATEGY_REASSESSMENT.md](STRATEGY_REASSESSMENT.md) records the historical evidence and the next decision rule. Important distinction: old DP/historical-opponent breakthroughs motivate new information and experience, but do not imply every added DP descriptor will help. Long generic width/duration trials already exist. Current boundary-only2k correction changes23/1024 restricted rankings,0.361464pp probability RMS;794 inactive rows retain parent predictions exactly. This establishes use, not usefulness; full game screens remain pending.

A new equal-size cross-generation diagnostic compares five lateSP10 models with terminalSP2/SP4/SP6/SP8/SP10 snapshots on2048 reused roots. Mean pairwise robust disagreement17.3535% versus25.4248%; roots with multiple chosen candidates32.0313% versus46.7285%.15 artifacts preserved. This is new coverage evidence beyond the previous within-SP10 pool check; older models may also be weaker. No outcome labels were used to select these pools, no training was launched from this diagnostic, and no strength benefit is claimed. Standard history selects one model per checkpoint refresh, so a10k/2k-save run provides few refreshes even with many games. A future diversity trial must measure realized opponents and check old-policy strength.


##### Boundary-only residual completed: no demonstrated gain

Standard10k training completed244537 games,81.92M samples,loss.482114,232.407gps. Fixed16384-game screens:2k **49.8748779%** (8170W8211L3D),99%CI[48.8687592,50.8809967]%;10k **49.9023438%** (8175W8207L2D),99%CI[48.8961931,50.9084944]%. The10k score wins fixed selection but fails the95%lower>50 screen gate; no100k or field runs, seeds437/438/4390000000 unused. All8 parent tensors384513elements remain exact. Independent433-artifact completion audit passed. Driver session43080 terminated normally.

Fixed label-free diagnostics:23/28 ranking changes/1024 at2k/10k; probabilityRMS.361464/.413742pp, differentialRMS.178425/.196313pp.794 inactive rows exact at both checkpoints. This recipe clearly uses boundary information but has no demonstrated whole-game gain; set it aside rather than chasing LR variants. Diagnostic artifacts preserved separately.

Registered four4096-game characterizations of terminalSP2/SP4/SP6/SP8 against Sweep with current denseDP/native rules, seeds440/441/442/4430000000. These assess old opponent strength, not a new model or a diversity-training benefit. CUDA driver launched after the boundary cycle completed; no overlapping training load.


##### Cross-generation opponent strength characterization complete

Fixed4096-game Sweep scores against terminalSP2/SP4/SP6/SP8:59.8511%,57.6416%,58.3862%,57.9224%. All four are weaker than Sweep but win roughly40–42% against it; their observed diversity is not merely a comparison with a trivial opponent. This does not establish a diversity-training benefit. All registered source/model/binary identities, fixed seeds, native reports and raw-game analysis archived and checked. CUDA driver session2450 exited normally.

##### Clarification: unused neurons versus original input features

The earlier Sweep activity result concerned hidden neurons, not established neglect of original DP inputs. New direct read-only audit samples65536 ordinary anchor rows without replacement(seed4440000000) and uses2048 old legal-candidate groups10238rows. All986 inputs vary and have nonzero local logit gradients somewhere; hidden inactive counts185/104/172 on this particular sample, consistent with earlier sample-specific counts. Thus there is no broad original-input disconnection finding.

Zero/ordinary-mean substitutions for27 named groups measure sensitivity only: they can create inconsistent tensors and cannot prove safe feature removal or causal utility. Most DP groups affect many restricted rankings. Weak groups include upperP100 probabilities(6/12 robust changes/2048), continuousphase(13/6), locked flags(0/4), phaseflags(29/15). Examples of strong responses: lowerEV832/773; middleEV476/485; columnclean432/429; upperP60391/339. AllE/F132-per-tier descriptors combined1084/972. No training, outcomes, policy selection or strength claim. Evidence: `original_feature_use/{plan,result,archive}.json`,per_input.csv. This directly addresses the user's recollection: substantial sampled-neuron inactivity and weak use of a few inputs; not broadly unused original DP features.


##### Exploration stopped at the user’s request

All experiment drivers and the report watcher had already completed; host process inspection found none remaining. No additional experiment started. Final original-feature audit verified10238 predictions against saved native values(max error1.1920929e-7),all selected65536 rows exact,11 preserved/referenced artifacts. No independently confirmed gain over Sweep-v1, no deployment, no further merge or push. Changes and completed artifacts remain available for review.


##### Clean workspace prepared for iterative policy evaluation

After discussion of repeated counterfactual simulation/training cycles, inspected Git state: main and explore/midgame-policy-improvement both point toec589e9; the old checkout has43 modified tracked files and many untracked experiment files. Created clean branch `explore/iterative-policy-evaluation` from main in `/home/sorin/pro_yams_ai/worktrees/iterative-policy-evaluation`. Verified identical main HEAD and empty Git status in the new worktree. Previous source changes, reports, models, logs and builds are retained in the original checkout. No old experimental source ported, no training launched. A branch switch alone would not remove uncommitted changes. Future implementation should selectively port validated CUDA rollout/evaluation infrastructure and relevant correctness fixes after review.

## Complete initial repository/platform review

This review records the initial inspection and proposed priorities. Later experiments and user instructions above supersede its original execution order.

### Performance review — 5 September 2026

The best next strength experiment is **outcome-grounded midgame improvement**: branch from real decisions, evaluate alternatives with independent continuations, and teach the resulting improvements back to the value network. Keep the existing within-turn dice DP. Before a large run, isolate a surviving historical-opponent TD-target issue and repair decision-quality measurements.

This is a repository review, not a measured new Elo result. I inspected the training, tensor, solver, inference, platform AI client, and experiment histories through docs 25–26. The user clarified that 1v1 is strong against humans and 2v2 is approximately at the strongest humans' level; specific blunders are not available. Production telemetry and running remote images were not inspected. No training or deployment changes were made.

#### 1. What is actually staged for play

SHA-256 comparisons give exact file matches:

| Location | 1v1 | 2v2 |
|---|---|---|
| `/home/sorin/code/pro-yams/models/weights/*/best.model` | `endgame_pilot/sweep_v1/shell_155.model` | `endgame_2v2/soup/soup5.model` |
| `/home/sorin/pro-yams/models/weights/*/best.model` | Same Sweep-v1 | Same soup5 |
| `deploy/assets/weights/*/best.model` | SP10 **200k** | SP3 **450k** |

Hashes, abbreviated: Sweep-v1 `6bcc510e0b348d77`; soup5 `0d068169c93f9b12`; staged SP10-200k `0e0630d6b0373357`; staged SP3-450k `1156d8b88fe5cc28`.

`src/ai_server/main.cc:237` defaults to the second platform checkout. The two checkouts' current best weights match, so that path difference is not itself a current weight discrepancy. However, `deploy/Dockerfile:130` copies the stale staging directory. A build from these assets would bake the older models; this does not prove which weights a running production container uses.

The platform client prefers real-DP endpoints but can fail over to distilled-DP endpoints (`packages/ai-client/src/ai-client.ts`). If all inference attempts fail, or the returned action fails validation, `apps/backend/src/game/ai/ai-player.ts` performs a greedy **placement**, even when rerolls remain. Thus an apparent AI blunder can be a fallback action. Aggregate timeout/fallback counters exist; per-decision model hash, DP backend, endpoint, and fallback reason would make attribution possible. Replay identical requests through the direct C++ solver and each served backend before attributing live errors to the trained model. Sorted/display hold-mask translation is present and looks intentional.

#### 2. Historical opponents still supply the learner's bootstrap values

This is an existing lead, not a new discovery: `fable_report.md` section 2.1 identified it. It remains in the code.

- `src/self_play/worker.cc:113` routes historical-team inference to the old model.
- `worker.cc:352` records the acting model's pre-roll value in the trajectory, alongside the chosen afterstate tensor.
- `src/self_play/training_data.cc:55` constructs TD(lambda) returns over **all** steps using those recorded values.
- Only afterwards, at line 77, are historical-team samples excluded.
- Both strongest self-play recipes set `past_opponent_probability: 0.2` and lambda 0.95.

Excluding samples does not exclude their predictions from other samples' targets. Those predictions describe the historical model's continuation assumptions, not necessarily the actual mixed-policy game. Low exploration reduces trace-cutting exposure but does not remove the ordinary bootstrap mixture. This is a concrete semantic inconsistency; its Elo impact is unmeasured.

Small controlled experiment: resume the same strong parent with (A) current targets, (B) terminal Monte Carlo targets only for historical-opponent games, preserving ordinary TD(lambda) for the other games. This directly removes old-value contamination without changing the opponent distribution. Match collected games and optimizer updates. Evaluate against the frozen parent and a small strong field, not only heuristic-V2. A diagnostic arm with historical opponents disabled can help attribution but also changes state coverage.

If B is promising, implement a consistent learner-side critic/return across opponent transitions. Simply skipping opponent steps changes the time unit of lambda and requires careful handling of the intervening dice and actions. Do not blindly substitute a current-model optimal-action pre-roll value if the actual historical opponent follows a different policy.

#### 3. The strongest research direction: branch-and-continue midgame training

The current pipeline evaluates many afterstates, but `worker.cc:350–370` stores only the one actually selected. With temperature 0.001 and epsilon zero, its own undervalued alternatives get little direct outcome supervision. Random dice provide state variety; they do not guarantee coverage of useful alternative actions.

The existing rollout-calibration work mostly asks whether the network predicts outcomes of the policy it already follows. It does not establish that alternatives have correct values. Repeated backup sweeps likewise do not supply an independent correction when their eventual labels come from the same network.

Proposed first pilot:

1. Freeze approximately 1,000 real midgame decision states per format, with a separate game-level held-out split. Start with actual final-roll placement decisions to simplify legality; later include earlier placement and hold/reroll decisions.
2. Include a representative random sample as well as targeted states: close network choices, checkpoint disagreements, SS/LS interlock threats, bonus/crush boundaries, and 2v2 team tradeoffs. Targeted frequency is not population mistake frequency.
3. Compare a few **distinct, reachable** actions. Include a structurally different legal challenger beyond the network's top choices, so a badly undervalued action can be discovered.
4. Continue each branch under frozen policies. Batch continuations using the existing rollout-calibration machinery; use terminal game outcomes or exact solved tails as labels. For deployment-time search, also compare short search depths, recognizing that NN leaf values retain approximation bias.
5. Couple randomness across candidates by logical turn, roll number, and die slot, preserving fair dice marginals. A shared sequential RNG seed alone loses alignment when policies use different numbers of rerolls. Measure paired variance reduction rather than assuming it.
6. Allocate more simulation to uncertain comparisons. Confirm proposed winners with fresh simulations, and use intervals valid for the sampling/stopping procedure. Selecting and judging the winner on the same noisy rollouts exaggerates gains.
7. If alternatives show reproducible improvements, train on their afterstate values with ordinary full-game replay mixed in. A decision-relative auxiliary loss can help preserve differences, but retain cardinal win probabilities because dice DP takes expectations.
8. Validate in full games against the frozen incumbent. A one-decision improvement under frozen continuation policies does not guarantee that changing many decisions produces a stronger two-team policy.

This is targeted exploration through starting states and alternative branches, not a repeat of the hotter-action self-play experiments. Related evidence exists in other games: [Trudeau and Bowling, Targeted Search Control in AlphaZero](https://arxiv.org/abs/2302.12359) found that restarting from archived states improved sample efficiency and strength. That supports testing the mechanism here; it supplies no Pro Yams effect-size prediction.

#### 4. Existing search experiments do not close this avenue

`src/tools/search_vs_exact_2v2.cc:204–274` enumerates requests with `rolls_left=2`, then directly takes an argmax across all resulting afterstates. These are the union over possible dice outcomes. There are no concrete root dice and no root hold/reroll DP decision. Applying this same choice set to both networks makes a valid comparison on that artificial selection task, but does not make it a test of their actual playing policies. Either policy can improve on this task and worsen on reachable dice-conditioned subsets.

Repair the diagnostic by filling solver buffers with each candidate evaluator, running each evaluator through the real root decision procedure on the same dice, and measuring both selected actions against exact action values. Include rerolls when measuring whole-turn policy quality. The original small-horizon result also cannot exclude midgame benefits.

The existing `src/solver/mc_bot.cc` is a useful prototype, not the proposed strong teacher:

- It uses 1v1 types and hard-coded player flipping.
- It runs full continuations serially, with independent RNG seeds for each candidate.
- It enumerates all 32 positional hold masks without merging identical held-face multisets; duplicate actions can consume top-K slots and rollout budget.
- `mc_bot.h` infers tanh versus probability output from the sign of an individual value. Positive tanh values are therefore misinterpreted. The current sigmoid models avoid that specific problem.
- The input path uses the latest fixed tensor width, unlike the server's version-aware slicing; old V1 checkpoints need explicit compatibility before reuse.

Keep the existing exact within-turn solver. For 2v2 inter-turn search, measure horizons that include the teammate's turn as well as the next opponent's response. Branching is expensive, so compare equal compute budgets and retain a cheap incumbent fallback.

#### 5. The reported endgame ceiling is stronger than the measurement warrants

`src/tools/endgame_policy_regret_2v2.cc` subtracts the realized child's exact value from the parent's **pre-roll** exact value. Averaged over fair dice, that estimates an expected loss relative to optimal continuation on the sampled baseline states. Individual samples also contain chance variation.

Therefore `strictly_worse += (regret > 0)` is not a suboptimal-action count. A perfect player in a position with 50% unavoidable win chance can transition to exact value 0 after bad dice and 1 after good dice. This metric labels half those perfect decisions suboptimal, despite zero mean regret. The reported 21.6% mistake rate and interpretations of individual residual magnitudes should be withdrawn. Game-level clustering is also needed for intervals pooling multiple decisions from the same game.

Summing expected minimax residuals under baseline visitation, halving them, and converting to Elo is an indicative scale calculation, not an exact ceiling against the baseline. Changing policy changes state visitation; playing an imperfect opponent also differs from the optimal continuation assumed by V*. To measure the upgrade directly, substitute an exact-tail player at a fixed horizon and evaluate against the baseline, keeping earlier play fixed.

The observed small sweep gains still justify deprioritizing more tail-only training. They do not justify declaring a hard +1 Elo limit or ruling out search.

#### 6. Additional 2v2 opportunity: learn across teammate policies

`src/training/training_loop.cc:341–349` explicitly excludes mixed-team self-play: both teammates always use the same network, with historical networks appearing only on the opposing team. This trains A+A against B+B, not A+B against C+D.

Evaluate new agents with (i) a copy of themselves, (ii) a fixed strong teammate, and (iii) a held-out pool of teammates. If the plateau includes games alongside humans, teammate robustness becomes especially relevant. If it concerns two identical AIs against the best human duo, mixed-partner training remains a diversity experiment rather than an established explanation.

An inexpensive first population can use existing strong checkpoints and a few weaker ones; sample teammate identity separately from opposing-team identity. Keep a separate champion-pair gate so robustness gains do not conceal losses in maximum AI-pair strength. [Strouse et al., Collaborating with Humans without Human Data](https://proceedings.neurips.cc/paper/2021/hash/797134c3e42371bb4979a462eb2f042a-Abstract.html) provides precedent for training with a population of partners, but its Overcooked results do not establish a gain here.

#### 7. Representation is a second-stage experiment

Doc 24 already proposes structured column/duel encoders and cardinal features. That remains sensible, especially in 2v2, but I would first obtain better midgame targets. More expressive models trained on the same self-confirming targets can reproduce the same plateau.

Use a shared per-column encoder preserving row identity, column rules, coefficients, player roles, and cross-player Golden Rule constraints, then explicit duel/team aggregation. Do not impose arbitrary column or teammate/opponent interchangeability: fill rules and turn order matter. Begin with an inexpensive parameter-matched model, not a large transformer.

Judge changes on full-game strength and held-out real decision improvements. Better exact-tail KL alone is insufficient, as the existing experiments demonstrate.

#### Recommended execution order

1. Establish runtime model/DP/fallback provenance; local Docker staging demonstrably differs from current best weights.
2. Run the small historical-opponent target A/B from a strong parent.
3. Build the real-decision midgame branch benchmark and repair root-policy search evaluation.
4. If the teacher finds independently confirmed improvements, run one grounded branch-training cycle and a locked head-to-head tournament.
5. Add mixed-partner evaluation/training in 2v2; test structured encoders after target quality is established.

Use frozen strong references, held-out seeds, and game/pair-level uncertainty. Choose a minimum useful strength gain before setting tournament size; separate exploratory model selection from the final confirmation match. No new Elo gain has been demonstrated by this review.

Validation during review: existing self-play binary passed 38 tests; focused request-builder and decision-adapter binary passed 13 tests. The broad AI-server test invocation did not produce a completed result during inspection after entering heartbeat tests, so no claim is made for that suite. These were existing build artifacts, not a fresh build of all uncommitted source changes. Repository edits were limited to this review document.

## New bounded iterative-policy evaluation pilot (2026-09-06)

After stopping the previous exploration, the user requested a clean branch for a new Monte Carlo afterstate measurement. Active work is in `worktrees/iterative-policy-evaluation` on `explore/iterative-policy-evaluation`, based on main `ec589e9`. The previous dirty exploration remains intact.

The first measurement completed 92,160 frozen Sweep-v1 continuations across six source games / 180 random afterstates, using the existing training workers and GPU coordinators. Mean observed absolute NN–MC difference was 2.50 pp, with substantial sampling noise; this does not measure playing-strength gain. All recorded sequential references and independent audits passed. No training or promotion occurred. A follow-up throughput investigation addresses user-observed underutilization.

See [the maintained experiment report](worktrees/iterative-policy-evaluation/EXPERIMENT_REPORT.md) for protocol, results, confidence limitations and current performance work. This is a bounded measurement task; the old broad exploration remains stopped.

Throughput follow-up complete: preserving pinned memory in the Sweep V1 prefix adapter raised matched turn-61 rollout throughput from 262–267 to 340–341 continuations/s (about 28–29%). All 7,680 outcomes matched across seven runs. Six/twelve coordinators were slower despite higher CPU usage, so three remains the default. The self-play suite and independent audits passed. Details and archived evidence are in the linked worktree experiment report. No training was started.

State-dependent budget follow-up: 112,640 new continuations plus8 exact replays. Eight of47 sampled late afterstates met a conservative sequential ±5 pp target in128–256 samples; ±1–2 pp usually needed more than512. An independently confirmed12.4 pp NN error was detectable at256, while an apparent6.4 pp error shrank to1.0 pp with4096 fresh games. Numeric label precision, detecting model error and action choice require different stopping rules. Analysis and current recommendation are in the maintained worktree report. No training started.

User-authorized100-position probability-weighted, decision-sensitive collection is now running in the iterative-policy-evaluation worktree. Up to30 requests per root; cap5,000 continuations includes512 independent validation games. Frozen plan and raw artifacts: `worktrees/iterative-policy-evaluation/logs/iterative_policy/adaptive_100/`. See the maintained worktree report for the protocol and eventual training-readiness analysis. No training or model promotion has started.

The100-source collection restarted under `adaptive_100_v2` after diagnosing a floating-point tie in free sequential reference inference. Sampling/allocation/policy are unchanged. Reference games now preserve actual NN outputs for mandatory exact replay plus independent numerical prediction checks; free-inference margin and outcome differences remain recorded. Initial partial data are retained but excluded from the final100-root dataset. Details are in the maintained worktree report.

Fresh-context continuation instructions: [100-position experiment handover](worktrees/iterative-policy-evaluation/HANDOVER_ADAPTIVE_100.md). It covers the active v2 run, completion/audit checks, final report generation, and how to interpret the results before deciding on training.

## Adaptive 100 recovery — 2026-09-06 13:22 BST

The run stopped after 20 audited source positions when batch-size-dependent FP32 variation exceeded a numerical verification threshold. The user authorized removing that gate and restarting. Numerical differences are now diagnostic; replay and data-integrity checks remain. The failed partial attempt is archived and excluded. Collection has restarted from root 20, retaining the first 20 audited positions; no training is scheduled.

Current status: [handover](worktrees/iterative-policy-evaluation/HANDOVER_ADAPTIVE_100.md). Evidence: [failure diagnosis](worktrees/iterative-policy-evaluation/ADAPTIVE_100_FAILURE_DIAGNOSIS.md).

## Adaptive 100 completed — 2026-09-06 17:40 BST

Verified 100 source positions, 2,799 afterstates and 6,457,952 continuations; all ten shard audits and all frozen-input hashes pass. Independent target MSE improves from 14.8188 to 0.8234 pp². Conditional one-turn gain is +0.749 pp (root-bootstrap 95% interval [0.355, 1.176]); bounds allowing arbitrary unsampled values remain inconclusive. This supports a small controlled trial through the existing training pipeline, not a claim of full-game strength improvement. No training or promotion started.

See [final report](worktrees/iterative-policy-evaluation/ADAPTIVE_100_REPORT.md) and [completion verification and interpretation](worktrees/iterative-policy-evaluation/ADAPTIVE_100_COMPLETION_REVIEW.md). Original generated reports and manifest are preserved; the review explains two log hashes made stale by final output writes.
