# 1v1 strategy reassessment — 6 September 2026

**Exploration stopped at the user’s request.** No experiments remain running.

The target remains Sweep-v1. No exploration candidate has yet demonstrated an independent improvement over it. This note records the step back requested by the user; completed experiment details and live status remain in [EXPLORATION_REPORT.md](EXPLORATION_REPORT.md).

## What the earlier successes suggest

The user reports that the largest jumps followed new mathematical DP features and the introduction of historical opponents. Repository history supports the chronology: `a4848c1` introduced the expanded tensor and `b8226cc` added the DP heuristic and historical-opponent machinery. These combined historical changes do not isolate causal effect sizes.

Both mechanisms address a limitation of self-play. Mathematical features make long-range consequences easier to infer from sparse feedback. Different opponents produce decisions and states that a nearly deterministic incumbent may seldom encounter. More training of the same predictions on the same narrow experience need not supply either.

The later Sweep work gives a more qualified lesson. Full-horizon coverage removed the earlier shell-local regression; repeatedly bootstrapping further sweeps did not keep improving strength. The historical writeup's claims about the cause of that decay are interpretations, not controlled causal proof. Likewise, the 512-wide model received hundreds of thousands of steps without a clear head-to-head improvement. These are reasons to demand evidence before another generic width or duration trial.

## What our recent failures do and do not establish

- Separate frozen full-board learning capacity did not demonstrate a gain. Extra parameters alone have weak support.
- Direct value and policy fitting to paired middle-game continuations each produced attractive selection screens and failed fresh100,000-game confirmation. Selection results cannot substitute for independent games.
- The restricted SS/LS race has real mathematical interactions, but its targeted ordinary-game continuation test did not demonstrate a benefit. A large synthetic error is insufficient justification for a training run.
- The boundary-access feature varies between286/1024 sampled legal pairs. Dense finetuning barely used it: zeroing the72 inputs changed0/1 rankings at2000/10000 updates. Those null games are therefore an inconclusive test of a well-learned boundary correction.
- The current dedicated correction uses those features much more:23/1024 ranking changes at2000 updates, with0.3615 percentage-point RMS probability change. Its384513 parent parameters are frozen, and794 feature-inactive rows retain exact parent predictions. Its completed16384-game screens scored49.8749%/49.9023%; neither passed the screen gate.

The practical distinction is between learning a feature and benefiting from it. This run fixes the first measurement problem; it can still fail the second.

## A fresh check on historical experience

The preceding diversity audit compared different checkpoints within SP10. It did not compare substantially different training generations. A new read-only check keeps pool size fixed at five:

| Pool | Mean pairwise robust disagreement | Roots with multiple selected candidates |
|---|---:|---:|
| SP10 at400k/425k/450k/475k/500k |17.35%|32.03%|
| Terminal SP2/SP4/SP6/SP8/SP10 snapshots |25.42%|46.73%|

Both use the same2048 recorded roots and10,238 legal candidate afterstates. Each disagreement requires both models to prefer their own selected candidate by more than1e-5 probability. These are restricted candidate rankings under the current feature generator; they are neither full move-policy disagreement rates nor strength estimates. Older models also differ in training recipes and historical DP forecasts. More disagreement may include worse play.

Evidence: [result](logs/exploration_1v1/cross_generation_policy_diversity.json), [preserved inputs](logs/exploration_1v1/cross_generation_policy_diversity_archive.json), [diagnostic](tools/audit_cross_generation_diversity.py).

The current standard trainer draws one historical model at startup/checkpoint refresh and uses it until the next refresh. A10k run saving every2k thus has only a few opportunities to change opponents, regardless of how many games it produces. Merely putting more models in the folder does not ensure they are experienced. This is established source behavior, not a newly discovered bug.

A future broader-opponent trial should therefore measure the opponents actually encountered, retain a meaningful old-model reservoir, and check the old policies' strength before treating diversity as useful. It should retain the standard game collection, CUDA inference, replay and optimization pipeline. Such a trial is not registered or launched here.

## Decision after the current run

The registered10k run and its fixed screens are complete: no demonstrated gain. The correction changed23/28 of1024 rankings at2k/10k. Treat weak feature use as addressed for this recipe and set it aside. The four older-policy characterizations are complete: Sweep scores59.85%,57.64%,58.39%,57.92% againstSP2/SP4/SP6/SP8. They establish weaker but competitive opponents, not a diversity-training benefit. No broader-pool training was launched.

The next substantial direction would be broader, measured opponent experience or a mathematical feature with evidence on ordinary decisions. Further narrow architecture variants need an additional reason. None of the present evidence establishes a global ceiling or proves that the AI is playing perfectly.

A final original-input audit found nonzero local sensitivity for all986 inputs across65536 ordinary states. Most original DP groups influence restricted rankings, while upperP100 and some phase inputs have weaker effects. Hidden-neuron inactivity must not be described as widespread unused original DP features. Details and limitations are in the maintained report.
