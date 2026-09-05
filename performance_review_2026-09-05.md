# Performance review — 5 September 2026

The best next strength experiment is **outcome-grounded midgame improvement**: branch from real decisions, evaluate alternatives with independent continuations, and teach the resulting improvements back to the value network. Keep the existing within-turn dice DP. Before a large run, isolate a surviving historical-opponent TD-target issue and repair decision-quality measurements.

This is a repository review, not a measured new Elo result. I inspected the training, tensor, solver, inference, platform AI client, and experiment histories through docs 25–26. The user clarified that 1v1 is strong against humans and 2v2 is approximately at the strongest humans' level; specific blunders are not available. Production telemetry and running remote images were not inspected. No training or deployment changes were made.

## 1. What is actually staged for play

SHA-256 comparisons give exact file matches:

| Location | 1v1 | 2v2 |
|---|---|---|
| `/home/sorin/code/pro-yams/models/weights/*/best.model` | `endgame_pilot/sweep_v1/shell_155.model` | `endgame_2v2/soup/soup5.model` |
| `/home/sorin/pro-yams/models/weights/*/best.model` | Same Sweep-v1 | Same soup5 |
| `deploy/assets/weights/*/best.model` | SP10 **200k** | SP3 **450k** |

Hashes, abbreviated: Sweep-v1 `6bcc510e0b348d77`; soup5 `0d068169c93f9b12`; staged SP10-200k `0e0630d6b0373357`; staged SP3-450k `1156d8b88fe5cc28`.

`src/ai_server/main.cc:237` defaults to the second platform checkout. The two checkouts' current best weights match, so that path difference is not itself a current weight discrepancy. However, `deploy/Dockerfile:130` copies the stale staging directory. A build from these assets would bake the older models; this does not prove which weights a running production container uses.

The platform client prefers real-DP endpoints but can fail over to distilled-DP endpoints (`packages/ai-client/src/ai-client.ts`). If all inference attempts fail, or the returned action fails validation, `apps/backend/src/game/ai/ai-player.ts` performs a greedy **placement**, even when rerolls remain. Thus an apparent AI blunder can be a fallback action. Aggregate timeout/fallback counters exist; per-decision model hash, DP backend, endpoint, and fallback reason would make attribution possible. Replay identical requests through the direct C++ solver and each served backend before attributing live errors to the trained model. Sorted/display hold-mask translation is present and looks intentional.

## 2. Historical opponents still supply the learner's bootstrap values

This is an existing lead, not a new discovery: `fable_report.md` section 2.1 identified it. It remains in the code.

- `src/self_play/worker.cc:113` routes historical-team inference to the old model.
- `worker.cc:352` records the acting model's pre-roll value in the trajectory, alongside the chosen afterstate tensor.
- `src/self_play/training_data.cc:55` constructs TD(lambda) returns over **all** steps using those recorded values.
- Only afterwards, at line 77, are historical-team samples excluded.
- Both strongest self-play recipes set `past_opponent_probability: 0.2` and lambda 0.95.

Excluding samples does not exclude their predictions from other samples' targets. Those predictions describe the historical model's continuation assumptions, not necessarily the actual mixed-policy game. Low exploration reduces trace-cutting exposure but does not remove the ordinary bootstrap mixture. This is a concrete semantic inconsistency; its Elo impact is unmeasured.

Small controlled experiment: resume the same strong parent with (A) current targets, (B) terminal Monte Carlo targets only for historical-opponent games, preserving ordinary TD(lambda) for the other games. This directly removes old-value contamination without changing the opponent distribution. Match collected games and optimizer updates. Evaluate against the frozen parent and a small strong field, not only heuristic-V2. A diagnostic arm with historical opponents disabled can help attribution but also changes state coverage.

If B is promising, implement a consistent learner-side critic/return across opponent transitions. Simply skipping opponent steps changes the time unit of lambda and requires careful handling of the intervening dice and actions. Do not blindly substitute a current-model optimal-action pre-roll value if the actual historical opponent follows a different policy.

## 3. The strongest research direction: branch-and-continue midgame training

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

## 4. Existing search experiments do not close this avenue

`src/tools/search_vs_exact_2v2.cc:204–274` enumerates requests with `rolls_left=2`, then directly takes an argmax across all resulting afterstates. These are the union over possible dice outcomes. There are no concrete root dice and no root hold/reroll DP decision. Applying this same choice set to both networks makes a valid comparison on that artificial selection task, but does not make it a test of their actual playing policies. Either policy can improve on this task and worsen on reachable dice-conditioned subsets.

Repair the diagnostic by filling solver buffers with each candidate evaluator, running each evaluator through the real root decision procedure on the same dice, and measuring both selected actions against exact action values. Include rerolls when measuring whole-turn policy quality. The original small-horizon result also cannot exclude midgame benefits.

The existing `src/solver/mc_bot.cc` is a useful prototype, not the proposed strong teacher:

- It uses 1v1 types and hard-coded player flipping.
- It runs full continuations serially, with independent RNG seeds for each candidate.
- It enumerates all 32 positional hold masks without merging identical held-face multisets; duplicate actions can consume top-K slots and rollout budget.
- `mc_bot.h` infers tanh versus probability output from the sign of an individual value. Positive tanh values are therefore misinterpreted. The current sigmoid models avoid that specific problem.
- The input path uses the latest fixed tensor width, unlike the server's version-aware slicing; old V1 checkpoints need explicit compatibility before reuse.

Keep the existing exact within-turn solver. For 2v2 inter-turn search, measure horizons that include the teammate's turn as well as the next opponent's response. Branching is expensive, so compare equal compute budgets and retain a cheap incumbent fallback.

## 5. The reported endgame ceiling is stronger than the measurement warrants

`src/tools/endgame_policy_regret_2v2.cc` subtracts the realized child's exact value from the parent's **pre-roll** exact value. Averaged over fair dice, that estimates an expected loss relative to optimal continuation on the sampled baseline states. Individual samples also contain chance variation.

Therefore `strictly_worse += (regret > 0)` is not a suboptimal-action count. A perfect player in a position with 50% unavoidable win chance can transition to exact value 0 after bad dice and 1 after good dice. This metric labels half those perfect decisions suboptimal, despite zero mean regret. The reported 21.6% mistake rate and interpretations of individual residual magnitudes should be withdrawn. Game-level clustering is also needed for intervals pooling multiple decisions from the same game.

Summing expected minimax residuals under baseline visitation, halving them, and converting to Elo is an indicative scale calculation, not an exact ceiling against the baseline. Changing policy changes state visitation; playing an imperfect opponent also differs from the optimal continuation assumed by V*. To measure the upgrade directly, substitute an exact-tail player at a fixed horizon and evaluate against the baseline, keeping earlier play fixed.

The observed small sweep gains still justify deprioritizing more tail-only training. They do not justify declaring a hard +1 Elo limit or ruling out search.

## 6. Additional 2v2 opportunity: learn across teammate policies

`src/training/training_loop.cc:341–349` explicitly excludes mixed-team self-play: both teammates always use the same network, with historical networks appearing only on the opposing team. This trains A+A against B+B, not A+B against C+D.

Evaluate new agents with (i) a copy of themselves, (ii) a fixed strong teammate, and (iii) a held-out pool of teammates. If the plateau includes games alongside humans, teammate robustness becomes especially relevant. If it concerns two identical AIs against the best human duo, mixed-partner training remains a diversity experiment rather than an established explanation.

An inexpensive first population can use existing strong checkpoints and a few weaker ones; sample teammate identity separately from opposing-team identity. Keep a separate champion-pair gate so robustness gains do not conceal losses in maximum AI-pair strength. [Strouse et al., Collaborating with Humans without Human Data](https://proceedings.neurips.cc/paper/2021/hash/797134c3e42371bb4979a462eb2f042a-Abstract.html) provides precedent for training with a population of partners, but its Overcooked results do not establish a gain here.

## 7. Representation is a second-stage experiment

Doc 24 already proposes structured column/duel encoders and cardinal features. That remains sensible, especially in 2v2, but I would first obtain better midgame targets. More expressive models trained on the same self-confirming targets can reproduce the same plateau.

Use a shared per-column encoder preserving row identity, column rules, coefficients, player roles, and cross-player Golden Rule constraints, then explicit duel/team aggregation. Do not impose arbitrary column or teammate/opponent interchangeability: fill rules and turn order matter. Begin with an inexpensive parameter-matched model, not a large transformer.

Judge changes on full-game strength and held-out real decision improvements. Better exact-tail KL alone is insufficient, as the existing experiments demonstrate.

## Recommended execution order

1. Establish runtime model/DP/fallback provenance; local Docker staging demonstrably differs from current best weights.
2. Run the small historical-opponent target A/B from a strong parent.
3. Build the real-decision midgame branch benchmark and repair root-policy search evaluation.
4. If the teacher finds independently confirmed improvements, run one grounded branch-training cycle and a locked head-to-head tournament.
5. Add mixed-partner evaluation/training in 2v2; test structured encoders after target quality is established.

Use frozen strong references, held-out seeds, and game/pair-level uncertainty. Choose a minimum useful strength gain before setting tournament size; separate exploratory model selection from the final confirmation match. No new Elo gain has been demonstrated by this review.

Validation during review: existing self-play binary passed 38 tests; focused request-builder and decision-adapter binary passed 13 tests. The broad AI-server test invocation did not produce a completed result during inspection after entering heartbeat tests, so no claim is made for that suite. These were existing build artifacts, not a fresh build of all uncommitted source changes. Repository edits were limited to this review document.
