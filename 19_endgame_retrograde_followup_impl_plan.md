# 19 — Retrograde endgame follow-up: implementation plan

Status: conditional follow-up to `18_endgame_exact_pilot_impl_plan.md`

Scope: 1v1 value model, starting from the successful exact-endgame pilot checkpoint

## 1. When this plan starts

Do not start this plan merely because the exact solver exists. Start it when the pilot in document 18 has produced all of the following:

1. A validated exact solver through live depth `K`.
2. A reproducible exact corpus containing exact labels for `D_1 ... D_K` and complete immediate-placement decision groups through `D_{K-1}`.
3. A warm-started checkpoint `V_K` that fits the exact tail without materially destroying its original strength.
4. A tournament showing that `V_K` is worth carrying forward, or at least a strong diagnostic reason to continue.

Here `D_h` is the set of canonical afterstates with `h` placements remaining after the recorded placement. `V_K` is a model name, not a claim that every state in `D_K` is exact: the exact corpus may cover `D_K` only on the representative distribution described in document 18.

If the exact pilot loses clearly and the loss is not explained by a correctable data or training bug, stop. Do not build a retrograde curriculum around a teacher that has not demonstrated value.

## 2. Objective

The pilot teaches exact values where exact solving is affordable. This follow-up moves that knowledge toward the opening one shell at a time.

For an afterstate `s in D_h`, define the backed-up target

```text
y_h(s) = 1 - PreRollExpectimax(V_{h-1}, next_player_turn_after(s))
```

where:

- `V_{h-1}` is frozen while targets for shell `D_h` are generated;
- the full next turn is integrated exactly over dice, rerolls, and legal placements;
- `V_{h-1}` evaluates the resulting child afterstates in `D_{h-1}`;
- the subtraction converts the next player's win probability back to the perspective of the player who produced `s`.

The backup contains no Monte Carlo chance noise. Once the teacher checkpoint and rules version are fixed, its target is deterministic. It is not globally perfect outside the exact frontier: it is one exact Bellman backup of a learned continuation value.

The implementation goal is therefore:

```text
exact tail -> one measurable approximate shell -> repeated shells if useful
```

The goal is not to claim that an approximate shell is perfect policy data.

## 3. Keep the first follow-up deliberately small

There are two implementation levels.

### Level 1: one-shell experiment

Build only enough machinery to create and train `D_{K+1}`:

1. Simulate representative games with the frozen `V_K` policy.
2. At selected live roots with `K+2` unfilled cells, retain every legal placement after every reachable final dice request.
3. Back up every retained parent afterstate with frozen `V_K`.
4. Train `V_{K+1}` from `V_K` on the new shell plus exact and preservation rehearsal.
5. Tournament `V_{K+1}` against `V_K`.

Do not initially build recursive child closure, an online replay system, reach-weight estimation, or a fully general curriculum service. Record the diagnostics that would reveal whether those features are needed.

### Level 2: sequential expansion

Automate shell-by-shell generation and training only if the one-shell experiment is useful. Add stronger coverage machinery only when measurements show that missing child coverage, rather than model capacity or optimization, is the limiting factor.

This sequencing is intentional: trying one controlled shell is cheaper and more informative than completing the entire infrastructure before the method has won a game.

## 4. State orientation and terminology

The implementation must use these definitions consistently:

- A live root of depth `k` has `k` unfilled cells before the current player rolls and places.
- A placement from that root creates an afterstate in `D_{k-1}`.
- Backing up `s in D_h` starts from the opponent's live turn with `h` unfilled cells and ends at children in `D_{h-1}`.
- To collect candidate parents in `D_h`, simulate or solve live roots of depth `h+1`.
- A target is stored from the perspective of the player who made the placement represented by the afterstate.
- Every nonterminal stored board is canonicalized with the next player to act as `current_player`; the stored target perspective is explicit and must not be inferred from that field.

For the first approximate shell:

```text
representative live roots at K+2
    -> complete legal placement groups in D_{K+1}
    -> exact full-turn backup through frozen V_K
    -> child leaves in D_K
```

This avoids the off-by-one ambiguity discussed in document 18.

## 5. Data flow

```text
frozen champion V_h
        |
        +-- greedy representative games
        |       |
        |       +-- selected live roots at depth h+2
        |               |
        |               +-- all reachable final requests
        |                       |
        |                       +-- all legal parent placements in D_{h+1}
        |
        +-- frozen full-turn Bellman backup of each parent
                                |
                                +-- labelled D_{h+1} corpus
                                        |
                         exact + older-shell + preservation rehearsal
                                        |
                                     train
                                        |
                                      V_{h+1}
                                        |
                                  tournament gate
```

The generator must never save only the action selected by the current policy. All legal placements for a retained request belong to one decision group and are kept together. Otherwise the value model is trained on the chosen action while expectimax later compares actions it was never trained to rank.

## 6. Extend the corpus schema with target provenance

Implement a versioned schema shared by the exact pilot and the follow-up. Each unique afterstate record should contain, directly or through an indexed side table:

- canonical board state;
- explicit target perspective;
- horizon `h` (`D_h`);
- target win probability;
- `target_kind`, at least `exact`, `bellman_backup`, and `preservation`;
- game id, live-root id, and decision-group/request id;
- exact within-turn probability mass of the request under the frozen reroll policy;
- policy checkpoint hash used to generate the representative game;
- teacher checkpoint hash used for the backup, absent for exact targets;
- tensor encoder version and input layout;
- backup implementation version;
- rules/scoring version;
- curriculum iteration and target-generation version;
- number of child leaves evaluated by the backup;
- child-corpus hash when closure is enforced, otherwise an explicit `unclosed` marker.

Records may be deduplicated by canonical state, but group membership must be represented by references rather than discarded. A single afterstate can occur in multiple decision groups with different empirical importance.

Loading must fail on incompatible rules, encoders, or board layouts. It must also reject silent mixing of backed-up targets from different teacher hashes unless the training manifest explicitly lists that mixture.

Exact targets never acquire a teacher hash and are never overwritten by approximate targets. If an approximate record later becomes exactly solvable, retain the approximate value for diagnostics but use the exact value as the training label.

## 7. Frozen full-turn Bellman backup engine

Add a reusable engine, separate from the exact recursive solver:

```text
src/endgame/bellman_backup.h
src/endgame/bellman_backup.cc
src/endgame/bellman_backup_test.cc
```

Suggested interface:

```cpp
struct BellmanBackupResult {
  double value_for_afterstate_player;
  uint64_t evaluated_child_count;
  double min_child_value;
  double max_child_value;
};

class FrozenBellmanBackup {
 public:
  BellmanBackupResult EvaluateAfterstate(
      const BoardState& canonical_afterstate,
      PlayerId target_perspective,
      const ValueBatchEvaluator& frozen_teacher) const;
};
```

The engine should:

1. Rebuild all derived scoring and legality context from the stored board.
2. Start the next player's pre-roll turn without inventing a concrete roll.
3. Enumerate all chance outcomes and optimal reroll/placement choices with the corrected Lucky Yams logic from document 18.
4. Canonicalize every child afterstate and encode it with the normal model encoder.
5. Batch teacher inference. Because the network accepts a batch prefix, slice each output by the actual batch size before scattering values back into the expectimax computation.
6. Return `1 - opponent_pre_roll_value` in the stored target perspective.

The teacher must be immutable for an entire generated shell. Hash the checkpoint before generation and verify the hash when resuming an interrupted job.

Required tests:

- A constant teacher value `c` produces `1-c` after the perspective conversion.
- On a tiny depth where the exact solver is affordable, a backup using exact child values equals direct exact dynamic programming.
- Seat swap and board canonicalization preserve the intended perspective.
- Lucky Yams first-roll wildcards take their legal maximum placement branch.
- Batched and scalar inference produce identical values within tolerance.
- A partial final inference batch does not read stale outputs.
- Backing `D_h` evaluates only children in `D_{h-1}`.

## 8. Generate the first approximate shell

Add a dedicated offline tool rather than modifying the self-play trainer immediately:

```text
src/tools/endgame_shell_gen.cc
```

Inputs should include:

- frozen policy checkpoint `V_K`;
- frozen backup teacher checkpoint, initially the same `V_K`;
- exact/pilot corpus manifest;
- target shell `K+1`;
- number of simulated games and deterministic seed range;
- selection rate or cap for eligible live roots;
- output shard directory;
- resume manifest.

Generation procedure:

1. Play ordinary greedy 1v1 games with `V_K`, using the same public policy path used in evaluation.
2. Capture eligible live roots with `K+2` unfilled cells.
3. Enumerate all reachable final dice requests for each retained root.
4. For every request, enumerate all legal placements and keep the complete decision group.
5. Accumulate each request's exact probability mass under the frozen within-turn reroll policy.
6. Canonicalize and deduplicate parent afterstates while preserving group references.
7. Evaluate each unique parent with `FrozenBellmanBackup(V_K)`.
8. Write immutable shards and an atomic manifest.

The first experiment intentionally does not require every backed-up child leaf in `D_K` to be present in the stored exact corpus. `V_K` is the continuation teacher. However, the generator must report:

- fraction of child leaves found in the exact corpus;
- mean and percentile absolute error of `V_K` on exact-matching children;
- fraction of parent groups containing at least one exact-corpus child;
- parent target distribution and saturation near 0 or 1;
- `backed_target - V_K(parent)` distribution;
- duplicate rates by state and by decision group.

These measurements diagnose teacher extrapolation without delaying the first real experiment.

Start with a 32-game deterministic smoke corpus. Inspect legality, group completeness, replayability, target range, and exact-corpus joins. Then generate roughly 1,000–2,000 representative games for the first tournament-quality run, adjusting only for measured storage and backup throughput.

## 9. Train `V_{K+1}`

Extend the offline exact-pilot trainer rather than creating another unrelated trainer.

Initialization:

- load model weights from `V_K`;
- initialize a fresh optimizer;
- use explicit sigmoid/BCE configuration rather than relying on incomplete checkpoint config serialization;
- preserve architecture and feature encoding for the first experiment;
- start with learning rate `1e-4`, with early stopping on grouped validation metrics.

Initial batch composition by record count:

| Source | Share |
|---|---:|
| New `D_{K+1}` backed-up groups | 40% |
| Exact `D_1 ... D_K` anchors | 25% |
| Older approximate shells | 20% |
| Representative preservation positions | 15% |

For the first shell there are no older approximate shells, so reassign that 20% equally to exact anchors and preservation data. Sample decision groups atomically; do not split candidates from one request across training and validation.

Primary loss remains pointwise BCE on win probability. Do not add pairwise ranking loss in the first experiment. Report group-ranking statistics as diagnostics so a later change is evidence-driven.

Sample request groups in proportion to their recorded within-turn probability mass, with a documented cap if needed to prevent a few common groups from exhausting a batch. The simulated live roots already estimate between-turn reach under the champion policy; no global game-tree reach calculation is required.

Required metrics:

- BCE and calibration on the new shell;
- BCE and calibration on exact anchors, broken down by `D_h`;
- top-1 agreement and mean chosen-action target loss within complete decision groups;
- prediction drift on the fixed preservation set;
- target and prediction histograms by shell;
- performance split between parents whose children have high versus low exact-corpus hit rates.

Save the last checkpoint, the best validation checkpoint, training manifest, teacher hash, corpus hashes, seed, and all explicit loss settings.

## 10. Gate the one-shell experiment with play

Run a direct paired-seat tournament:

```text
V_{K+1} vs V_K
```

Use the repository's established tournament runner, the same coefficient permutations for both directions, deterministic seeds, and swapped seats. A 5,000-game smoke tournament is enough to catch a clear regression; use at least 30,000 games for the decision run unless observed variance requires more.

Interpret the result together with the training diagnostics:

- **Win plus retained exact accuracy:** proceed to sequential shells.
- **Neutral play, improved shell fit, no preservation damage:** try one bounded change such as mixture weights or learning rate before abandoning it.
- **Exact fit improves but play regresses:** suspect catastrophic forgetting, target-distribution mismatch, or excessive update size.
- **New-shell fit is poor:** suspect capacity/optimization before building child closure.
- **Fit is good only when child exact-corpus hit rate is high:** coverage is a credible limitation; prioritize closure or broader exact frontier sampling.
- **Backed targets are almost identical to the teacher and play is neutral:** the backup may not supply enough policy improvement to justify further shells.

There is no requirement to estimate globally perfect regret. The tournament is the outcome test; exact-anchor error, decision-group ranking, target deltas, and child-hit splits are mechanism diagnostics.

## 11. Automate sequential shells only after the gate passes

Once `V_{K+1}` wins or provides compelling evidence, add a thin orchestration script:

```text
scripts/run_retrograde_curriculum.py
```

For iteration `h -> h+1`, it should:

1. Freeze and hash `V_h`.
2. Generate representative live roots of depth `h+2` under the `V_h` policy.
3. Build complete candidate groups in `D_{h+1}`.
4. Label those parents using one full-turn backup through frozen `V_h`.
5. Train `V_{h+1}` from the weights of `V_h` with fresh optimizer state.
6. Run fixed validation suites.
7. Run the configured tournament gate.
8. Atomically mark the iteration complete only after all artifacts and results exist.

Each shell must use the immediately preceding accepted model as its teacher. Do not generate several future shells from one stale teacher and call them sequential fitted value iteration.

Every iteration directory should contain:

```text
iteration_manifest.json
teacher_checkpoint_hash.txt
generation_manifest.json
train_manifest.json
validation_metrics.json
tournament_result.json
accepted_checkpoint/
```

The orchestration script should be restartable and refuse to overwrite completed shards or accepted checkpoints. Configuration must resolve to explicit values in the manifest; inherited defaults are not sufficient for reproducibility.

Run tournaments often enough to catch accumulated damage without turning every small training choice into a large pre-validation project. Suggested full checkpoints are `K+1`, `8`, `16`, `32`, `64`, `96`, `128`, and `155`, omitting milestones already behind the starting `K`. Between them, use fixed offline suites and shorter smoke tournaments.

## 12. Refresh the representative distribution

At each accepted tournament milestone, generate future roots using the newly accepted model rather than the original pilot checkpoint. This lets the curriculum follow positions its improving policy actually reaches.

Keep a bounded portion of older roots so the training set does not chase only the latest policy distribution. A practical first rule is:

- 70–80% of new root groups from the current accepted model;
- 20–30% replayed from earlier accepted distributions, sampled across shell age.

This is distribution refresh, not exploratory random-board generation. Continue to obtain roots from legal games. Do not inject arbitrary board states unless a later experiment specifically demonstrates a coverage hole that representative play cannot fill.

Greedy games are the initial default. If policy diversity becomes necessary, prefer a small mixture of accepted historical policies before adding action noise, because random exploration can spend most of the solver budget on positions that neither contender reaches.

## 13. Add child closure only if the one-shell evidence earns it

The strongest version of retrograde fitted value iteration keeps the children used by each parent backup inside the trained support of the frozen teacher. That is desirable, but potentially expensive. Implement it after the simple experiment only if child-hit diagnostics correlate with errors or tournament failure.

### Closure invariant

For a retained parent `s in D_h`, every child afterstate in `D_{h-1}` used by its Bellman backup must have one of these labels:

1. an exact label;
2. an accepted label produced in the preceding shell iteration;
3. a newly generated closure label with recorded provenance.

A parent decision group is either fully closed or absent. Never retain only the convenient actions or dice branches.

### Batched closure procedure

1. Enumerate all unique `D_{h-1}` child leaves required by a batch of retained `D_h` parents.
2. Join them against the exact corpus and the accepted `D_{h-1}` corpus.
3. Collect missing children into one dependency wave.
4. If they are within the exact budget, solve them exactly.
5. Otherwise label them with the accepted frozen `V_{h-2}` backup and mark them as closure-generated.
6. Process dependencies bottom-up, train or refresh the affected lower shell once, freeze it, and regenerate the parent labels.

Do not recursively train one model per missing state. Closure must be a batched corpus operation.

If closure exceeds the resource budget, reduce the number of retained parent root groups. Never satisfy the budget by dropping individual children from a retained backup.

Track closure amplification:

```text
unique dependency children / unique representative parents
```

as well as storage, inference calls, exact-solver calls, and wall time per accepted group. These numbers determine whether full closure is affordable at earlier shells.

When every leaf of a backed-up parent is exact, the parent target is itself exact and should be stored as `target_kind=exact_derived`, not `bellman_backup`.

## 14. Balance new knowledge with preservation

As shells accumulate, use a reservoir rather than retaining every generated record at equal probability. Preserve complete decision groups and stratify at least by shell horizon and source policy.

A reasonable starting batch range is:

| Source | Range |
|---|---:|
| Newest shell | 35–45% |
| Exact anchors | 20–30% |
| Older approximate shells | 15–25% |
| General preservation positions | 15–25% |

Choose one fixed composition for a run and record it; do not vary the mix reactively inside an iteration. Exact anchors must remain present all the way to the opening.

If ordinary rehearsal cannot preserve the exact tail, introduce phase-gated residual learning:

```text
prediction(s) = frozen_base(s) + gate(h) * residual(s)
```

where the gate is zero in the protected exact tail and increases outside it. This is a fallback, not the first architecture. It increases deployment complexity and should be justified by observed forgetting.

Avoid resetting the model to the original SP10 checkpoint at each shell. The accepted `V_h` weights are the mechanism by which endgame knowledge moves backward. Reset only optimizer state.

## 15. Diagnostics: required versus optional

The project should measure enough to detect broken machinery and explain obvious failures, but it should not wait for an imaginary global-regret oracle.

Required every shell:

- legality and replay checks;
- target range and NaN checks;
- teacher, policy, corpus, encoder, and rules hashes;
- validation BCE/calibration by shell;
- exact-anchor error by depth;
- complete-group top-1 agreement and chosen-action target loss;
- preservation-set prediction drift;
- target delta from the frozen teacher;
- short play evaluation.

Required at tournament milestones:

- large direct tournament against the immediately preceding accepted checkpoint;
- tournament against the original `V_K` pilot and the SP10 baseline;
- exact-tail and preservation regression report;
- resource report per generated and accepted group.

Optional until a concrete failure motivates them:

- pairwise ranking loss;
- a global game-tree reach model beyond the exact local request masses already recorded;
- active root selection by uncertainty;
- full recursive child closure;
- model topology changes;
- online target generation;
- globally interpreted regret estimates.

Within exact-covered decision groups it is valid to report exact action regret. Outside them, report loss relative to the recorded backed-up targets and name it accordingly; do not call it perfect-policy regret.

## 16. Stop and rollback rules

An iteration is accepted only if its artifacts validate and it does not show a material tournament regression. Keep every preceding accepted checkpoint so rollback is trivial.

Pause automatic expansion when any of these occurs:

- two consecutive shells fail their direct tournament after one bounded retuning attempt each;
- exact-tail error crosses the predeclared tolerance and cannot be restored with mixture changes;
- preservation performance regresses materially;
- target deltas collapse while compute per shell continues to rise;
- closure amplification or storage cost exceeds the declared budget;
- backed targets become poorly calibrated on exact overlap;
- a rules, encoder, or solver change invalidates corpus compatibility.

At a pause, choose among four concrete outcomes:

1. fix a correctness bug and regenerate affected artifacts;
2. change one training variable and rerun the failed shell;
3. add the specific missing coverage mechanism indicated by diagnostics;
4. stop at the strongest accepted checkpoint.

Reaching `D_155` is not itself success. A checkpoint that wins is success; the shell number is only a means to that end.

## 17. Optional self-play consolidation after retrograde expansion

Retrograde training may produce the best standalone model without any further self-play. Treat consolidation as a separate experiment, not an automatic final stage.

If it plateaus or produces brittle distribution-specific behavior, start a fresh self-play run from the best accepted retrograde checkpoint:

1. Use a fresh replay buffer and fresh optimizer state unless a controlled comparison shows value in carrying either over.
2. Continue normal game-outcome learning for ordinary positions.
3. For completed games, replace or augment late afterstate targets with exact corpus labels where available.
4. Sample additional exact and accepted retrograde decision groups into each training window.
5. Preserve target provenance so game outcomes, exact labels, and backed-up labels are separately measurable.

For sampled trajectories, exact late targets can be inserted during the existing reverse pass because the completed board history already supplies the afterstates. Do not solve endgames synchronously in the hot self-play loop; use corpus lookup first and queue misses for an offline job only if that later proves worthwhile.

Gate the consolidated checkpoint against:

- the best retrograde source checkpoint;
- the original `V_K` pilot;
- SP10-500k;
- the human benchmark used by the project, when available under the same evaluation protocol.

If consolidation does not beat the retrograde source, deploy the retrograde source. Self-play is not mandatory ceremonial polishing.

## 18. Proposed file changes

Level 1 should be approximately:

```text
src/endgame/bellman_backup.h
src/endgame/bellman_backup.cc
src/endgame/bellman_backup_test.cc
src/endgame/corpus_schema.h                 # extend pilot schema
src/endgame/corpus_schema.cc
src/tools/endgame_shell_gen.cc
src/tools/endgame_shell_inspect.cc          # may extend pilot inspector
python/train_endgame_value.py               # extend pilot trainer
python/tests/test_endgame_value_data.py
configs/endgame/retrograde_shell.yaml
```

Level 2 adds:

```text
scripts/run_retrograde_curriculum.py
python/endgame/decision_group_reservoir.py
python/tests/test_retrograde_manifest.py
src/tools/endgame_child_closure.cc            # only if evidence requires it
configs/endgame/retrograde_curriculum.yaml
```

Use the repository's actual language and directory conventions when implementation begins; these paths describe component ownership, not permission to create a parallel framework if equivalent code already exists.

## 19. Concrete runbook

### Run A: smoke the backup and schema

1. Build unit tests.
2. Compare approximate backups to direct exact values at tiny horizons.
3. Generate 32 representative games for `D_{K+1}`.
4. Inspect every manifest invariant and replay a sample of decision groups.
5. Verify deterministic regeneration from the same seeds and hashes.

### Run B: one-shell decision experiment

1. Freeze the accepted pilot as `V_K`.
2. Generate 1,000–2,000 representative games' worth of complete `D_{K+1}` groups.
3. Produce and archive the child-hit and target-delta report.
4. Train `V_{K+1}` with the declared mixture.
5. Run offline validation, a 5,000-game smoke tournament, then a 30,000-game decision tournament.
6. Write a one-page result note before changing hyperparameters.

### Run C: bounded replication

If Run B is promising but noisy, repeat it with a new deterministic seed range and no design change. If both runs agree, proceed. If they conflict, resolve evaluation variance before scaling the curriculum.

### Run D: sequential curriculum

1. Enable the orchestration script.
2. Advance one shell at a time from the latest accepted checkpoint.
3. Refresh representative roots at tournament milestones.
4. Stop automatically on the rules in section 16.
5. Add child closure only if the recorded overlap analysis says it is likely to solve the observed failure.

### Run E: optional consolidation

Only after selecting the best retrograde checkpoint, run one fresh self-play consolidation experiment and compare it directly against its source.

## 20. Implementation checklist

### Correctness

- [ ] Exact pilot entry criteria are recorded.
- [ ] Shell indices are checked (`D_h -> D_{h-1}`).
- [ ] Target perspective is explicit and tested.
- [ ] Lucky Yams pre-roll handling is shared with the corrected solver path.
- [ ] Partial inference batches are sliced correctly.
- [ ] Teacher checkpoint is frozen and hash-verified.
- [ ] Complete decision groups remain atomic.
- [ ] Exact labels override approximate labels without erasing provenance.

### Reproducibility

- [ ] Every corpus has immutable shards and an atomic manifest.
- [ ] Policy, teacher, rules, encoder, and corpus hashes are stored.
- [ ] Seeds and resolved configuration are stored.
- [ ] Interrupted generation and training can resume safely.
- [ ] Accepted checkpoints are never overwritten.

### Experiment discipline

- [ ] One-shell experiment precedes curriculum automation.
- [ ] Tournament gates compare against the immediate predecessor.
- [ ] Exact anchors and preservation data remain in every training stage.
- [ ] Failed shells get at most one bounded retuning attempt before diagnosis.
- [ ] Optional machinery is added only for a measured failure mode.
- [ ] The strongest accepted checkpoint remains deployable at every stage.

The default recommendation is therefore: prove one approximate shell, automate only after it wins, move backward with frozen one-step backups and complete action groups, and stop wherever additional shells cease to improve actual play. Reaching the opening and returning to self-play are both optional consequences of evidence, not prerequisites for obtaining value from the exact endgame work.
