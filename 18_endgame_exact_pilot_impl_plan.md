# 18 — Exact-tail warm-start pilot: implementation plan

**Status:** implementation complete; full corpus/training/tournament run pending  
**Date:** 2026-08-05, revised 2026-08-06  
**Scope:** 1v1, SP10/mlp256 value network, exact shells only  
**Design background:** `17_endgame_exact_value_db.md`

> **2026-08-06 revision.** Measurement after the first implementation changed three
> design decisions: decidedness pruning was promoted from non-goal to shipped, the
> terminal shell `D_0` was dropped from the curriculum, and each shell is now balanced
> to a configurable undecided fraction. A proposed pair of decidedness tensor features
> was measured and rejected. Section 15 records the evidence; the affected sections
> below are updated in place.

---

## 1. Objective

Run the smallest trustworthy experiment that answers:

> If the current champion is fine-tuned on exact, representative endgame values—starting at the
> shallowest shell that still carries signal and moving backward through the exactly-solvable
> shells—does the resulting checkpoint play better than the unchanged champion?

The pilot starts from the strongest proven 1v1 mlp256 checkpoint. The initial default is:

```text
checkpoints/mlp-256/selfplay10/checkpoint_step_500000
```

The path must remain a command-line argument rather than being hard-coded. If another checkpoint
has since won a proper head-to-head gate, use that checkpoint and record it in the experiment
manifest.

This is an **offline supervised warm-start experiment**, not another ordinary self-play run:

- generate representative games with the frozen baseline policy;
- compute exact values for their shallow tail positions and immediate counterfactuals;
- warm-start the baseline weights with a fresh optimizer;
- train cumulatively from `D_1` through the practical exact horizon;
- preserve earlier predictions with frozen-baseline targets; and
- decide success with an ordinary NN-vs-NN tournament.

The pilot is intentionally narrower than the full proposal in document 17. It should establish
whether there is a useful signal before the repository acquires a general tablebase, approximate
Bellman shells, online exact anchors or decision-aware regret infrastructure.

## 2. Explicit non-goals for the pilot

Do **not** implement these before the first trained checkpoint is tournamented:

- general memoisation or a global tablebase;
- approximate shells beyond the exact frontier;
- TD(λ) trajectory-anchor integration;
- online exact solving during self-play;
- pairwise/advantage losses;
- serialized V0/V1/V2 hold-decision topology;
- exact-regret reports;
- a hybrid exact-tail tournament participant;
- paired/common-random-number tournament infrastructure;
- active root selection or uncertainty ensembles;
- 2v2 support; or
- an attempt to train all the way back to the opening.

Several of these are good follow-ups. None is required to learn whether exact tail supervision
can improve the already-strong baseline.

**Decidedness pruning was originally on this list and has since been implemented** (§7.4). It
was promoted because it is sound rather than approximate — a pruned value is bit-identical to
brute force up to floating-point, and the equality is asserted in CI — and because it buys ~10×
at live depth 6, which moves the practical `K` from 3 to 6–7. The reasoning that put it on the
non-goal list still applies to everything left above: those items change *what* is computed,
whereas pruning only changes how fast the same value is reached.

## 3. Terminology and horizon convention

Use these names consistently in APIs, logs and filenames:

- **live depth `k`:** number of unfilled cells before the current player's placement decision;
- **afterstate horizon `h`:** number of unfilled cells after an afterstate;
- **`D_h`:** afterstates with horizon `h`;
- **`K`:** deepest afterstate horizon that the exact solver can label at acceptable pilot cost.

A live-depth-`k` solve:

- uses exact request leaves from `D_{k-1}` to choose the live action; and
- returns an exact pre-roll value which, after changing perspective, labels the preceding
  afterstate in `D_k`.

Therefore, if live solving is validated and practical through `k_max`, exact label capability is
`K = k_max`.

The storage density is different from the correctness frontier. One real live-depth-`K` root
provides:

- one on-policy exact root label in `D_K`; and
- a complete immediate request set in `D_{K-1}`.

Getting a complete counterfactual request set in `D_K` would require harvesting a live-depth
`K+1` parent and paying approximately one additional solve shell. The pilot does not require
that. It stores immediate counterfactual coverage through `D_{K-1}` and representative
on-policy roots in `D_K`.

Two shell-level filters apply on top of that (both measured in §15, both configurable):

- **`D_0` is not stored.** A horizon-0 afterstate is a finished game, so its exact value is
  `compute_duel` on a full sheet — pure arithmetic, no dice and no decisions left. Ordinary
  self-play already emits exactly one perfectly-labelled `D_0` example per game, so exact
  supervision there is redundant with data the baseline has already seen millions of times.
  `--min-horizon` (default 1) controls the shallowest stored shell.
- **Coverage is no longer dense.** Each shell is trimmed so that a target fraction of its
  records are *undecided* — positions whose winner is not already forced. Decided positions
  cost almost nothing to produce (they prune instantly) but carry almost no signal, and an
  unfiltered corpus is ~84% of them. `--undecided-fraction` (default 0.85, `0` disables)
  controls the ratio. Some decided records are deliberately retained as anchors.

A third filter removes repeats. The on-policy afterstate at `D_h` is, by construction, one of
the immediate requests of the `D_{h+1}` root, so it is emitted twice — once as `on_policy_root`
under its own `root_id`, once as `immediate_counterfactual` under its parent's. Measured at
`K=7`, that is 3.3% of exact records, and every duplicate group has exactly this shape. The
counterfactual copy is kept, since dropping it would punch a hole in a root's child set.
Deduplication runs before balancing so shell ratios are computed over distinct positions.

The generator also skips solving any root that can no longer contribute: root `h` yields its own
`D_h` label (a duplicate for every `h` below the frontier) plus `D_{h-1}` counterfactuals
(discarded when `h-1 < min`), so the shallowest root is pure waste. The remaining redundancy is
in the search itself — root `h`'s entire computation is a subtree of root `h+1`'s — and
recovering it needs subtree emission, which is still a non-goal. It is worth ~7% of solve time.

Setting `--undecided-fraction 0 --keep-duplicates` restores dense, complete, fully-audited
request groups. Doc 19's child-closed Bellman backup needs that, so a closure run must regenerate
rather than reuse a balanced corpus.

## 4. Minimal experiment flow

```text
frozen champion checkpoint
          |
          v
greedy NN-vs-NN games with normal rules/dice/coefficients
          |
          +--> early on-policy afterstates --> frozen baseline values
          |                                  (preservation corpus)
          |
          +--> final K live roots --> exact pre-roll root values D_1..D_K
                                 \--> exact immediate request values D_1..D_(K-1)
          |
          v
root/game-level train-validation split
          |
          v
per-shell decidedness balancing
          |
          v
warm-started offline training
V_base -> V_1 -> ... -> V_K
          |
          v
unchanged-base vs final-checkpoint tournament
```

Only the final tournament is the playing-strength gate. Exact held-out loss and preservation
drift are training health checks, not substitutes for that gate.

## 5. Milestone 0 — freeze the experiment identity

Before changing behavior, create a run manifest containing:

```text
experiment id
git commit and dirty-worktree marker
baseline checkpoint stem
baseline checkpoint file hash
model metadata (variant, tensor version, input width, architecture, hidden shape)
ruleset (including Lucky Yams)
game-generation seed
train/validation split seed
solver maximum live depth
corpus generator arguments
training arguments
```

Requirements:

- The baseline is 1v1, sigmoid/BCE, and compatible with the current append-only tensor layout.
- The pilot keeps the baseline's architecture, tensor version and input width. Do not combine
  exact-tail training with a V1→V2 tensor migration or a width/capacity change.
- The generator, trainer and tournament all run with the same Lucky Yams rule.
- Use the checkpoint stem without `.model` when calling existing model-loading APIs.

Deliverable: a machine-readable `manifest.json` beside every corpus and trained checkpoint.
The corpus generator additionally writes `preflight_manifest.json` before the first game is
simulated; the final corpus manifest hashes it, and the trainer verifies it before loading data.

## 6. Milestone 1 — make pre-roll evaluation correct

### 6.1 Fix Lucky Yams in the pre-roll operator

Current concrete first-roll Yams positions take the wildcard branch in `solver_resolve`, but the
generic pre-roll average uses ordinary `V2` for those six initial outcomes. Refactor the solver
so the pre-roll computation has one explicit API and substitutes the best legal wildcard request
for each five-of-a-kind initial roll.

Recommended API shape in `src/solver/solver.h`:

```cpp
template <typename Traits>
double solver_compute_pre_roll_ev(
    const BoardStateT<Traits>& board,
    const GameContextT<Traits>& ctx,
    const PrecomputedTables& tables,
    SolverBuffers& buffers);
```

Preconditions:

- `solver_get_requests` has populated the request maps;
- the caller has filled `buffers.evs`; and
- the board identifies the player whose turn is starting.

The API takes `BoardState`, not `GameState`, deliberately: a pre-roll value has no concrete dice
or `rolls_left`, so accepting them invites sentinel-state bugs.

The existing concrete Lucky Yams action branch can remain. Both paths must call the same helper
for mapping each legal cell to its maximum legal wildcard request so they cannot drift apart.

### 6.2 Required tests

Add focused tests to `tests/solver/solver_resolve_test.cc` or a new solver test file:

1. Pre-roll EV changes by exactly the explicit probability-weighted substitution for six Yams
   outcomes when the rule is enabled.
2. The old generic value is retained when the rule is disabled.
3. A concrete first-roll Yams and the corresponding pre-roll term select the same wildcard
   request/value.
4. Transition probability still sums to one.
5. Repeated calls with the same board and request EV vector return the same pre-roll value; the
   public API has no concrete dice or `rolls_left` input.

Acceptance criterion: the corrected solver tests pass before any value is called exact.

## 7. Milestone 2 — implement the shallow exact solver

### 7.1 New library

Add a small ML-independent library:

```text
src/endgame/CMakeLists.txt
src/endgame/exact_solver.h
src/endgame/exact_solver.cc
```

Add `src/endgame` after `src/solver` in the root `CMakeLists.txt`. The library links only to
`engine` and `solver`; corpus generation and training tools add their own model dependency.

Suggested public interface:

```cpp
struct ExactSolveStats {
    uint64_t live_nodes;
    uint64_t request_afterstates;
    uint64_t terminal_nodes;
    double   elapsed_seconds;
};

template <typename Traits>
struct ExactRequestValueT {
    AfterstateRequest        request;
    BoardStateT<Traits>      board;
    int8_t                   perspective_player;
    double                   value;
};

template <typename Traits>
struct ExactLiveEvaluationT {
    double pre_roll_value;  // current player's perspective
    std::vector<ExactRequestValueT<Traits>> immediate_requests;
};

template <typename Traits>
class ExactEndgameSolverT {
public:
    explicit ExactEndgameSolverT(int max_live_depth);

    // Value from perspective_player's perspective.
    double value_afterstate(const BoardStateT<Traits>& board,
                            int perspective_player);

    // Exact value before the initial roll plus the top-level request values
    // needed by corpus generation. Recursive descendants are not emitted.
    ExactLiveEvaluationT<Traits> evaluate_live_pre_roll(
        const BoardStateT<Traits>& board);

    const ExactSolveStats& stats() const;
};
```

Do not add concrete-dice action selection to this class during the pilot. A future hybrid bot can
feed the exact request vector to `solver_resolve`; corpus generation needs only pre-roll and
immediate request values.

The pilot only instantiates `Yams1v1`. Keep the template if it makes reuse of engine types
natural, but reject 2v2 at the tool boundary.

### 7.2 Canonical afterstate representation

Every stored afterstate uses:

- cells, coefficients and `cells_filled` after all `apply_placement` side effects, including
  SS/LS destruction;
- `board.current_player` advanced to the next player for nonterminal states;
- terminal `current_player` left as the engine leaves it; and
- an explicit `perspective_player` equal to the player who made the placement.

This makes the board a valid next-turn position while retaining the tensor/value orientation
explicitly. Never infer perspective from `current_player` at terminality.

Provide one shared helper for constructing an afterstate from a live board and an
`AfterstateRequest`. The exact solver and corpus generator must use that helper.

`GameContext` is not serialized. Whenever a stored board becomes a live solver/tensor input,
reconstruct the full context with `rebuild_context_from_board`, not `init_context`; the latter is
only correct for a fresh board and does not recover upper sums, Golden maxima or scratch flags.

### 7.3 Recursion

For a request made by player `p`:

1. Clone the live `BoardState` and `GameContext`.
2. Call `apply_placement(p, column, row, request.score, ..., update_legal_cache=true)`.
3. If terminal, evaluate `compute_duel` and return `1`, `0` or `0.5` from `p`'s perspective.
4. Otherwise advance `current_player` once.
5. Enumerate the next player's requests.
6. Recursively obtain exact values for those request afterstates from the next player's
   perspective.
7. Feed them to the corrected full-turn pre-roll expectimax.
8. Return `1 - next_player_pre_roll_value` to player `p`.

Do not use `perform_placement`: it would recalculate the request score from arbitrary concrete
dice and roll the next turn through RNG.

Use one `SolverBuffers` scratch object per recursion depth so a child call cannot overwrite its
parent's request maps or DP arrays. Derive live depth from `Traits::kTotalCells - cells_filled`
and assert that it does not exceed the configured maximum.

### 7.4 Deliberate performance limits

The search is otherwise brute force:

- no memoisation;
- no subtree emission;
- no parallelism inside a root; and
- no approximation at the leaves.

Parallelism belongs at the corpus-root level, with one solver instance per worker. This keeps the
recursive solver deterministic and simple.

**Decidedness pruning** (`src/endgame/decided_bound.h`) is the one exception. Before recursing
into a nonterminal afterstate, the solver asks whether the winner is already forced: fill one
player's empty cells with their per-cell maxima, floor the opponent's to zero, and compare the
two extremal `compute_duel` margins. A strict inequality returns 1.0 or 0.0 without search.

This is sound rather than heuristic, but the soundness argument is not obvious and is worth
stating, because `compute_duel` is not a plain score comparison:

- The bound needs the duel margin to be monotone — nondecreasing in a player's own cells and
  clean-column eligibility, nonincreasing in the opponent's. That is not free: the crush
  multiplier is a step function of the two players' *ratio*, and the clean-column bonus drops
  from 200 to 100 once a crush activates, so "more points" is not automatically "better".
- It holds because `is_clean` requires `upper_sum >= 60`, and `cell_sum >= upper_sum`, forcing
  `raw >= 90` whenever a player is clean. That rules out exactly the low-score region where the
  two effects invert. This is a structural identity of any board with non-negative cells, not a
  reachability argument — which is what lets it cover the fabricated boards too.
- Per-cell ceilings apply the full legality test, including the *global* Golden Rule floor and
  the SS/LS interlock. Those can cross and leave a still-open cell with no legal score, and a
  forced SS scratch then destroys a banked LS. Both cases are handled; missing them would only
  loosen the bound, never break it, but they are cheap and the fixtures pin them.
- Verdicts are strict: a margin of exactly zero is a draw, so only a strict inequality decides.

Turning pruning off must not change a single value. It does not, up to ~4e-16: brute force
carries a residue from the dice transition probabilities summing to `1 - 2.554e-15` rather than
exactly 1, so a forced win arrives as `1 - O(1e-15)` where the pruned path returns an exact
`0.0`/`1.0`. Where the two differ, the pruned value is the more accurate one.

### 7.5 Correctness tests

Add:

```text
tests/endgame/CMakeLists.txt
tests/endgame/exact_solver_test.cc
tests/endgame/decided_bound_test.cc
```

Required cases for the decidedness bound:

1. Bounds contain every reachable final margin, checked by exhaustively enumerating all
   continuations from sampled tail boards (400 seeds × horizons 1–3).
2. A decided verdict agrees with every reachable final, including never claiming a draw.
3. Pruned and unpruned search agree on every value, within a tolerance far below anything BCE
   could notice.
4. The cross-player Golden Rule can close the SS window; the bound must notice, and the
   envelope then collapses onto the true range.
5. The per-column cache used by batch callers matches a from-scratch evaluation.

Required cases for the exact solver:

1. `D_0` terminal win/loss/draw from both player perspectives.
2. Live depth 1 against an independently structured final-turn enumerator.
3. At least a small set of live-depth-2 fixtures against a slow reference recursion.
4. Player swap: `V(swapped) = 1 - V(original)` including draws.
5. Lucky Yams at terminal and nonterminal tail roots.
6. SS/LS mutual destruction where the final raw score decreases.
7. Golden Rule, Turbo-only and no-non-Turbo-cell edge cases.
8. Deterministic repeated value and node-count results.
9. Horizon identity: a stored `D_h` value equals one minus the next player's live-depth-`h`
   pre-roll value for `h >= 1`.

Also test tensor equivalence:

```text
generate_tensor_batch(pre-placement board, request, perspective)
==
generate_tensor(canonical stored afterstate board, perspective)
```

Compare only the tensor width consumed by the baseline checkpoint. Run this comparison **with
the DP tables live**: `PRO_YAMS_NO_DP=1` zeroes every DP-derived feature, which would make the
check pass vacuously over precisely the features most likely to disagree. The suite keeps the
fast no-DP default for clean clones and registers a second ctest entry
(`endgame_tensor_equivalence_with_dp`) that re-runs this one test against the mmap'd cache.
Use mid-game fixtures, not just a two-cell tail: a fully-scratched board exercises none of the
DP reach-probability features.

### 7.6 Depth benchmark

Add `src/tools/endgame_exact_bench.cc`. For representative actual tail roots, report by live
depth:

```text
roots solved
median / p90 / maximum wall time
live nodes
request afterstates
terminal nodes
request count at the sampled root
```

Run `k=1..5`, stopping an individual depth when its configured time budget is exceeded. Choose
pilot `K` from this result. Do not promise `K=3` in code or configuration before measuring it.

`--no-decidedness-pruning` measures the unpruned cost for comparison.

Acceptance criterion: choose a practical exact `K`, expected to be small, and record the raw
benchmark output in the pilot manifest.

**Indicative measurement** (20 roots/depth, SP10-500k, pruning on; the 100-root run for the
final `K` choice is still outstanding):

```text
depth  median s/root  summed s   live nodes   speedup vs brute
  3       0.000011      0.0016        192          5.5x
  4       0.000012      0.0110       1369          8.5x
  5       0.000013      0.1441      17625          8.3x
  6       0.000018      1.8417     239457          9.3x
```

Two things to read from this. The median is flat from depth 3 onward because the median root is
already decided and prunes at the root; the mean is entirely tail-driven. And node growth per
depth is 13.6× pruned versus 14.4× brute, so pruning is a ~10× constant, not a lower exponent —
it buys roughly one extra depth. Extrapolated per-root cost: depth 7 ≈ 1.25 s, depth 8 ≈ 17 s.
`K=6` is ~10 CPU-minutes for a 1,500-game corpus; `K=7` is a few minutes across 24 threads.

## 8. Milestone 3 — generate a representative board corpus

### 8.1 New corpus library and tool

Add:

```text
src/endgame/corpus.h
src/endgame/corpus.cc
src/tools/endgame_exact_gen.cc
```

The generator links `endgame`, `engine`, `solver`, `model`, `eval` and libtorch. Reuse the
batched, version-aware game-driving pattern in `src/tools/selfplay_buffer_gen.cc` and
`src/tools/versioned_nn_play_turn.h` rather than performing one tiny model forward per game.

Game generation settings:

- baseline controls both players;
- greedy solver (`temperature=0`, epsilon unavailable/zero);
- no heuristic blending;
- no past-opponent sampling;
- normal random dice and coefficient assignment;
- Lucky Yams identical to baseline training; and
- deterministic base seed recorded in the manifest.

These games supply representative roots. Do not manufacture random partially-filled boards.

### 8.2 What to snapshot from each game

At the beginning of each live turn, snapshot the board/context before the first roll is acted on.
After generation, process the snapshots on CPU:

- For `1 <= k <= K`, exact-solve the actual live root. Store its pre-roll value as the on-policy
  preceding afterstate in `D_k`, from the preceding player's perspective.
- For the same roots, retain every immediate request and its exact value, except those landing
  below `--min-horizon`. These give counterfactual groups in `D_min ... D_{K-1}`.
- For horizons `h > K`, sample on-policy preceding afterstates for preservation and label them
  with the frozen baseline prediction, not the eventual game result.
- Skip the initial game position, which is not a post-placement afterstate.
- Skip the terminal shell entirely (`--min-horizon 1`): see §3.

Then, per split and per shell, trim already-decided exact records down to
`--undecided-fraction`. Trimming runs after sorting, using a deterministic stride over the
existing order, so two runs of the same generator still produce byte-identical shards.
Preservation records are never trimmed. A shell already richer in undecided records than the
target is left untouched, so the achieved fraction can exceed the target but never falls below
it. A fraction of exactly 1.0 is rejected rather than silently applied: it would leave zero
decided anchors, and those anchors are the only thing holding the network's current near-perfect
accuracy on decided positions in place while undecided gradients move the weights (§15).

Storage per game, before balancing:

```text
K on-policy exact root records
+ sum of immediate request counts for live depths min+1..K
+ configured preservation samples
```

Balancing then cuts the exact portion by roughly 5× at `K=3`. Plan game counts accordingly: the
useful yield is undecided records, not total records.

Do not dump recursive subtrees. The solver may visit them to compute an exact value, but the
pilot corpus only emits the actual tail roots and their immediate counterfactual request sets.

### 8.3 Train/validation split

Assign the whole simulated game to train or validation before emitting records, using a stable
hash of `(split_seed, game_id)`. Every actual root, sibling request and preservation record from
that game stays in the same split.

Default split: 90% train / 10% validation.

Track canonical afterstate hashes across the two splits. If the same canonical board,
perspective and ruleset appears on both sides, drop the later **whole game** from the validation
set rather than deleting one child from a counterfactual group.

### 8.4 Pilot file format

Use versioned field-by-field serialization; do not dump `BoardStateT` memory directly.

Header/manifest fields:

```text
magic and schema version
game variant
ruleset and Lucky Yams flag
engine/scoring format version
baseline checkpoint identity
generator seed and split seed
exact minimum horizon and maximum horizon K
undecided-fraction target
record counts by split, horizon and origin kind
decided/undecided and saturated-target counts by shell
per-shell balancing report (undecided, decided before/kept/dropped, achieved fraction)
```

Record fields:

```text
BoardState fields encoded explicitly
perspective_player
horizon h
target probability
target_kind: exact | preserve_baseline
origin_game_id
root_id
origin_kind: on_policy_root | immediate_counterfactual | preservation
request column / row / score when applicable
split: train | validation
```

The canonical key includes the board fields, perspective, variant and ruleset/scoring version.

Write sharded files plus a small JSON manifest, for example:

```text
artifacts/endgame_pilot/sp10_500k_k3/
  manifest.json
  train_000.exactdb
  valid_000.exactdb
```

Do not store tensors. Regenerate them while loading so the board corpus remains usable after an
append-only tensor change. For this pilot, slice generated tensors to the baseline checkpoint's
recorded input width so model architecture is unchanged.

### 8.5 Generator tests and smoke run

Required tests:

- corpus round trip preserves every field and target bit pattern;
- corrupt magic/version/ruleset is rejected;
- every exact record has `min <= h <= K`;
- every preservation record has `h > K`;
- no record has `h < min` (with the default, no terminal `D_0` records at all);
- sibling immediate requests share a root and split;
- all expected requests for a sampled root were emitted exactly once **when balancing is
  disabled**; balancing deliberately breaks group completeness, so the trainer skips its
  group-completeness assertions for a balanced corpus and keeps every other integrity check;
- balancing hits the target fraction per shell, is deterministic, and spares preservation
  records;
- regenerated tensors match the tensors produced at request time; and
- two runs with the same checkpoint/seed produce identical manifest counts and record hashes.

Run a 32-game smoke corpus first. Inspect counts, exact-value distribution, solve time and disk
size before selecting the full pilot game count. A reasonable starting full run is 1,000–2,000
games, but the benchmark and emitted record count decide the actual number.

## 9. Milestone 4 — offline warm-start trainer

### 9.1 New tool

Add:

```text
src/tools/endgame_exact_train.cc
```

Do not modify `TrainingLoopT` for the pilot. The ordinary loop couples game collection, replay
targets, past opponents and periodic heuristic evaluation; the pilot needs a stationary offline
dataset and a simpler failure surface.

The tool should:

1. Read model metadata from the baseline checkpoint.
2. Construct the identical model architecture/input width.
3. Load weights only with `ModelTrainer::load_weights`.
4. Start a fresh Adam optimizer.
5. Load and validate the corpus manifest/rules.
6. Regenerate tensors from boards with explicit perspective.
7. Train stages cumulatively from `h=0` through `h=K`.
8. Save the best/final checkpoint and a sidecar training report at every stage.

Do not load the baseline `.optimizer` or `.buffer` files.

`config_from_checkpoint` does not recover the historical loss choice. After reading architecture
metadata, explicitly set `loss_function=bce`, `output_activation=sigmoid` and the pilot learning
rate before constructing `ModelTrainer`; verify the baseline meets those semantics first.

### 9.2 Stage schedule

The model sequence is:

```text
V_base -> V_min -> ... -> V_K        (V_min is normally V_1; D_0 is not trained)
```

At stage `h`, warm-start from the immediately preceding stage and sample:

```text
50%  exact records from the newest shell D_h
25%  exact records from older shells D_min..D_(h-1)
25%  preservation records with h > K
```

At the first stage there is no older shell, so its 25% share folds into the newest pool, giving
75% newest and 25% preservation. Treat these as configurable starting ratios, not the result of
a hyperparameter search.

For the sparse top shell `D_K`, distinguish on-policy root records from the denser
counterfactual shells below it. Cap its repeat factor so a small number of roots cannot dominate
training merely because the sampler targets 50% newest-shell examples.

`--max-record-repeat` bounds how often a single record may be drawn within its own stage, and
it applies to **every** stage, not just the frontier. Shell sizes are U-shaped: `D_1` is small
because it is mostly already-decided and gets trimmed, `D_K` is small because it holds one
on-policy root per game, and the middle shells are an order of magnitude larger. At `K=7` with
32k games, `D_1` and `D_7` hold ~21k records each while `D_6` holds ~344k — so a frontier-only
cap left `D_1` replaying its pool ~1,950 times per stage while `D_7` was held to 100.

Cap the **share of each batch**, not the number of steps: spending the repeat budget on step
count instead ends the stage after a handful of updates and starves the older shells and the
preservation pool, which are not scarce and still need rehearsing. At pilot scale the
step-capping form reduced the final stage from 10,000 steps to about 32. The freed batch slots
go back to older/preservation in the stage's own ratio, and each stage reports its
`effective_repeat`. With a cap of 100 at 32k games the newest share sizes itself per shell —
roughly 210 examples for `D_1`, 3,441 for `D_6`, 208 for `D_7`, out of 8,192.

Use BCE with soft probability targets for both exact and preservation samples. Matching a frozen
baseline probability gives zero expected gradient even though the preservation BCE itself has
non-zero entropy.

### 9.3 Learning-rate and step defaults

Begin conservatively:

- fresh optimizer;
- learning rate below the original SP10 initial rate, initially `1e-4`;
- fixed steps per stage, initially 5,000–10,000;
- batch size based on GPU memory, initially 8,192 if the existing model handles it; and
- no learning-rate backoff or self-play evaluation inside the offline tool.

These values belong in command-line arguments and the report. The purpose is one credible pilot,
not a grid search. If a stage cannot fit its training data, diagnose that before adding arms.

### 9.4 Minimal health metrics

Every fixed evaluation interval, record only:

```text
training BCE by sample purpose
validation BCE by exact horizon
baseline checkpoint BCE on the same exact validation records
mean and p95 absolute prediction error on exact records
mean and p95 absolute drift on preservation records
prediction mean and saturation counts near 0/1
```

Save the stage checkpoint with the lowest cumulative exact validation BCE, provided preservation
drift has not catastrophically increased. Do not create a complicated composite score. If that
condition is ambiguous, retain both best-exact and final checkpoints and let the tournament
decide.

No exact regret, Bellman residual, rollout calibration or heuristic win-rate gate is required.

### 9.5 Reproducibility

The trainer accepts an explicit seed and uses deterministic index sequences for corpus sampling.
Each stage report records:

```text
input checkpoint hash
input corpus manifest hash
seed
stage horizon
steps and examples consumed by purpose
learning rate and batch size
best/final metrics
output checkpoint hash
wall time
```

Save outputs under a new directory; never overwrite the baseline checkpoint.

## 10. Milestone 5 — tournament the result

### 10.1 Primary comparison

Use the existing tournament manager/UI to run:

```text
SP10-500k baseline
vs
final V_K exact-tail pilot checkpoint
```

Both are ordinary NN participants using the unchanged production expectimax solver. This tests
whether the learned value changes improve the entire policy, not merely whether an exact solver
can take over the final turns.

Use `tools/tournament_report.py` to save and analyze the raw result. Balance seats as the current
tournament already does.

### 10.2 Economical evaluation schedule

Avoid tournamenting every shell before the main result:

1. Run a small 5,000-game smoke tournament only to detect a collapse.
2. If it is not clearly losing, run the existing 30,000-game final comparison.
3. If the final result is close/inconclusive, repeat the training seed or tournament before
   building new diagnostics.

The deployment/research decision uses match score including draws. Report wins, losses, draws,
seat breakdown, average duel margin and the uncertainty interval produced by the existing report
tool.

### 10.3 Interpretation

- **Clear win:** the pilot succeeded. Preserve all artifacts and proceed to the next design
  discussion: more roots, stronger preservation, or the first post-frontier shell.
- **Clear loss with large preservation drift:** the exact signal probably damaged unsolved
  phases. Test stronger preservation or a phase-gated residual before questioning the solver.
- **Clear loss with poor exact fit:** fix offline training/capacity before extending horizons.
- **Clear loss despite good exact fit and low preservation drift:** exact-value improvement did
  not convert under this coverage/training design. Only then add decision-aware diagnostics.
- **Inconclusive:** repeat once with a new training seed or more games. Do not infer success from
  held-out BCE alone.

The hybrid exact-tail tournament remains useful but does not block this pilot and is not part of
the minimum implementation.

## 11. Milestone 6 — decision after the pilot

If the exact-shell pilot wins, choose one next step at a time:

1. **Coverage refresh:** generate games using the improved greedy checkpoint and repeat the same
   exact-shell training mix.
2. **More exact data:** increase game/root count at the already validated `K`.
3. **One approximate shell:** design child-closed frozen Bellman backup for `D_{K+1}`.
4. **Self-play consolidation:** add fixed exact injection and sampled online exact anchors.
5. **Production shape:** compare preservation rehearsal with a phase-gated endgame residual.

Do not immediately implement all five. The tournament result and observed failure mode determine
which one has the highest information value.

If the pilot does not win, keep the validated exact solver and corpus. They still support later
audits, a hybrid bot, or an exact leaf for MC search without committing to retrograde training.

## 12. Proposed file changes

### Existing files

```text
CMakeLists.txt                         add src/endgame
.gitignore                             ignore artifacts/endgame_pilot/
src/solver/solver.h                    explicit corrected pre-roll API
src/solver/solver.cc                   Lucky Yams-aware pre-roll; V1 reroll gate
src/engine/duel.h                      single-column duel contribution
src/engine/duel.cc                     compute_duel_column extracted from compute_duel_columns
src/tools/CMakeLists.txt               add bench/generator/trainer targets
tests/CMakeLists.txt                   add endgame tests
tests/solver/solver_resolve_test.cc     Lucky Yams/pre-roll regression tests
```

### New files

```text
src/endgame/CMakeLists.txt
src/endgame/exact_solver.h
src/endgame/exact_solver.cc
src/endgame/decided_bound.h
src/endgame/decided_bound.cc
src/endgame/corpus.h
src/endgame/corpus.cc
src/tools/endgame_baseline_contract.h
src/tools/endgame_manifest.h
src/tools/endgame_exact_bench.cc
src/tools/endgame_exact_gen.cc
src/tools/endgame_exact_train.cc
src/tools/endgame_decided_probe.cc
tests/endgame/CMakeLists.txt
tests/endgame/exact_solver_test.cc
tests/endgame/decided_bound_test.cc
tests/endgame/corpus_test.cc
tests/endgame/generator_integration_test.cmake
```

Avoid modifying the self-play worker, replay buffer or main training loop during the pilot.

## 13. Proposed command-line runbook

The exact flags can change during implementation, but the tools should support this workflow:

After selecting `K` from the benchmark, write a preflight experiment spec before generating any
games. The generator hashes and embeds it in the corpus manifest, and the trainer refuses to run
with different arguments. For example:

```json
{
  "schema_version": 1,
  "experiment_id": "sp10-500k-kK",
  "training": {
    "min_horizon": 1,
    "max_horizon": 3,
    "steps_per_stage": 10000,
    "batch_size": 8192,
    "learning_rate": 0.0001,
    "eval_every": 1000,
    "eval_chunk": 8192,
    "eval_cap_per_pool": 50000,
    "tensor_threads": 24,
    "max_preservation_p95": 0.20,
    "max_record_repeat": 100,
    "seed": 1701
  }
}
```

Save it as `artifacts/endgame_pilot/experiment_spec.json`, replacing the example horizon and
thread count with the selected values.

```bash
cmake --build build -j --target solver_tests endgame_tests \
  endgame_exact_bench endgame_exact_gen endgame_exact_train

ctest --test-dir build --output-on-failure \
  -R 'solver_tests|endgame_tests'

./build/src/tools/endgame_exact_bench \
  --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
  --lucky-yams \
  --max-live-depth 7 \
  --roots-per-depth 100 \
  --seed 20260805 \
  --json-out artifacts/endgame_pilot/benchmark.json

./build/src/tools/endgame_exact_gen \
  --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
  --benchmark-report artifacts/endgame_pilot/benchmark.json \
  --experiment-spec artifacts/endgame_pilot/experiment_spec.json \
  --lucky-yams \
  --min-horizon 1 \
  --max-horizon K \
  --undecided-fraction 0.85 \
  --games 32 \
  --preservation-per-game 32 \
  --seed 20260805 \
  --split-seed 1701 \
  --out artifacts/endgame_pilot/smoke

./build/src/tools/endgame_exact_gen \
  --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
  --benchmark-report artifacts/endgame_pilot/benchmark.json \
  --experiment-spec artifacts/endgame_pilot/experiment_spec.json \
  --lucky-yams \
  --min-horizon 1 \
  --max-horizon K \
  --undecided-fraction 0.85 \
  --games PILOT_GAME_COUNT \
  --preservation-per-game 32 \
  --seed 20260805 \
  --split-seed 1701 \
  --out artifacts/endgame_pilot/sp10_500k

./build/src/tools/endgame_exact_train \
  --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
  --corpus artifacts/endgame_pilot/sp10_500k/manifest.json \
  --min-horizon 1 \
  --max-horizon K \
  --steps-per-stage 10000 \
  --batch-size 8192 \
  --learning-rate 0.0001 \
  --eval-every 1000 \
  --eval-chunk 8192 \
  --eval-cap-per-pool 50000 \
  --tensor-threads 24 \
  --max-preservation-p95 0.20 \
  --max-record-repeat 100 \
  --seed 1701 \
  --out checkpoints/endgame_pilot/sp10_500k
```

`K` and `PILOT_GAME_COUNT` are chosen from measured solve time and emitted corpus size. They are
placeholders, not shell variables the tools should accept literally. `PILOT_GAME_COUNT` should be
sized by the **undecided** record yield after balancing, not by total records: at `K=3`, 200 games
yielded 605 undecided exact records, so a ~50k pool needs on the order of 16k games. Deeper `K` is
the cheaper route to the same volume, since the undecided share per shell roughly doubles from
`D_1` to `D_6` and deeper roots emit larger counterfactual groups.

Before generating, it is worth re-running the probe against the chosen baseline:

```bash
./build/src/tools/endgame_decided_probe \
  --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
  --lucky-yams --games 500 --gate-horizon 15 \
  --exact-horizon 6 --exact-threads 20 \
  --json-out artifacts/endgame_pilot/decided_probe.json
```

Then start the existing tournament with the baseline and final stage checkpoint, save the raw
JSON, and analyze it with:

```bash
python3 tools/tournament_report.py saved_tournament.json \
  --ref SP10-500k \
  --boot 1000
```

## 14. Implementation sequence and acceptance checklist

### Step A — solver prerequisite

- [x] Correct Lucky Yams pre-roll.
- [x] Add explicit dice-independent pre-roll API.
- [x] Gate the V1 reroll layer on the Turbo-only force-place rule.
- [x] All existing solver tests pass.
- [x] New Lucky Yams regression tests pass.

### Step B — exact solver

- [x] Implement terminal/perspective logic.
- [x] Implement recursive request evaluation using the existing turn solver.
- [x] Pass independent live-depth-1 tests.
- [x] Pass selected live-depth-2 fixtures and engine edge cases.
- [x] Implement decidedness pruning and pin pruned-vs-brute equality in CI.
- [x] Benchmark live depths (20 roots/depth; ~10x speedup, `K=6-7` affordable).
- [ ] Re-run the benchmark at 100 roots/depth and freeze `K`.

### Step C — corpus

- [x] Generate games only from the frozen greedy baseline policy.
- [x] Emit on-policy exact roots through `D_K`.
- [x] Emit immediate request sets through `D_{K-1}`, skipping `D_0`.
- [x] Balance each shell to the configured undecided fraction.
- [x] Emit early-position baseline-preservation records.
- [x] Split by whole game.
- [x] Pass serialization, tensor-equivalence and determinism tests.
- [x] Complete and inspect a 32-game smoke corpus.
- [ ] Generate the fixed pilot corpus and freeze its manifest.

### Step D — training

- [x] Load baseline weights without optimizer or replay buffer.
- [x] Keep model architecture and tensor width unchanged.
- [x] Train cumulatively `D_1 -> ... -> D_K` with preservation.
- [x] Save every stage and its metrics/report.
- [ ] Confirm exact validation loss improves.
- [ ] Confirm preservation predictions have not collapsed.

### Step E — final measurement

- [ ] Run collapse-smoke tournament.
- [ ] Run final baseline-vs-pilot tournament.
- [ ] Save raw tournament JSON and report.
- [ ] Record the decision and next step in the experiment manifest.

The pilot is complete when the final tournament is analyzed. It is not necessary to implement
post-frontier training, exact regret or online consolidation to call this experiment complete.

## 15. Measured evidence behind the 2026-08-06 revisions

Every number below comes from tools in this repository against
`checkpoints/mlp-256/selfplay10/checkpoint_step_500000`, and each is reproducible.

### 15.1 The baseline is already exact on decided positions

`endgame_decided_probe`, 500 greedy games, 78,000 on-policy afterstates. Inside a
`horizon < 15` window, 40.6% of afterstates are already decided, and on those:

```text
decided-win   n=1392   mean p 0.9985   MAE 0.0015   p95 0.0073   BCE 0.0015
decided-loss  n=1451   mean p 0.0032   MAE 0.0032   p95 0.0145   BCE 0.0033
error > 0.10: 5 of 2843 (0.18%)
```

Accuracy *improves* with horizon (MAE 0.0001 by `h=12`). The worst decided shell is `D_0`
itself, at MAE 0.0055 — which is still negligible, and is the direct evidence for dropping it.

### 15.2 The endgame error is real, and it is all in the undecided half

Same tool with `--exact-horizon 6`, comparing predictions to exact `V*`:

```text
horizons 1..6      n      MAE      p95      BCE     err>0.10
decided          1920   0.0029   0.0138   0.0030    0.3%
undecided        1080   0.0518   0.2007   0.2779   15.6%
```

**17.7x worse in MAE, 93x in BCE.** This reconciles with
`rollout_calibration_results.md` §4, which found endgame error rising 7x across turn buckets:
that study bucketed by turn index over *all* positions, and turns 128–155 are horizons 1–28
where only ~21% are decided. Both results hold; the error lives in the undecided positions.
Mean exact `V*` for undecided tail positions sits near 0.50 from `h=2` onward — genuine
coin-flips, not lopsided positions. This is the pilot's target signal, now measured directly
against exact truth rather than rollout estimates.

### 15.3 An unbalanced corpus is mostly dead weight

`endgame_exact_gen`, 200 games, `K=3`, before balancing:

```text
shell   records  decided  decided%
D_0         836      836    100.0%
D_1        1061      922     86.9%
D_2        1791     1385     77.3%
D_3         177      117     66.1%
TOTAL      3865     3260     84.3%
target deciles: [1501, 54, 11, 4, 3, 1, 13, 11, 83, 2184]   (95.3% saturated)
```

84% of the corpus is positions the baseline values to MAE 0.003, and the signal density roughly
doubles per shell with depth. Hence `--min-horizon 1` and `--undecided-fraction`; hence also the
advice in §13 to size the run by undecided yield and to prefer deeper `K` over more games.

### 15.4 Decidedness tensor features: measured and rejected

A proposal to add two input features (decided-for-me, decided-against-me) so the network could
shortcut positions it currently has to derive arithmetically. Cost is not the objection —
gated at `horizon < 15` it is **+0.13% of self-play CPU**, because although the gate covers 9%
of turns it covers only **0.89% of afterstates**: the endgame has few empty cells and therefore
few candidate placements, and tensor cost scales with afterstates. (`generate_tensor_batch` is
80.8% of self-play CPU; ungated the feature would cost +74% of that naively, +13% with the
column-incremental form.)

It was rejected because §15.1 shows nothing to recover: a perfect feature would move overall
BCE by ~7e-5. The capacity argument — that the shortcut would free weights for undecided
decisions — predicts visible error on decided positions, and there is none. Do not revisit
without new evidence of that error; the probe measures it directly.

The `decided_bound` work still pays for itself through pruning (§7.4) and through the corpus
balancing above.
