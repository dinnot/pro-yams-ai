# Review of the exact endgame value database proposal

**Date:** 2026-08-05  
**Reviews:** `17_endgame_exact_value_db.md`  
**Conclusion:** build the exact solver and hybrid bot, but redesign the training
pipeline around an explicit retrograde curriculum rather than relying primarily
on passive TD(lambda) propagation.

---

## 1. Executive summary

The core proposal is good. Exact endgame values are the cleanest external
target currently available to this project, and they directly address a real
measured weakness: SP10's reducible value error is concentrated late in the
game. A correct shallow tablebase is worth building even if it never becomes a
training dataset, because it can:

- measure how much strength is available in perfect last-k play;
- run directly as a hybrid endgame bot;
- audit recorded human games for exact late-game regret;
- provide noiseless labels for training and validation; and
- serve as a leaf oracle for deeper search or fitted value iteration.

However, the complete database and training design should not be implemented
unchanged. The main issues are:

1. The existing `pre_roll_ev` is not exact while the Lucky Yams first-roll rule
   is enabled.
2. TD(lambda) propagates values along sampled trajectories, but the expectimax
   policy depends on the values of all counterfactual afterstates. A fitted
   boundary does not automatically imply correct earlier action rankings.
3. Dumping every afterstate in a k=3 subtree produces far more data than the
   sizing section suggests, with the terminal layer dominating the corpus.
4. Exact labels do not become stale; only their sampled state distribution
   does. A fixed offline corpus is better for the first controlled experiments
   than synchronous online generation.
5. `BoardState` needs explicit perspective, schema and ruleset metadata to be a
   durable dataset record.
6. Random position-level validation splits leak highly correlated siblings.
7. High-count rollouts under the NN policy validate V^pi, not V*.
8. A curriculum trained only on endgame positions can disturb unopened
   early-game predictions because all phases share one MLP.

The preferred training design is retrograde fitted value iteration:

1. Train on terminal afterstates and all counterfactual final placements.
2. Add positions with one placement remaining, then two, then three.
3. Use exact V* labels while brute force remains practical.
4. Beyond that frontier, freeze the previous model and compute the next shell
   through one deterministic full-turn Bellman backup.
5. Keep all older shells in the training mix and protect unopened positions
   with either a phase-gated residual model or preservation distillation.
6. Refresh sampled roots under each improved greedy policy, without adding
   temperature exploration.

This changes the original mechanism from "anchor and hope TD carries it
backward" to "perform controlled backward induction one placement at a time."

---

## 2. Relevant repository architecture

The repository is already well suited to this work.

- `src/engine/` contains a templated 1v1/2v2 C++ engine. `BoardStateT` is the
  compact source of truth; `GameContextT` contains derived caches and can be
  reconstructed from a board.
- The rules include six constrained columns, the global Golden Rule, SS/LS
  interlock and retroactive mutual destruction, upper and clean bonuses, crush
  multipliers, and the Lucky Yams first-roll wildcard.
- `src/solver/solver.cc` enumerates placement afterstates and performs exact
  within-turn dice/hold expectimax. The network supplies cardinal values for
  placement afterstates.
- `src/self_play/` runs many games asynchronously, batches NN inference, and
  records one chosen afterstate per placement.
- `src/self_play/training_data.cc` builds MC, TD(0), or TD(lambda) targets. The
  current SP10 line uses TD(lambda=0.95), BCE, a 1M-sample replay buffer and
  nearly greedy self-play.
- SP10 is a 3x256 MLP trained on the 986-feature V1 tensor. The current engine
  can emit the 1010-feature V2 layout with Group G appended.
- `src/solver/mc_bot.cc` implements rollout-enhanced action selection.
- `src/tools/rollout_calibration.cc` measures on-policy V^pi calibration.
- `src/eval/tournament.cc` and `tools/tournament_report.py` provide the actual
  strength gate.
- `recorded_games/` contains complete public game histories, including dice,
  holds and placements, so historical decisions can be reconstructed and
  audited.

The recorded public-play data is directionally consistent with the statement
that mlp256 beats humans more often than not. Across the 450k, 475k and 500k
SP10 deployments there are 290 completed 1v1 human games and the bot's match
score is 55.9%. This is observational data with changing users and no paired
control, not a model-ranking experiment. The 500k checkpoint alone has only 62
completed games, so its checkpoint-specific estimate is still very uncertain.

The implication is important: this is now marginal-strength, robustness and
visible-blunder work, not a project to make the bot merely viable.

---

## 3. What the original proposal gets right

### 3.1 Exact V* is a genuinely external target

All ordinary self-play targets ultimately depend on the current policy. Exact
endgame values do not. They can move the learner away from a self-consistent
V^pi solution and provide an unambiguous validation target.

### 3.2 Cardinal values really are required

The expectimax solver does not merely rank final actions. It compares hold
masks through weighted sums over different dice distributions:

```text
V0[dice]       = max_placement V(afterstate)
EV[hold]       = sum_next_dice P(next_dice | hold) * V0[next_dice]
V1[dice]       = max(stop_value, max_hold EV[hold])
```

An ordinal policy label cannot replace these values. Incorrect calibration can
change the sums unequally and flip the chosen hold.

### 3.3 Reusing the turn solver is the right implementation

The existing request enumeration, score tables, transition probabilities and
V0/V1/V2 layers are exactly the machinery an endgame solver needs. Recursive
search should supply exact values for `buffers.evs`; `solver_resolve` should
continue to perform the within-turn optimization.

### 3.4 Board records are preferable to tensor records

Regenerating tensors from boards lets a corpus survive append-only tensor
changes. It is also much smaller than storing 986 or 1010 floats per example.
The durable record needs more fields than `BoardState` alone, but the basic
choice is correct.

### 3.5 The hybrid tournament is the right first strength experiment

Giving one SP10 player the exact solver for its last k placements answers the
direct question without training confounds. It should be run at k=1, k=2 and
k=3 as soon as those depths are validated.

### 3.6 The measurement hierarchy is correct

- Exact held-out error measures whether the intended mechanism engaged.
- Heuristic evaluation remains a collapse detector.
- Head-to-head tournaments decide playing strength.
- On-policy rollout-calibration headroom is not a valid post-intervention
  strength measure once the target moves from V^pi toward V*.

### 3.7 Injection and target truncation belong together

If ordinary endgame trajectory targets remain V^pi-flavoured while the exact
corpus says V*, the shared network receives conflicting supervision in the
same region. Any future self-play consolidation should attach exact anchors to
covered trajectories as well as inject exact supervised samples.

---

## 4. Correctness and implementation issues

### 4.1 `pre_roll_ev` currently misses Lucky Yams

`GameRules::yams_first_roll_bonus` defaults to true. On a concrete first-roll
Yams, `solver_resolve` has a special branch that chooses the maximum legal
wildcard placement and treats rerolling as dominated.

The generic `compute_pre_roll_ev` path does not apply that special branch while
constructing V2. It computes ordinary dice-derived stop and hold values for
all 252 dice states and averages those values. Consequently the six first-roll
five-of-a-kind outcomes are valued as ordinary rolls rather than Lucky Yams
wildcards.

The affected probability is:

```text
6 / 6^5 = 1 / 1296 = 0.07716%
```

That is small enough to be irrelevant to most approximate play, but large
enough to invalidate an exact tablebase. The pre-roll operator must replace
those outcomes with the best legal Lucky Yams request before Phase 1 values can
be called exact.

### 4.2 Perspective must be explicit in the dataset

Current training tensors are generated from the placing player's perspective
before `perform_placement` advances the turn. A stored nonterminal afterstate
will normally identify the next player, while a terminal placement does not
rotate `board.current_player` at all.

Inferring label orientation from `BoardState::current_player` is therefore
fragile. Each record should include `perspective_player` explicitly.

### 4.3 Raw struct serialization is not a durable file format

`BoardStateT` is trivially copyable, but a raw struct dump can still depend on
padding, ABI and endianness. More importantly, an exact value is only exact for
the rules and scoring implementation that generated it.

A corpus needs at least:

```text
file magic
schema version
game variant
ruleset hash / Lucky Yams flag
engine or scoring version
BoardState fields
perspective player
exact value
remaining horizon
origin root/game id
```

Decision-aware training should additionally retain `decision_id`, reach
weight, and exact regret.

### 4.4 Decidedness bounds must allow score destruction

SS/LS mutual destruction makes final raw score non-monotone. Placing a scratch
in SS can turn an already positive LS into zero, and vice versa. A sound
relaxation cannot assume that a player's final raw score is at least its
current raw score.

The per-column bound must over-approximate:

- retroactive SS/LS loss;
- upper-bonus discontinuities;
- whether clean status is still possible or already impossible;
- both clean-bonus values, 100 and 200; and
- every crush multiplier that could be induced by a final raw-score pair.

For an upper bound, impossible combinations may be included deliberately. For
a lower bound, the relaxation must be equally conservative in the opposite
direction. A false decided result poisons the only ground truth in the system.

### 4.5 Old replay samples can fight the new anchor

Warm-starting from an SP10 checkpoint and its existing replay buffer leaves a
large population of V^pi-flavoured endgame samples in training. Those cannot be
relabelled reliably because the replay buffer stores tensors rather than
boards.

The first exact-target experiment should warm-start model weights, and perhaps
optimizer state if desired, but start with a fresh replay buffer or a newly
constructed controlled buffer.

---

## 5. Limits of the original TD cascade argument

The TD(lambda) recursion is:

```text
g[i] = (1-lambda) * v[i+1] + lambda * g[i+1]
```

An exact boundary therefore influences earlier sampled trajectory targets.
This is real and useful. It does not, by itself, guarantee policy improvement
at earlier turns.

The current replay path records one chosen afterstate per placement. At play
time, however, the solver evaluates every legal `(cell, score)` request. At the
turn immediately outside the exact frontier, only the afterstate actually
entered by self-play is certain to have a direct anchored descendant. The
alternative afterstates needed to change the argmax may remain unlabelled.

Generalization could fill the gap, but that is an empirical mechanism, not a
consequence of TD(lambda). The statement "greedy(V*) is optimal" only applies
if V* is fitted over the complete action-relevant afterstate distribution.
Low held-out error on sampled tail boards does not establish that condition.

This is the main reason to preserve complete decision groups and to prefer an
explicit retrograde curriculum.

---

## 6. The subtree-harvesting sizing problem

The original document says that a k=3 root visits around 10^4 turn nodes, with
each node evaluating 50-150 afterstates. Those two estimates imply roughly:

```text
0.5 million to 1.5 million afterstate records per root
```

They do not imply 10^6-10^7 positions from a few thousand roots; they imply
that range from tens of roots and potentially billions of raw records from a
few thousand.

The largest layer is also likely to be terminal counterfactual afterstates.
They are useful because normal self-play only records the chosen terminal
placement, but they are numerous, usually easy, and can dominate both storage
and gradients.

Before choosing a corpus size or online solve rate, benchmark real roots and
record:

- turn nodes by remaining depth;
- raw and unique afterstates by depth;
- transposition/deduplication rate;
- terminal versus nonterminal fraction;
- value distribution;
- exact action-gap and regret distribution;
- bytes emitted per root; and
- solve time with and without data emission.

Do not dump the whole tree blindly. Use a bounded reservoir that:

- keeps complete decision groups;
- keeps difficult nonterminal frontier states;
- balances remaining horizons;
- balances values near 0, 0.5 and 1;
- downsamples decided and redundant terminal states; and
- prioritizes small action gaps, large current-model regret or checkpoint
  disagreement.

Uniformly sampling stored afterstates also does not reflect their importance
inside expectimax. Rare score branches and common branches appear once each in
the request set but carry different probability mass in the Bellman backup.
Store reach/probability weights even if the first experiment chooses not to
use them.

---

## 7. Offline generation before online generation

Exact values do not become stale. A board's V* changes only if the game rules
or scoring implementation changes. What becomes stale is the distribution of
boards harvested from an older policy.

For the first experiment, a fixed offline corpus is preferable because it:

- gives every training arm identical data;
- makes injection-fraction comparisons controlled;
- makes failures reproducible;
- decouples solver CPU load and disk output from self-play throughput;
- avoids turning a training run into an unrepeatable data-generation run; and
- can include SP10 trajectories, human trajectories and deliberately selected
  hard roots.

If the learned policy moves materially, refresh the corpus periodically from
the new greedy policy. This is a DAgger-like distribution update and does not
require reintroducing high-temperature exploration.

Online generation may eventually be useful as a bounded background refresh,
but it is not strictly better and should not be required by the first version.

---

## 8. MC labels and the current expectimax architecture

There are three different objects that can be confused under "MC labels":

1. A terminal rollout result for one afterstate.
2. A cardinal estimate of every afterstate under a continuation policy.
3. A search decision saying which current candidate appears best.

The existing MC bot is useful primarily for the third object. It narrows to
promising candidates, rolls out their continuations, and improves the next
action. That does not directly supply the calibrated value for every request
consumed by V0/V1/V2.

MC can in principle estimate those cardinal values, but resolving differences
around 10^-3 for 50-150 afterstates is expensive, especially in lopsided
endgames. Exact values are therefore the better endgame target.

It is still too strong to say that every biased MC teacher leaves the fixed
point unchanged. A genuinely stronger search policy can teach a different
policy even though it is not optimal. Search-improved policy distillation is a
valid form of expert iteration. The useful distinction is:

- cheap rollouts under the same continuation policy mostly reproduce V^pi;
- a stronger search policy can provide policy improvement;
- neither automatically supplies a sufficiently accurate full cardinal value
  vector for the current expectimax solver; and
- exact endgame values are the cleanest leaf oracle for either approach.

A promising combination is to use the exact tablebase as the terminal leaf of
midgame MC search. Rollouts then stop at the exact frontier instead of sampling
the noisy tail to completion.

---

## 9. Preferred design: retrograde fitted value iteration

### 9.1 Define horizon shells precisely

Let `D_h` contain afterstates with `h` placements remaining *after* that
afterstate:

```text
D_0  terminal afterstates, cells_filled = 156
D_1  afterstates from which the opponent has one placement left
D_2  afterstates with two placements left
...
```

With zero-based trajectory indexing, the chosen step-155 afterstate is already
terminal and already receives the exact match result in today's TD recursion.
The new information in `D_0` is the complete set of counterfactual terminal
placements, not the chosen terminal result itself.

The first genuinely new stochastic values are in `D_1`, where the opponent has
one full turn remaining.

### 9.2 Exact stages

If exact solving is practical through horizon K, build exact datasets
`D_0 ... D_K` and train cumulatively:

```text
V_0 = train(SP10 warm start, D_0)
V_1 = train(V_0 warm start, D_0 union D_1)
V_2 = train(V_1 warm start, D_0 union D_1 union D_2)
...
V_K = train(V_{K-1} warm start, D_0 union ... union D_K)
```

Training the exact shells jointly is also valid because their labels are
noiseless. Staging them is useful mainly for optimization diagnostics and for
detecting the first horizon the network cannot fit.

### 9.3 Extend beyond brute-force depth with deterministic backups

Freeze `V_K`. For an afterstate `s` in `D_{K+1}`, the next player is about to
start a turn. Use the existing full-turn expectimax with `V_K` at its placement
leaves:

```text
y_{K+1}(s) = 1 - PreRollExpectimax(V_K, next_player_turn_after(s))
```

Then train `V_{K+1}` on all cumulative shells and freeze it. Repeat:

```text
y_h(s) = 1 - PreRollExpectimax(V_{h-1}, next_player_turn_after(s))
V_h    = train(V_{h-1} warm start, D_0 union ... union D_h)
```

The within-turn chance expectation is exact. These targets have no rollout
sampling noise. Their error comes only from approximation error in the frozen
previous-horizon value function.

This is fitted value iteration performed backward one placement at a time.
It makes propagation explicit, deterministic and measurable rather than
depending on repeated self-play TD updates to move an implicit frontier.

### 9.4 Preserve complete counterfactual request sets

For every sampled parent/root, retain all afterstates that the solver compares.
Store them under a common decision id. Training should optimize:

- cardinal BCE against the exact or backed-up value; and optionally
- an auxiliary pairwise/advantage loss within the decision group.

The cardinal loss remains necessary for chance expectations. The auxiliary
loss directly emphasizes the ordering that controls action selection.

### 9.5 Protect unopened early-game predictions

Tail-only fine-tuning of a shared MLP can change outputs at every game phase.
That would introduce exactly the transient early-game instability the
curriculum is intended to avoid.

The strongest protection is a phase-gated residual model:

```text
logit(V_new(s)) = logit(V_SP10(s)) + gate(horizon) * Delta(s)
```

`gate(horizon)` is zero outside the horizons opened by the curriculum. Earlier
play remains exactly SP10 until that horizon is deliberately added. The
residual can later be distilled into one production MLP if desired.

A simpler but weaker alternative is preservation rehearsal: include positions
from unopened horizons and target the frozen previous model's prediction.
This penalizes drift but cannot guarantee that early outputs remain unchanged.

### 9.6 Balance every training batch by purpose

Appending shells naively causes the largest/newest shell to drown the exact
anchor. A reasonable starting batch structure is:

```text
40-50%  newest horizon shell
25-30%  exact anchor shells
20-30%  older intermediate shells or unopened-position preservation
```

These are starting values, not fixed conclusions. The invariant is that exact
tail coverage must retain a fixed meaningful share as the frontier moves
backward.

### 9.7 Refresh the state distribution greedily

After several horizon expansions, the improved policy may reach states absent
from the original SP10 corpus. Generate new games with the current frozen
greedy policy and add frontier roots from those games.

This is not a request to revisit temperature or epsilon exploration. It is a
policy-distribution refresh after a deliberate improvement step.

### 9.8 Stop when approximation error stops propagating usefully

Do not assume the curriculum should reach the opening. At every horizon record:

- held-out cardinal error;
- exact action agreement where exact solve is available;
- expected exact regret when the model disagrees;
- Bellman residual;
- prediction drift on unopened positions;
- value distribution and saturation; and
- tournament strength at meaningful horizon milestones.

Stop expanding when action regret grows uncontrollably, unopened-state
preservation fails, or tournament strength ceases improving.

---

## 10. Validation design

### 10.1 Solver correctness

Required tests include:

- k=1 agreement with an independent final-turn enumerator;
- preferably k=2 agreement with an independently structured enumerator;
- Bellman consistency at every recursive node;
- transition probability sums equal to one;
- explicit Lucky Yams pre-roll cases;
- terminal win/loss/draw values of 1/0/0.5;
- player-swap symmetry (`V(swapped) = 1 - V(original)`);
- coefficient-permutation metamorphic tests;
- reconstruction of `GameContext` from stored boards; and
- identical results with decidedness enabled and disabled whenever the bound
  fires.

### 10.2 Why ordinary MC is not a V* oracle

A high-count rollout under SP10 estimates SP10 continuation value. It should not
be expected to equal an optimal tablebase. MC only validates V* if actions in
the rollout are selected by the exact policy.

Exact-policy MC can smoke-test chance integration, but it shares much of the
same action-selection machinery. Independent small-depth enumeration and
metamorphic tests remain more important.

### 10.3 Corpus validation split

Sibling afterstates from one solved root are highly correlated. A random record
split will put almost identical subtrees in training and validation and report
overly optimistic generalization.

Split by originating root game or root position before subtree expansion.
Deduplicate across splits by a canonical board hash. Human-game roots should
also be separated by entire game.

### 10.4 Mechanism and strength metrics

Use exact held-out metrics to answer whether the shell was learned, but include
decision-aware measurements:

- BCE/RMSE of cardinal values;
- best-action agreement;
- mean and percentile regret of model-selected actions;
- expectimax output error at the parent root; and
- calibration by remaining horizon and value bucket.

Only a tournament answers whether the resulting bot is stronger.

---

## 11. Interpreting the hybrid tournament

SP10 versus SP10-plus-exact-last-k measures the direct opportunity in shallow
perfect endgame play. It is not a mathematical lower bound on the eventual
training intervention. A finite network can fit imperfectly or trade accuracy
between phases, so training may realize less than the oracle switch and can
even regress.

The hybrid result is still decisive sizing information:

- A clear k=1/k=2/k=3 gain justifies direct deployment and training work.
- A tiny gain says the shallow endgame is not where much direct Elo remains.
- A gain concentrated in particular root classes informs active corpus
  selection.
- Hybrid move disagreements provide an exact regret corpus automatically.

The tournament should balance seats and, if possible, use mirrored exogenous
dice/coefficient tapes so paired differences have lower variance.

---

## 12. Tournament variance improvement

The tournament manager alternates seats, but adjacent seat-swapped games use
different RNG seeds. This removes systematic seat imbalance in expectation but
does not create paired games.

For small expected gains, add an optional paired tournament mode:

- use the same coefficient permutation for both seat orientations;
- use a counter-based random tape indexed by turn, roll and die slot;
- swap the agents while preserving the exogenous tape; and
- analyze the paired score difference rather than treating games as fully
  independent.

Action-dependent holds mean the realized dice will still differ, but common
underlying uniform samples provide a valid coupling and can reduce variance.
This is valuable regardless of whether the endgame project proceeds.

---

## 13. Human-game audit

The complete game histories in `recorded_games/games/*.json` are a valuable
source of real-distribution roots. Once k=1..3 solving works:

1. Reconstruct every 1v1 game turn by turn.
2. For bot decisions within the exact horizon, enumerate every legal request.
3. Compare the chosen action with exact optimal play.
4. Record exact regret, not only agreement.
5. Prioritize the games explicitly flagged as `ai_weird_moves`.
6. Compare regrets in wins and losses and by column coefficient/rule pattern.

This directly tests whether the measured endgame calibration gap corresponds
to visible mistakes against humans. It can also reveal whether the remaining
issues are concentrated in SS/LS poison, clean-column completion, crush
thresholds or ordinary dice allocation.

If the product goal is specifically maximum win rate against humans rather
than minimax strength, the human histories can eventually train an opponent
model. V* remains the right target for absolute game strength; an
opponent-conditioned policy may be more exploitative against recurring human
mistakes.

---

## 14. Other promising extensions

### 14.1 Exact-tail MC search

Use SP10 or a search-improved policy through the midgame, but terminate every
rollout when it reaches the exact endgame frontier. Replace the sampled tail
outcome with the exact value. This reduces rollout variance and removes tail
policy bias.

### 14.2 Search-improved expert iteration

Run the existing MC bot as a stronger teacher, retain its complete candidate
groups and distill its improved decisions. This does not replace the cardinal
value model, but it can add an auxiliary policy/ranking target. Exact endgame
leaves make the teacher substantially better defined.

### 14.3 Active exact-root selection

Exact solving is expensive, so select roots where it is most informative:

- SP10 checkpoint disagreement;
- small predicted action gaps;
- high residual/model uncertainty;
- large disagreement between NN and MC search;
- flagged human games; and
- rule-sensitive SS/LS, clean or crush configurations.

This should produce more useful labels per solved root than uniform 1% game
sampling.

### 14.4 Endgame specialist before global consolidation

A separately routed endgame model or residual is lower risk than immediately
rewriting the global SP10 value function. If it wins as a hybrid, distill it
into the main model afterward. If it fails, the base bot remains unchanged.

---

## 15. Recommended implementation order

### Phase 0: measurements and invariants

1. Define the afterstate horizon and perspective conventions.
2. Fix Lucky Yams in the pre-roll operator.
3. Implement explicit versioned record serialization.
4. Measure real late-game request counts and subtree sizes.
5. Measure a conservative decidedness bound's fire rate before optimizing it.

### Phase 1: exact solver

1. Implement k=1 with an independent oracle.
2. Implement k=2 and k=3 recursively through existing solver layers.
3. Add Bellman, symmetry, rules and context-rebuild tests.
4. Benchmark k=1..5, but make no depth promise before measurement.

### Phase 2: direct value of the solver

1. Run SP10 versus SP10+exact-tail at k=1, k=2 and k=3.
2. Audit the recorded human games and flagged games.
3. If latency is acceptable and the tournament gain is meaningful, consider
   deploying the exact tail directly before any network retraining.

### Phase 3: controlled exact corpus

1. Generate a fixed offline corpus from SP10, human and active-selected roots.
2. Preserve complete decision groups.
3. Split by root before expansion and deduplicate across splits.
4. Stratify/downsample instead of dumping every terminal child.

### Phase 4: retrograde curriculum

1. Train the exact shells cumulatively.
2. Protect unopened phases with a residual gate or preservation rehearsal.
3. Extend one shell at a time through frozen deterministic Bellman backups.
4. Refresh roots under improved greedy snapshots.
5. Advance only when shell-level cardinal and regret metrics pass.

### Phase 5: consolidation and tournament

1. Run self-play consolidation with exact trajectory anchors and a fixed exact
   injection share.
2. Start from a clean replay buffer.
3. Use held-out exact/regret metrics only as mechanism diagnostics.
4. Gate final strength with a sufficiently powered head-to-head tournament.

---

## 16. Final verdict

The exact endgame solver is a high-value next project. It provides useful
research and product capabilities even if the training hypothesis fails.

The original exact database proposal is directionally correct, but its
strongest unproven assumption is that a shallow on-policy anchor will propagate
through TD(lambda) far enough, and across enough counterfactual afterstates, to
change earlier expectimax decisions. That may happen, but the training design
does not need to depend on it.

The retrograde curriculum is the stronger formulation:

```text
exact tail
    -> cumulative horizon training
    -> frozen one-turn Bellman backups
    -> greedy distribution refresh
    -> endgame residual/hybrid validation
    -> optional global self-play consolidation
```

It matches the existing solver architecture, preserves cardinal values,
introduces no Monte Carlo sampling noise, exposes approximation failure one
horizon at a time, and keeps the exact anchor present throughout training.

