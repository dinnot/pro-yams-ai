# 24 — Structured, cardinal, DP-aware value network: deferred next avenue

**Written:** 2026-08-08  
**Status:** deferred design note; not a plan of record and nothing is running  
**Purpose:** preserve the reasoning behind a possible future return to NN/value-model work

This note reads cold. It assumes only that the current 1v1 bot is SP10-500k, that one
all-horizon endgame sweep produced a small gain, and that repeated self-referential sweeps
eventually erased it. The detailed evidence is in:

- 21_endgame_plan_of_record.md — tensor identifiability and exact-tail generalisation;
- 22_endgame_propagation_results_and_handoff.md — why all-horizon coverage matters;
- 23_endgame_sweep_v1_results.md — the final sweep result and outcome-grounding failure;
- 06_state_tensor.md and src/engine/tensor.{h,cc} — the current feature layout; and
- results.md — the old flat-MLP versus flat-ResNet experiments.

---

## 1. Executive summary

The next NN avenue, if this project is reopened, should not be “try a larger generic network”
or “remove the handcrafted features and let the network learn the game.” It should test a
specific combined hypothesis:

> A value network may generalise substantially better if it receives explicitly cardinal
> score features, retains the precomputed probability/EV tables, processes the board in its
> real cell → player-column → column-duel → match hierarchy, and is trained with grounded
> supervision spanning every remaining horizon.

There are three independent axes:

1. **Observation/conditioning.** The current tensor is information-complete, but some important
   arithmetic is difficult for a small network to recover from its normalisation.
2. **Architecture.** The current MLP and ResNet both flatten the tensor before learning any game
   structure. A fully-connected ResNet adds depth but no board-aware inductive bias.
3. **Supervision/distribution.** The successful part of sweep v1 was its fixed all-horizon
   buffer. Exact-tail-only training or shell-local training lets the shared value function
   drift elsewhere. Repeated backups without real outcomes then recycle the network's opinion
   until the gain decays.

None of these axes should be tested while silently changing the other two. The clean experiment
is a matched architecture × representation comparison on identical full-horizon data.

---

## 2. What is already known

### 2.1 The current tensor does determine exact endgame value

Group A contains the filled flag and value for every cell on both sheets. The existing
endgame_identifiability experiment found zero input collisions over 2.08 million exact records
at width 986 and an irreducible KL of 0.0.

Therefore this is not an information-theoretic identifiability problem. A sufficiently capable
function can recover V* from the current tensor.

That result does **not** mean the current encoding is easy for a 3×256 MLP to use. A
representation can be lossless and still impose terrible sample complexity.

### 2.2 Exact-tail fitting failed by generalisation, not training capacity

On isolated D_6 and D_7 experiments, training KL continued to fall through 40,000 steps while
validation KL bottomed around 2,000–3,000 steps and then worsened. More optimisation fitted the
seen boards and did not learn a rule that transferred to unseen boards.

This argues against “make the same flat network wider and train longer” as the primary move.
It does not rule out an architecture with better weight sharing and game topology.

### 2.3 All-horizon coverage was load-bearing

The shell-by-shell march improved exact endgame metrics but lost roughly 11–14 ELO because each
batch concentrated on the current shell and allowed the other horizons to drift.

Sweep v1 kept a fixed buffer spanning D_1..D_155 and sampled all horizons throughout training.
That structural change removed the loss and produced the only statistically detectable gain:
about +3 ELO in the final mega tournament.

Any new architecture must therefore learn across the full horizon range. Training a new
structured model on D_1..D_8 alone would produce an endgame specialist with undefined midgame
behaviour, not a replacement value network.

### 2.4 Repeated ungrounded backups are not the full-horizon target

One sweep helped; repeated sweeps decayed monotonically. Beyond the exact frontier, the labels
were the network's own values transformed by expectimax and fed back into the network. They did
not repeatedly touch a real game outcome.

The lesson is not to abandon all-horizon training. It is to make full-horizon supervision
outcome-grounded:

- exact V* where exact solving is available;
- real TD/game outcomes through the midgame;
- baseline distillation/preservation to prevent accidental drift; and
- backed targets only where they provide a controlled bridge from the exact frontier.

### 2.5 The current ResNet is a flat residual MLP

The current architecture first projects the entire flat tensor into one hidden vector. Every
later residual block operates on that anonymous vector. It does not know which activations
belong to the same row, column, player, duel, or DP horizon.

The old 10k experiment found the plain MLP faster and stronger than the comparable ResNet arm.
That evidence is not a final rejection of residual learning because:

- it used an old training regime and heuristic evaluation;
- the residual branch is initialised at approximately 1% strength by scaling norm2.gamma;
- the wider ResNet arms did learn, but did not escape the same short-run ceiling; and
- no experiment separated residual depth from structured representation.

The current flat ResNet is not the proposed future model.

---

## 3. The cardinal-score encoding problem

### 3.1 What Group A currently means

For a filled cell the tensor stores:

~~~text
is_filled = 1
value     = score / maximum_score_for_that_row
~~~

This is recoverable because row position is fixed, but it hides globally comparable score
arithmetic:

~~~text
4 points in Ones         -> 4 / 5   = 0.8
40 points in Full House  -> 40 / 50 = 0.8
80 points in Yams        -> 80 / 100 = 0.8
~~~

All three mean “80% of category maximum,” while their contribution to the column score differs
by 10× or 20×. A flat dense layer can learn a coordinate-specific inverse scale, but it needs
data for every row/column/player use. A weight-shared column encoder cannot even infer the
inverse scale unless row identity or row maximum is explicit.

### 3.2 Keep both cardinal value and category quality

A future cell representation should retain the existing relative feature and add a globally
cardinal channel:

~~~text
filled flag
scratch flag
raw score / 100
score / row maximum
row maximum / 100, or an explicit learned row embedding
one-turn non-scratch probability
golden-rule floor / 100, or floor / row maximum
~~~

Both score views matter:

- raw score / 100 makes 4, 40 and 80 numerically comparable for duel arithmetic;
- score / row maximum distinguishes category quality and feasibility;
- the scratch flag makes “filled with zero” a first-class state rather than a conjunction the
  model must derive;
- explicit row identity/maximum makes shared weights safe; and
- the golden floor exposes an important shared constraint that is currently recoverable only
  through many cells and derived probabilities.

Normalising raw points by 100 does not lose their cardinal meaning. It simply keeps the
optimisation scale bounded.

### 3.3 Candidate append-only V3 additions

If the existing flat tensor is extended rather than replaced, use an append-only layout so old
checkpoints remain valid. Candidate additions, to be finalised only after a cost audit:

- per cell: raw score / 100 and explicit scratch;
- per column/row: golden-rule floor relative to 100 and/or row maximum;
- per player/column: current raw score, potential raw score, actual-clean, clean-possible;
- DP allocator state: empty counts and the turn budgets that produced each E/F tier.

Do not duplicate constants wastefully if the structured model can supply them as learned
row/column embeddings. The data contract and model contract should be designed together.

---

## 4. The precomputed tables are part of the model

Groups C, E, and F should not be treated as disposable handcrafted hints. They are a compressed,
exact or near-exact computation of the stochastic single-column problem:

~~~text
board and Golden Rule state
        ↓ precomputed dice DP
probability and expected-value curves
        ↓ neural network
strategic combination across players and columns
~~~

A roughly 400k-parameter MLP should not be expected to recreate multi-roll dice distributions,
upper/middle/lower turn allocation, clean-column probabilities, and threshold effects from raw
cells. The tables allow the network to spend its limited capacity on the actual coupled problem:
how six column duels interact under a finite remaining horizon.

### 4.1 Preserve the shape of DP outputs

The current tensor flattens E and F. The model should view them as:

~~~text
E[player, column, horizon_tier, upper_statistic]
F[player, column, horizon_tier, middle_or_lower_statistic]
~~~

where horizon_tier is T_min, T_mid, or T_max.

The DP encoder can then learn trends across the three budgets once and share that reasoning
across all player-columns. Useful explicit companions include:

- T_min, T_mid, T_max;
- allocated TU, TM, TL at each tier;
- empty counts EU, EM, EL; and
- the actual remaining match horizon.

The first experiment should reuse the existing table outputs. Changing the DP itself and the
network architecture in one arm would make the result uninterpretable.

---

## 5. Proposed structured model

### 5.1 Hierarchy

~~~text
cell features + row metadata
            │ 13 rows
            ▼
shared PlayerColumnEncoder  ← E/F DP curves, B.1, G, column state
            │
     12 player-column tokens
            │ pair corresponding opponents
            ▼
shared DuelEncoder          ← B.2, coefficient, column rule metadata
            │
          6 duel tokens
            ▼
small global mixer          ← Group D, exact horizon
            │
            ▼
cardinal win probability
~~~

For 2v2 the same design generalises by constructing all canonical player-column tokens and the
four canonical cross-team pairings already defined by the variant traits.

### 5.2 Player-column encoder

The low-risk first version need not use per-cell attention. Concatenate the 13 rows' cell
channels in fixed row order, append the player-column DP and state features, and pass all 12
player-columns through one shared tower.

Illustrative, not binding:

~~~text
roughly 80–130 input features
    -> Linear/GELU
    -> one or two residual or plain blocks
    -> 64-dimensional player-column token
~~~

Because the tower is shared, it learns upper bonus, scratch, clean, and SS/LS patterns once.
It must be conditioned on:

- row identity through fixed positions or embeddings;
- self/opponent canonical side;
- column rule/type/direction; and
- column coefficient.

Do not impose blind permutation invariance over columns. Columns share scoring concepts but
have different placement rules and coefficients.

### 5.3 Duel encoder

For each column, combine:

~~~text
my player-column token
opponent player-column token
B.2 current/expected margin and crush features
coefficient and column metadata
~~~

and run the six pairs through a shared DuelEncoder. The output is one token describing each
column contest from the current perspective.

This stage gives crush thresholds and clean-bonus interactions an explicit place to be learned,
instead of expecting a flat network to discover the pairing topology.

### 5.4 Global mixer

Six duel tokens must interact because dice opportunities and strategic compensation span
columns. Two reasonable arms:

1. concatenate the six ordered tokens with Group D and use a small global MLP; or
2. use one or two small attention blocks over six tokens plus a global token.

Attention is computationally modest at six tokens and can represent “sacrifice this column to
protect or win that one” interactions. The MLP arm is the simpler control.

### 5.5 Residual blocks

Residual depth is most useful after meaningful objects exist. A candidate block is:

~~~text
x <- x + alpha * W2(GELU(W1(LayerNorm(x))))
~~~

with a learnable alpha initialised to a modest value such as 0.1. This is preferable to the
current post-activation block whose final LayerNorm scale starts at 0.01 and makes early residual
updates extremely weak.

Keep the residual and non-residual structured arms parameter-matched. A giant 8×512 model is not
required to test the hypothesis.

### 5.6 Optional baseline residual output

For a low-risk production experiment:

~~~text
logit(V_new) = logit(V_baseline) + gate(horizon) * Delta_structured
~~~

This guarantees exact baseline behaviour wherever the gate is zero. It is useful for proving an
endgame specialist before replacing the global network, but it doubles inference unless the
result is later distilled into one model.

---

## 6. Full-horizon training design

The structured architecture cannot directly inherit SP10's internal weights, so it needs an
explicit transfer stage.

### 6.1 Stage A — full-horizon distillation

Train the new model to reproduce a frozen reference, initially SP10-500k or Sweep-v1, on boards
covering D_1..D_155.

Requirements:

- sample all horizons in every training window;
- retain both on-policy and counterfactual afterstates where available;
- use soft cardinal probabilities, not only chosen actions;
- split by origin game/root, not individual records; and
- measure held-out distillation error per horizon.

This stage transfers the known global value function into the new architecture. It is
initialisation/preservation, not evidence of improvement.

### 6.2 Stage B — joint grounded improvement

Every batch or short batch window should retain the all-horizon property and combine:

- exact V* records at D_1..D_8;
- fresh outcome-grounded TD or trajectory targets across D_9..D_155;
- frozen-reference preservation/distillation across all horizons; and
- optionally, a bounded share of deterministic Bellman backups immediately beyond the exact
  frontier.

The precise mixture is an experiment variable. A reasonable starting sampler is partly
horizon-uniform, to prevent silent drift, and partly natural/on-policy, to retain the
distribution that determines strength.

Do not use repeated full-game sweeps of teacher-dependent Bellman labels as the sole improvement
mechanism. That failure is settled by doc 23.

### 6.3 Optional decision-aware loss

Cardinal BCE/KL remains mandatory because chance nodes consume actual probabilities.

An auxiliary ranking or advantage loss can be added only within a real decision context. The
existing immediate-request groups are not automatically pairwise alternatives: many requests
belong to different dice states inside the turn solver.

A locked decision benchmark or training corpus must retain/reconstruct:

- placement contexts and their legal candidate requests;
- hold contexts and downstream chance topology; and
- exact or search-derived action values.

Never pair every record sharing a root ID and call the result exact regret.

---

## 7. Clean experiment matrix

### 7.1 Main 2×2

Use the same cardinal+DP-aware inputs, data, loss, parameter budget, and training compute:

| Representation | Plain network | Residual network |
|---|---|---|
| Flat | matched flat MLP | corrected flat ResNet |
| Structured | structured plain towers | structured residual towers |

Interpretation:

- both structured arms win → topology/weight sharing is the main effect;
- both residual arms win → functional depth/optimisation is the main effect;
- only structured residual wins → both are necessary;
- none wins → target quality, distribution, or missing features dominate.

### 7.2 Feature controls

Add only the minimum controls needed to locate the source:

1. current 986 tensor, current 3×256 MLP;
2. full 1010 tensor including Group G, matched MLP;
3. cardinal additions with flat MLP;
4. structured model using existing features only;
5. structured model with cardinal additions; and
6. structured cardinal model with DP-state/budget additions.

A no-DP arm is a sanity/ablation control, not a likely production candidate. It should receive
the same model capacity so its failure cannot be blamed on a smaller network.

### 7.3 Experimental discipline

- Train from scratch or from the same completed distillation checkpoint.
- Use identical frozen train/validation/test roots for every arm.
- Run at least three seeds for any close comparison.
- Match parameter count and approximate inference FLOPs, not merely hidden width.
- Run data-scaling points, for example 10%, 30%, and 100%, before generating more exact data.
- Select checkpoints on held-out metrics, never training loss.
- Tournament only the few arms that materially improve the locked benchmarks.

---

## 8. Measurements and provisional gates

### 8.1 Exact region

On D_1..D_8, where V* is available:

- KL(V* || prediction), primary;
- MAE/RMSE as secondary diagnostics;
- per shell;
- decided versus undecided;
- on-policy versus counterfactual; and
- performance by rule-sensitive class: SS/LS poison, clean, crush threshold, ordinary.

Raw BCE is not a zero-floor accuracy metric because H(V*) remains even for perfect prediction.

Provisional research target, not a promise:

- held-out mean exact KL below 0.001, or at least >90% closure of SP10's declared gap; and
- no shell or origin split hiding a material regression.

First verify that a model can drive training KL near zero on a bounded subset. That is an
expressivity/debugging check only; held-out scaling is the real result.

### 8.2 Decision quality

Build a small locked benchmark that preserves actual solver topology. Report:

- exact action regret;
- top-1 agreement split by action gap;
- probability of choosing an action with regret above fixed thresholds; and
- placement versus hold-decision results.

Exact regret matters more than average value delta. A small value error can invert close sibling
afterstates, while top-1 disagreement alone can exaggerate harmless ties.

### 8.3 Full horizon

Outside exact coverage:

- distillation error measures preservation relative to the reference, not correctness;
- fresh trajectory/outcome loss measures grounding, not V*;
- policy disagreement on fixed positions measures where decisions changed; and
- tournaments remain the only strength claim.

Always include SP10-500k, Sweep-v1, and March-D155 where practical. March is the standing control
showing that excellent endgame metrics can coexist with damaged midgame play.

### 8.4 Systems metrics

Record:

- tensor-generation time;
- inference latency and throughput at real afterstate batch sizes;
- peak training and replay-buffer memory;
- parameter count and FLOPs; and
- strength per unit inference cost.

Tensor generation was already a dominant self-play CPU cost. New cardinal channels are cheap,
but no design should duplicate DP computation per model branch.

---

## 9. Likely implementation surface

This is intentionally not a file-by-file implementation plan, but the expected areas are:

- src/engine/game_traits.h — append-only tensor version and sizes if V3 is adopted;
- src/engine/tensor.{h,cc} — cardinal, floor, column-state, and DP-budget features;
- src/model/ — structured model and corrected residual block;
- src/model/trainer.* — architecture-aware checkpoint metadata and training;
- src/endgame/corpus.* and tools — continue storing boards, not fixed tensors;
- a full-horizon distillation/pretraining tool or extension of existing tooling;
- a locked representation benchmark scorer; and
- a solver-topology decision benchmark.

Checkpoint metadata must include:

- game variant;
- tensor/encoder version;
- architecture name;
- cardinal/DP feature schema;
- hidden/token dimensions;
- reference teacher hash for distillation; and
- rules/scoring version.

Old flat checkpoints cannot be loaded into the structured model by merely widening the first
layer. Transfer occurs through distillation or a separately-routed residual specialist.

---

## 10. Risks and failure modes

### 10.1 Over-compression

Pooling 13 cells into one small column vector can discard exact distinctions. Start with fixed
row order and sufficient token width; do not use a blind mean/sum pool as the only path.

### 10.2 Wrong symmetry

Rows and columns are not translation-invariant pixels. Column rules, coefficients, upper versus
middle/lower categories, and SS/LS interactions must be explicit. Standard 2D convolution is
not automatically the correct geometry.

### 10.3 More capacity, same generalisation

A residual model may lower training loss while worsening held-out KL faster. Parameter matching,
data-scaling curves, and early stopping are mandatory.

### 10.4 Strong exact tail, no meaningful ELO

Doc 23 estimates that closing the entire measured endgame gap may only be worth single-digit
ELO. If the structured model becomes nearly exact at D_1..D_8 but does not improve tournaments,
do not keep polishing the tail. The remaining avenue is stronger grounded/search-improved
midgame targets.

### 10.5 Self-referential full-horizon drift

All-horizon coverage prevents unobserved drift but does not make its labels correct. Repeating
Bellman targets derived from the same network recreates the sweep-chain failure unless real
outcomes or a stronger external teacher continually anchor the process.

### 10.6 Inference cost

The playing solver evaluates many afterstates. A model that is 1 ELO stronger but several times
slower may reduce total search/self-play throughput enough to be a net loss. Six-token attention
is likely affordable, but it must be measured.

---

## 11. Decision rules

After the controlled experiment:

1. **Structured representation does not improve held-out exact KL or data scaling.**  
   Stop architecture work. The next constraint is target distribution/quality, not tensor
   organisation.

2. **Structured representation improves exact KL but not exact decision regret.**  
   Add or correct the decision-topology loss/benchmark before any tournament.

3. **Exact KL and regret improve, but tournament strength is flat.**  
   Treat the shallow endgame ceiling as reached. Move to outcome-grounded or search-improved
   midgame supervision; do not scale the same tail experiment.

4. **Structured plain and structured residual are equal.**  
   Prefer the simpler/faster plain encoder.

5. **Structured residual wins materially and preserves midgame behaviour.**  
   Validate as a routed specialist first, then consider full replacement or distillation.

6. **Only the flat corrected ResNet wins.**  
   The tensor is already adequate and the missing ingredient was functional depth. Keep the
   simpler data path and avoid a costly encoder rewrite.

---

## 12. Recommended order if work resumes

1. Freeze full-horizon board splits and the exact D_1..D_8 benchmark.
2. Add a small locked solver-topology decision benchmark.
3. Implement cardinal score channels and explicit row/column metadata.
4. Build a structured plain encoder using the existing DP groups.
5. Build the parameter-matched residual version.
6. Complete full-horizon distillation for every serious arm.
7. Run the 2×2 architecture × representation experiment with data scaling.
8. Add grounded joint training only after one representation wins.
9. Tournament the smallest set justified by exact/regret results.
10. Stop according to §11 rather than launching another open-ended chain.

---

## 13. Settled conclusions to carry forward

- The current tensor is lossless enough to identify exact endgame value; the issue is
  learnability/generalisation.
- Relative cell score alone hides easy cardinal arithmetic even though it does not destroy the
  information.
- Keep both raw cardinal score and category-relative quality.
- Keep the precomputed tables. They compress stochastic planning that the deployed network is
  too small to relearn economically.
- Preserve the tensor's player/column/horizon structure through the model instead of flattening
  immediately.
- The current flat ResNet is not a conclusive test of structured residual learning.
- Residual depth is most promising inside column, duel, and global encoders.
- Full-horizon coverage is required for a global shared value network.
- Full-horizon labels must remain connected to real outcomes; coverage alone is not grounding.
- Cardinal value loss remains required, with decision-aware regret/ranking only as an auxiliary.
- Near-perfect endgame prediction is a mechanism result, not automatically a strength result.

This avenue is deliberately parked. No model, tensor version, corpus, or training run should be
changed merely because this note exists.
