# 21 — Exact endgame supervision: plan of record

**Written:** 2026-08-07
**Status:** superseded on phases 2+ by `22_endgame_propagation_results_and_handoff.md` —
read that first. This remains authoritative for measurement discipline (§5) and the
corrections list (§6).
**Supersedes:** doc 18 §10.3's decision rule, doc 19 §1's start conditions, and any
statement in doc 20 §§1–10 that conflicts. Doc 20 §11–§12 remain accurate.

---

## 1. The goal and the mechanism

Improve playing strength by supervising the value network on endgame positions where
`V*` — the win probability under perfect play by both sides — is computable exactly,
then propagating that knowledge backward toward turn 0.

The mechanism has two halves, and they behave completely differently.

**Half one is free.** The solver at horizon `h+1` evaluates candidate afterstates at
horizon `h` with the network. So a network exact on `D_1..D_K` plays the last `K+1`
placements near-optimally with no further training. For `K=7` that is decisions at
horizons 2–8 — roughly 5% of a game, in a region where ~60% of positions are already
decided.

**Half two is not free.** The network's own *value output* at `D_{K+1}` does not improve
because it is exact at `D_K`. Only training moves it. That is the backup phase, and it is
where the actual thesis lives.

**Consequence, and the reason doc 18 §10.3 is superseded:** the pilot's 49.27% tournament
result is approximately what half one alone predicts. It is not evidence against the
thesis, because the thesis is about half two, which has not been attempted. Do not gate
continuation on the pilot winning a tournament.

---

## 2. Phase 1 — exact supervision (in progress)

Fit the network to exact `V*` on the shells where exact solving is affordable.

**Trusted region is `D_1..D_6`.** Those shells are ~98% counterfactual: they contain the
placements the policy *rejected*, not just the ones it played, which is what expectimax
needs. `D_7` is on-policy only (~0.9 records/game) because no depth-8 root is solved.

**Data comes from pools** (doc 20 §12). Generation is append-only and slow; corpus shaping
is seconds. The decided/undecided ratio, horizon window, dedup and preservation subsample
are all free parameters chosen at prep time.

**Instrumentation added 2026-08-07**, because the first run's failure was invisible:

- exact validation split into decided/undecided, pooled and per shell
- a decided-MAE budget derived from the baseline, gating checkpoint acceptance
  (`--max-decided-mae-ratio`, default 1.5)
- per-shell on-policy vs counterfactual error, which is what the backup phase rests on

---

## 3. Phase 2 — backup (not started)

**Starts at `K=7`, not `K=8`.** Generate `D_7` targets by expectimax over `V_6` rather than
by exact solving. This sidesteps `D_7`'s missing counterfactual coverage entirely: the
backup queries `V` on `D_6` children, and `D_6` coverage is dense. It also removes the
depth-8 harvest from the plan — it was solving a problem this ordering does not have.

**Free calibration.** ~41,000 exact `D_7` labels already exist. Back those same positions
up from `V_6` and compare against exact. That measures how much error one backup step
injects, directly, before anything is propagated. Run this before `D_8`.

Then outward, one shell at a time. Errors compound; the calibration above says how fast.
149 shells at one run each is not the plan — it is the limit case. Expect to re-derive the
value per shell as the error grows.

---

## 4. Open questions, in the order they should be answered

**4.1 Capacity or optimisation? — ANSWERED 2026-08-07: neither. It is a generalization
limit.** Single-shell runs, D_6 and D_7, 40,000 steps each, repeat cap lifted:

```text
D_6  (663,151 records)          D_7  (41,720 records)
 step  KL train  KL valid        step  KL train  KL valid
 1000   0.01103   0.02053        1000   0.01010   0.01621
 5000   0.00768   0.02051        5000   0.00716   0.01641
20000   0.00444   0.02170       20000   0.00405   0.01725
40000   0.00304   0.02253       40000   0.00283   0.01808
```

Training KL falls 3.6× and is still falling at 40,000. **Capacity is not the constraint** —
the network fits its training data freely. But validation bottoms almost immediately
(D_6 at step 3,000, D_7 at 2,000) and then rises monotonically, ending **~11% worse** than
its own best. Textbook overfitting.

| | best valid KL | at step | final | baseline |
|---|---|---|---|---|
| D_6 | 0.02038 | 3,000 | 0.02253 | 0.02463 |
| D_7 | 0.01619 | 2,000 | 0.01808 | 0.02024 |

**Consequences.**

- **A wider network is contraindicated.** More capacity overfits faster. §4.3 should not be
  run on this evidence; the 512 net would make generalization worse, not better.
- **More steps actively hurt.** 4,000 was already past the optimum. Early stopping is doing
  real work, and the existing `best` checkpoint mechanism is what makes the pipeline safe.
- **Overfit ratio is a function of step count, not a property of a shell.** Doc 21 §4.4
  previously read D_4–D_6's 1.1–1.5× ratios as "not data-limited". Those were measured at
  4,000 steps; at 40,000 the same D_6 reaches 7.4×. The ratio says when you stopped, not
  whether more data would help.

**The right test for "do we need more data" is data scaling**, not the train/valid ratio:
train the same shell at 25%, 50% and 100% of its records for a fixed budget and compare
*best* validation KL. If it keeps falling, more data helps; if it flattens, the ceiling is
elsewhere. Three runs, a few minutes each. Do this before spending hours generating.

**Open, and worth a look:** the cascade appears to generalize better than single-shell
training. D_6 reached 0.0162 valid KL as stage 6 of the original 7-stage run, against
0.0204 best here training it alone on a comparable number of records. Shells may be
regularizing each other. Not a clean comparison — different corpus — but if it holds it
argues for training the full curriculum rather than isolating shells.

**4.2 Does the tensor determine `V*`? — yes, structurally. Not an open question.**

The tensor encodes every cell of both players' sheets directly (`tensor.cc` Group A reads
`board.cells[player][col][row]` verbatim), so two different boards cannot produce the same
input. No measurement was needed and none is needed again — inspect the feature layout.

Confirmed empirically anyway, before the structural argument was noticed: zero collisions
across 2.08M exact records at width 986, irreducible KL 0.0. `endgame_identifiability`
remains in the tree, and becomes worth re-running only if a future tensor version stops
encoding the board losslessly — a hashed, bucketed or otherwise lossy representation.

Consequence: identifiability was never one of the three explanations. The residual is
capacity or optimisation, and §4.1 separates those.

**4.3 Is capacity the ceiling?** Only ask after 4.1 and 4.2. If yes, `checkpoints/mlp-512/
selfplay12` (RunB-800k, 3×512, tensor 1010) is available.

- Exact labels transfer unchanged — `V*` is ground truth and policy-independent.
- Preservation targets do **not**: they are SP10-500k's own predictions and would pin a
  512 net to the 256 net's behaviour. The pool stores the boards, so a relabel pass fixes
  it — a forward pass of the new baseline, seconds on GPU. Needs a small tool; prep does
  not currently link libtorch.
- The position distribution stays SP10's. Acceptable; they play within 1.3pp.

**4.4 More data, for the shallow shells only.** `D_1` (7.6×) and `D_2` (2.4×) have
train KL ≪ valid KL and genuinely generalize too narrowly. `D_4`–`D_6` (1.1–1.5×) do not.
A `K=3` pool feeds exactly `D_1`/`D_2` — their records come from the depth-2 and depth-3
roots — and merges into the existing pool. The cost is self-play, not solving.

**4.5 Decided ratio — ANSWERED 2026-08-07: keep everything. Balancing was a mistake.**

Nine arms over `D_1..D_6`, one pool, identical settings. Population-weighted MAE — each
shell's decided and undecided error weighted by that shell's *natural* mix, which is the
error a player actually meets:

```text
       arm      D_1      D_2      D_3      D_4      D_5      D_6     mean
      0.85  0.01204  0.01508  0.01866  0.02025  0.02286  0.02261  0.01858
      0.50  0.00874  0.01427  0.01766  0.01987  0.02194  0.02209  0.01743
      0.25  0.00772  0.01354  0.01745  0.01972  0.02227  0.02206  0.01713
      0.00  0.00711  0.01363  0.01724  0.01969  0.02218  0.02194  0.01696
   nat+.10  0.00769  0.01386  0.01757  0.01983  0.02243  0.02220  0.01726
   nat+.20  0.00818  0.01407  0.01747  0.02006  0.02241  0.02218  0.01740
```

`--undecided-fraction 0` — trimming disabled, natural mix retained — is best: **8.7% better
than the 0.85 every run before this used, and 41% better at `D_1`.** Note the flag is a
sentinel, not a target: 0 means "do not balance", not "no undecided records".

**There is no trade-off.** Undecided MAE is flat across all nine arms (0.0437–0.0450, a 3%
spread) while decided MAE varies 2× (0.00238–0.00473). Doc 18 §3.4 justified trimming on
"84% of a naive corpus is dead weight, decided records carry no signal". The first clause is
true; the second is false. They carry no *undecided* signal, but they are what holds the
decided half in place, and discarding them caused the regression §11.3 spent a day chasing.

**Shell-adaptive targets do not help.** `nat+.10` / `nat+.20` — a constant over-weighting of
undecided on top of each shell's own mix — land between the 0.25 and 0.50 flat arms and beat
neither. There is no interior optimum: the weighted metric is dominated by decided accuracy,
which monotonically wants more decided records. The mechanism is kept because it is the
right knob *if* undecided error is later shown to matter disproportionately for decisions,
which weighted MAE cannot see.

**Diminishing below 0.25.** 0.85→0.25 is 7.8% of the 8.7%; 0.25→0.00 adds 1% for 2.4× the
records. Use 0 when tensor RAM is free, 0.25 when it is not.

**And this lever fades with depth**, which matters for §3. The gain tracks the natural
decided fraction, which falls ~9 points per shell:

```text
shell   natural decided   weighted-MAE gain 0.85 -> 0.00
  D_1            88.9%                           -41.0%
  D_3            68.2%                            -7.6%
  D_6            45.4%                            -3.0%
```

Extrapolated, decidedness reaches ~0 near `k≈12`. So this repairs the shallow shells and
will not help at `D_8` or beyond. It is a real fix, not a lead on the plateau.

**Untested boundary:** the trend is monotone right up to `0.00`, which is the furthest point
reachable — `corpus_balance_decidedness` only ever trims decided records. Whether natural is
an optimum or merely the edge of the knob is unknown, and would need undecided-trimming to
find out.

**4.6 A deeper exact frontier, and whether the GPU can pay for it.** Raising `K` removes
backup steps entirely rather than compounding error through them, so it is strictly better
than propagating further — if it is affordable. It is not today: each depth costs ~13.6×,
putting `K=8` at roughly 65 hours wall.

The GPU is idle for the whole solve phase, and the per-node dice DP (252 states × 462 held
configs, identical shape at every node) is genuinely batched-matvec work. Two obstacles:

- **fp64.** The solver is `double` throughout and consumer NVIDIA cards run fp64 at 1/64
  rate — an RTX 5080 is roughly at parity with a Zen 5 CPU there. A port only pays in fp32,
  which is fine for training labels (consumed at ~1e-3) but breaks the solver tests' 1e-12
  tolerances and weakens the exactness claim the file exists to guarantee.
- **Shape.** `value_afterstate_impl` is depth-first with per-node pruning. GPU use needs
  level-synchronous frontier expansion — a rewrite of the one file whose correctness the
  programme rests on.

Cheaper first: 24 solver threads rather than 20 (~20%), and AVX-512 on the V0/V1/V2 layers
(plausibly 2–4×, no precision change). Revisit the GPU only if §4.1–4.3 conclude that
frontier depth is the limiting factor.

**Game generation is now parallel** (`--game-threads`, defaults to `--solver-threads`). It
was single-threaded inside each cohort while the GPU idled between forwards, and
`generate_tensor_batch` is ~81% of self-play CPU. Measured 2.84× at 6 threads on a
contended machine; output is bit-identical at any thread count, which the integration test
pins. This matters most for §4.4's `K=3` augmentation, where solving is nearly free and
generation is the entire cost — 300k games goes from ~3.5h to well under an hour.

---

## 5. Measurement

Two tiers. Everything below the tournament is an instrument for steering; the tournament is
the only claim about strength.

### 5.1 Tier one — value error against a target

| range | target | what it means |
|---|---|---|
| `k ≤ 8` | exact `V*` | **correctness** against perfect play |
| `k > 8` | rollout `V^π`, X=2500 | **calibration** against the net's own play — not correctness |

The `k > 8` distinction is load-bearing and easy to lose. A rollout plays the position out
with the current policy and random dice, so it estimates `V^π`, and the network is *already
trained* to predict `V^π` — that is what TD self-play does. Agreement there measures
self-consistency. A net can be perfectly calibrated to its own play and far from perfect
play. Worse, `V^π` drifts toward `V*` as the policy improves, so the yardstick moves.
Label these numbers *calibration*, never *error*.

**Split every number** by decided/undecided and by on-policy/counterfactual, per shell. The
first run improved undecided while regressing decided 2.2×, and the pooled figure hid it.
Counterfactual accuracy is separately load-bearing because expectimax queries ~18 rejected
placements for every one taken.

**Metric is KL (BCE minus the floor) or MAE, never raw BCE** — the floor is a large fraction
of the number.

**The floor depends on the corpus composition, not just the shell.** It is the entropy of
that validation set's targets, so trimming decided records changes it. Subtracting the wrong
one produces negative KL, which is how this was noticed:

```text
shell   natural mix (default)   85%-undecided (pre-2026-08-07)
  D_1                 0.0262                          0.2047
  D_2                 0.0513                          0.1987
  D_3                 0.0736                          0.2035
  D_4                 0.0961                          0.2046
  D_5                 0.1153                          0.2102
  D_6                 0.1354                          0.2091
  D_7                      —                          0.2102
```

Recompute the floor whenever the prep arguments change. MAE has no such hazard and is the
safer default for cross-corpus comparison.

**Corollary: "% of reducible error closed" is only meaningful with its corpus named.** The
same production checkpoint closes 21.5% against the natural-mix validation set and ~34%
against an 85%-undecided one — both correct. The natural-mix figure is the honest one for
strength, since it weights positions as they actually occur; the balanced figure flatters
by measuring mostly where the error is largest.

**Rollout debiasing.** BCE is linear in the target, so `BCE(p, ŷ)` is already unbiased. The
bias enters only through the entropy term: `E[KL_est] ≈ KL + 1/(2X)`, independent of `y`, so
at X=2500 subtract a flat `0.0002` — about 1.25% of the ~0.016 being measured.
`rollout_calibration` already implements this and the matching `p(1-p)/X` correction for MSE.

**Rollout cost.** One rollout from horizon `k` plays `k` placements; a full game is ~5 ms at
the observed ~200 games/s, so a 2,500-rollout set costs `2500/200 = 12.5 s` at `k=156` and
~1 s at `k=12`. 500 positions at each of `k ∈ {12, 20, 30, 50}` is well under two hours.
Cost bounds the *position count* at depth, not the rollout count.

### 5.2 Tier two — tournament

Strength, and the only metric that counts. Binomial error bars: ±1.4pp at 5,000 games,
±0.57pp at 30,000. **Compare against the fine-tune's own base**, not SP10-500k, or base
strength confounds the endgame contribution. Four proxies have now moved while the
tournament said nothing.

### 5.3 The frozen benchmark — to build

Today every exact-labelled position lives inside a training corpus, so a measurement is
either on the set used for checkpoint selection or, with `endgame_decided_probe`, on
positions each model self-played — different per model, hence not comparable. Both problems
go away with one versioned artifact.

**Spec.** A directory, never trained on, holding per-shell position sets with:
board, perspective, horizon, target, `target_kind` (exact | rollout), `origin_kind`
(on-policy | counterfactual), and the decidedness verdict. One tool scores any checkpoint
against it and emits the per-shell, per-split KL/MAE table.

**Positions should come from several policies** — SP10, RunB, a heuristic — not one. A set
drawn from a single policy's play evaluates every other model off its own distribution, and
what we care about is accuracy across the region expectimax explores.

**Buy exact truth at `k=8`.** Exact `V*` is computable past the training frontier; it is
only expensive per root, and a benchmark needs thousands of positions rather than hundreds
of thousands. At ~14× the depth-7 cost, ~2,000 depth-8 roots is roughly 30 core-hours —
**~1.5h at 20 threads**. That gives ground truth exactly where the first backup step lands
(§3), which is the make-or-break measurement of the whole propagation thesis. Rollouts
there would only say the net agrees with itself. `k=9` is ~10h by the same scaling and is
probably not worth it.

**What already exists:** `rollout_calibration` does rollouts, both debiasing corrections,
stratified turn buckets, and documents the `V^π` scope limit. **What is missing:** exact
targets at `k ≤ 8`, per-position rather than per-bucket KL, the two splits, and the frozen
position set. This is an extension of that tool plus the `k=8` exact set, not a new stack.

**Rejected: decision agreement.** Comparing the model's argmax against the exact solver's
only works where the argmax is computable, and that is exactly the region where the solver
already plays near-optimally for free (§1). Its one defensible use — checking backup
fidelity — is subsumed by comparing backed-up `k=8` values against the exact ones.

---

## 6. Corrections made 2026-08-07 — do not re-derive

1. **"Not data-limited"** — wrong, computed from raw BCE gaps without subtracting the
   floor, which squashed a 7.6× ratio into a 0.015 nothing. `D_1`, `D_2` and `D_7` are
   data-limited; `D_6` is not.
2. **"Capacity ceiling at `D_6`"** — unsupported. Training error was still descending at
   step 4,000. See §4.1.
3. **"`D_7` is the worst-covered shell"** — it has the *best* held-out KL of any shell
   (0.0135). The 2.78× train/valid ratio is a small-shell artifact, not an accuracy
   statement. The depth-8 harvest built on this was dropped.
4. **"Undecided tail positions are genuine coin-flips"** (doc 18/20 §3.2) — no. An
   85%-undecided pool cannot score 0.23 BCE if its targets sit near 0.5; the floor would be
   0.59. "Undecided" means the *bound* could not prove a winner.
5. **Terminal `D_0` is not stored in pools** — a terminal value is one `compute_duel` call,
   so it is recomputed rather than shipped. This is not the same kind of decision as the
   decided/undecided ratio, where the discarded records cost a full exact solve.

---

## 7. Current state

```text
pool      artifacts/endgame_pilot/pool_k7_b0/   generating, batch_id 0, K=7, 64k games
corpus    artifacts/endgame_pilot/sp10_500k_k7_64k/   superseded, cannot be re-shaped
result    49.27% vs SP10-500k over 5,000 games (doc 20 §11.3)
branch    feat/tensor-v3-risk-features-and-lr-backoff
```

Next action once the pool completes: §4.1, the convergence test.
