# 21 — Exact endgame supervision: plan of record

**Written:** 2026-08-07
**Status:** active. This is the current plan; read it before 18/19/20.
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

**4.1 Is anything converged?** No. Training KL was still falling monotonically at step
4,000 in every shell (`D_6`: 0.01699 → 0.01460, still −0.0008 per 1,500 steps at the end),
while validation had gone flat. Nothing plateaued; the run simply stopped mid-descent.

Test: one shell, `--min-horizon 6 --max-horizon 6`, 40,000 steps.

- training KL → ~0, validation stalls → **generalization/data limit**; more capacity hurts
- training KL stalls well above 0 → **capacity**, since §4.2 has ruled out identifiability

Cheapest test on the list — a full 7-stage run is 136 seconds. Needs a purpose-built
diagnostic corpus with its own spec; do not weaken the spec guard to run it.

**4.2 Does the tensor determine `V*`? — ANSWERED 2026-08-07: yes.**
`endgame_identifiability` generates every exact record's tensor, hashes it, and re-checks
every candidate group byte-for-byte so a 64-bit collision cannot be misread as a real one.

```text
                 validation      train
records            189,389    1,887,262
collisions               0            0
irreducible KL         0.0          0.0
```

At SP10's 986-wide input, **not one pair of positions with different `V*` shares a tensor**
— across 2.08M exact records. Identifiability imposes no floor at all, so a sufficiently
large network could in principle reach zero error. Nothing wider needs testing: 1010 is a
superset of 986's features and can only separate more.

This removes one of the three explanations for the ~0.016 residual. It is capacity or
optimisation, which makes §4.1 the decisive test rather than one of three.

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

**4.5 Decided ratio.** The first run regressed decided-position MAE 2.2× while improving
undecided. Sweep 0.85 / 0.70 / 0.50 from one pool (10ms each) and read the new decided
gate. Note `D_6` and `D_7` cannot reach 50% — they hold fewer decided records than
undecided ones, structurally.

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

## 5. Measurement discipline

**Never read raw BCE.** Targets are win probabilities, so `BCE = H(y) + KL(y‖p)` and
`E[H(y)] ≈ 0.207` — about 89% of every number. Use KL (BCE minus the floor) or MAE, both
of which are zero at perfect play. Reading raw BCE is what produced a wrong "not
data-limited" verdict on 2026-08-07.

**Per-shell floors:** D_1 0.2047, D_2 0.1987, D_3 0.2035, D_4 0.2046, D_5 0.2102,
D_6 0.2091, D_7 0.2102.

**`endgame_decided_probe` comparisons are confounded.** It plays its own games with the
checkpoint under test, so every checkpoint is scored on a different position set. Before it
is used as a gate it needs a fixed position set (a `--positions-from` flag reading a corpus
shard).

**Tournament against the fine-tune's own base**, not against SP10-500k, or base strength
confounds the endgame contribution. The tournament remains the only strength gate; held-out
error is a health check. Four proxies have now moved while the tournament said nothing.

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
