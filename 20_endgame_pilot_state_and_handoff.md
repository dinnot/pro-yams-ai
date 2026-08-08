# 20 — Exact-tail pilot: state, evidence and handoff

**Written:** 2026-08-06, end of session
**Purpose:** resume the doc-18 pilot from a cold start without re-deriving anything
**Reads with:** `21_endgame_plan_of_record.md` — **read that first**, it is the current plan
and supersedes parts of every other endgame doc. Then `17_endgame_exact_value_db.md` (design),
`18_endgame_exact_pilot_impl_plan.md` (pilot plan, see its §15),
`19_endgame_retrograde_followup_impl_plan.md` (follow-up)

---

## 1. One-paragraph status

**Updated 2026-08-07.** The doc-18 pilot has been built, trained and tournamented. It came back
**49.27% against SP10-500k** — no collapse, no win (§11.3). The exact supervision worked: it
closed 20–55% of the *reducible* endgame error. It also regressed decided-position accuracy 2.2×,
which nothing was watching, and the two plausibly cancel. Two changes followed. Generation is now
split into append-only raw **pools** and a seconds-long **prep** step, so the decided/undecided
ratio and every other shaping argument is free to vary without re-solving (§12). And the trainer
now measures and gates decided-position error alongside preservation (open item 7). The next
experiment is a ratio sweep — 0.85 / 0.70 / 0.50 from one pool — with the tournament as the gate.

Sections 2–10 describe the original 64k corpus and the state before that run; §11 and §12 are the
current picture. Where they disagree, §11/§12 win.

---

## 2. State of the original corpus — superseded, see §11/§12

The 64,000-game `K=7` corpus completed at ~02:50 on 2026-08-07 and was trained on (§11). It was
written by the pre-pool one-shot path, so it is **already balanced to 85% undecided and cannot be
re-shaped**: the 2.1M decided records it dropped are gone. Anything needing a different ratio
needs a fresh pool (§12).

```text
corpus    artifacts/endgame_pilot/sp10_500k_k7_64k/     (manifest.json present = complete)
spec      artifacts/endgame_pilot/experiment_spec.json  (frozen, hashed into the manifest)
log       artifacts/endgame_pilot/gen_k7_64k.log
288 min wall | 92.1 solver core-hours | 384,000 roots | 0.76 GiB shards
dedup removed 291,398 train + 28,643 validation duplicates
```

```text
 shell  undecided  anchors      total  undec% |    valid
   D_1     31,716    5,596     37,312   85.0% |    3,732
   D_2    118,672   20,942    139,614   85.0% |   13,950
   D_3    170,011   30,001    200,012   85.0% |   20,129
   D_4    314,824   55,557    370,381   85.0% |   36,981
   D_5    375,850   66,326    442,176   85.0% |   44,354
   D_6    557,857   98,445    656,302   85.0% |   66,075
   D_7     35,246    6,219     41,465   85.0% |    4,168
 TOTAL  1,604,176  283,086  1,887,262
train 3,724,733 records | validation 372,497 | 4,097,230 total
```

Every shell hit 85.0% exactly. Tensor materialisation at training time needs **15.0 GiB** of the
45 GiB free.

### The schedule this corpus will actually run

Computed from the real pools, so this is what to expect in `training_report.json`:

```text
 stage      pool |  newest   older  preserv  newest%
   D_1    37,312 |     466       0    7,726     5.7%
   D_2   139,614 |   1,745     466    5,981    21.3%
   D_3   200,012 |   2,500   1,616    4,076    30.5%
   D_4   370,381 |   4,096   1,215    2,881    50.0%
   D_5   442,176 |   4,096   1,563    2,533    50.0%
   D_6   656,302 |   4,096   1,742    2,354    50.0%
   D_7    41,465 |   1,036   1,849    5,307    12.6%

pres:new 1.7x | 28,000 total steps | 72.1M newest draws
final repeats per record: D_1 100, D_2 100, D_3 94, D_4 67, D_5 48, D_6 29, D_7 100
```

D_4-D_6 reach the intended 50% newest share; no shell exceeds the 100-repeat budget.

### Machine state — READ THIS FIRST

**The CPU clock cap does not survive a reboot, and it slows everything** — check it before any
throughput-bound work (tournaments especially):

```bash
./scripts/cpu_power.sh status     # what is the cap right now?
./scripts/cpu_power.sh normal     # restore the 5662 MHz hardware maximum
./scripts/cpu_power.sh mid        # 4.3 GHz, long jobs while the room is in use
./scripts/cpu_power.sh night      # 3.0 GHz, for long unattended jobs
```

Fan-noise lesson worth keeping: on this Ryzen 9 9900X the governor is `performance`, so
restricting core count does **not** quieten it — fewer active cores simply boost higher
(5.13 GHz) and package power, which is what fans track, barely moves. Frequency is the lever.
More cores at a lower clock beats fewer cores at full boost for any fixed noise budget. To go
quieter mid-job, the script also takes a bare MHz value (`./scripts/cpu_power.sh 2000`).

`taskset` on a live process still works if you want it, but loop over `/proc/<pid>/task/*` —
`taskset -acp` only walks the threads that exist at that instant.

---

## 3. The evidence base

Every number here is reproducible with tools in the repo. The full write-up is doc 18 §15; this
is the short version with the load-bearing figures.

### 3.1 The network is already exact on decided positions

`endgame_decided_probe`, 500 games, 78,000 on-policy afterstates, SP10-500k:

```text
inside horizon < 15:  40.6% of afterstates already decided
decided-win   n=1392  MAE 0.0015  p95 0.0073  BCE 0.0015
decided-loss  n=1451  MAE 0.0032  p95 0.0145  BCE 0.0033
error > 0.10: 5 of 2843 (0.18%)
```

Accuracy *improves* with horizon (MAE 0.0001 by h=12). The worst decided shell is `D_0` at
MAE 0.0055 — still negligible.

### 3.2 All the endgame error is in the undecided half

Same tool with `--exact-horizon 6`, comparing to exact `V*`:

```text
horizons 1..6      n      MAE      p95      BCE     err>0.10
decided          1920   0.0029   0.0138   0.0030    0.3%
undecided        1080   0.0518   0.2007   0.2779   15.6%
```

**17.7× worse in MAE, 93× in BCE.** This reconciles with `rollout_calibration_results.md` §4
(endgame error rising 7× across turn buckets): that study bucketed by *turn index* over all
positions, and turns 128–155 are horizons 1–28 where only ~21% are decided. Both findings hold.
Mean exact `V*` for undecided tail positions is ~0.50 from h=2 on — genuine coin-flips.

**This is the pilot's target signal, measured against exact truth rather than rollout estimates.
It is the strongest direct evidence for the pilot so far.**

### 3.3 Decidedness tensor features — measured and rejected

Proposal: two input features (decided-for-me / decided-against-me) so the net could shortcut
positions it currently derives arithmetically.

Cost was *not* the objection. Gated at `horizon < 15` it costs **+0.13% of self-play CPU**,
because the gate covers 9% of turns but only **0.89% of afterstates** — the endgame has few
empty cells, so few candidate placements, and tensor cost scales with afterstates.
(`generate_tensor_batch` is 80.8% of self-play CPU; ungated the feature costs +74% naive,
+13% column-incremental.)

Rejected because §3.1 shows no headroom: a perfect feature moves overall BCE by ~7e-5. The
capacity argument (freeing weights for undecided decisions) predicts visible error on decided
positions; there is none. **Do not revisit without new evidence of that error** — the probe
measures it directly in one command.

### 3.4 An unbalanced corpus is ~84% dead weight

200 games, `K=3`, before filtering:

```text
shell   records  decided  decided%
D_0         836      836    100.0%
D_1       1,061      922     86.9%
D_2       1,791    1,385     77.3%
D_3         177      117     66.1%
TOTAL     3,865    3,260     84.3%
targets: [1501,54,11,4,3,1,13,11,83,2184]  → 95.3% saturated
```

Signal density roughly doubles per shell with depth. Hence `--min-horizon` and
`--undecided-fraction`.

### 3.5 Depth benchmark (100 roots/depth, pruning on)

`artifacts/endgame_pilot/benchmark.json` — this is the frozen input the generator validates
against, do not regenerate it without regenerating the corpus.

```text
depth  median s   p90 s    max s    live nodes    prunes
  4     0.0000   0.0018   0.0070        7,419     7,519
  5     0.0007   0.0213   0.1218       96,009    93,000
  6     0.0211   0.2277   1.3475    1,138,902 1,088,159
  7     0.2929   3.5725  21.4856   16,939,014 18,017,359
```

Pruning is ~9.3× at depth 6 and reduces nodes ~10×, but node growth per depth is 13.6× pruned
vs 14.4× brute — **a constant factor, not a lower exponent**. It buys about one extra depth.

---

## 4. What was built this session

### New files

```text
src/endgame/decided_bound.h            sound decidedness bound + column-incremental cache
src/endgame/decided_bound.cc
src/tools/endgame_decided_probe.cc     checkpoint accuracy on decided vs undecided positions
tests/endgame/decided_bound_test.cc    6 tests incl. exhaustive-enumeration soundness
20_endgame_pilot_state_and_handoff.md  this file
```

### Changed

```text
src/engine/duel.{h,cc}          compute_duel_column extracted from compute_duel_columns
src/endgame/exact_solver.{h,cc} decidedness pruning (default ON, set_decidedness_pruning)
src/endgame/corpus.{h,cc}       corpus_deduplicate, corpus_balance_decidedness
src/tools/endgame_exact_gen.cc  --min-horizon, --undecided-fraction, --keep-duplicates,
                                decided/balance manifest stats, skips useless root solves
src/tools/endgame_exact_train.cc --min-horizon, --max-record-repeat (renamed), plan_stage
                                budget allocator, per-shell older sampling
src/tools/endgame_exact_bench.cc --no-decidedness-pruning, prune counters
tests/endgame/CMakeLists.txt    endgame_tensor_equivalence_with_dp entry
tests/endgame/exact_solver_test.cc  tensor-equivalence widened to mid-game fixtures
tests/endgame/corpus_test.cc    balancing + dedup tests
18_endgame_exact_pilot_impl_plan.md  revised throughout, new §15
```

### Why the decidedness bound is sound (the non-obvious part)

`compute_duel` is not a score comparison: the crush multiplier is a step function of the two
players' *ratio*, and the clean-column bonus drops 200→100 once a crush activates. So "more
points" is not automatically "better", and per-cell extremes are only a valid bound if the
margin is monotone.

It is monotone because `is_clean` requires `upper_sum >= 60` and `cell_sum >= upper_sum`, forcing
`raw >= 90` whenever a player is clean — which excludes exactly the low-score region where the
two effects invert. **This is a structural identity of any board with non-negative cells, not a
reachability argument**, which is what lets it cover the fabricated boards.

Verified by exhaustively enumerating every reachable final from 400 random tail boards ×
horizons 1–3: zero envelope violations. Plus 1,920 real positions where the exact solver agreed
with the bound's verdict.

Per-cell ceilings apply the full `validate_score` legality test including the *global* Golden
Rule floor and the SS/LS interlock; those can cross and leave an open cell unscoreable, and a
forced SS scratch then destroys a banked LS. Both handled (`doomed_by_partner`). Missing them
only loosens the bound, never breaks it.

---

## 5. Design decisions — settled, with reasons

Do not re-litigate these without new evidence.

| Decision | Reason |
|---|---|
| `D_0` not stored (`--min-horizon 1`) | A terminal afterstate's value is `compute_duel` on a full sheet. Ordinary self-play already emits one perfectly-labelled `D_0` example per game (`worker.cc:350`, `training_data.cc:96`), and the net is at MAE 0.0055 there. Exact supervision adds nothing. |
| Shells balanced to 85% undecided | §3.4. Decided records are ~free to produce but carry ~no signal. |
| Some decided records kept as anchors | They are the only thing holding §3.1 accuracy in place while undecided gradients move the weights. `--undecided-fraction 1.0` is rejected by the code for this reason. |
| Dedup keeps the **counterfactual** copy | The `D_h` on-policy afterstate *is* one of root `D_{h+1}`'s requests, so it is emitted twice. Dropping the counterfactual would punch a hole in a root's child set, which doc 19's child closure needs. Measured 3.3% of exact records; every duplicate group had this shape. |
| Repeat cap is per **shell**, not per bucket | A record is drawn as `newest` in its own stage and as `older` in every later one; both count. |
| Older bucket allocated per shell | Uniform sampling over the union gives every record the same draw rate, so the most-exhausted shell gates rehearsal for all others. |
| Preservation uncapped | Its targets are the baseline's own predictions, so re-drawing reinforces existing behaviour rather than memorising something new. |
| No generation during training | Doc 18 §9.1: the pilot needs a stationary offline dataset. Online consolidation is doc 19 §17. |
| Tensor features rejected | §3.3. |

`--undecided-fraction 0 --keep-duplicates` restores a dense, complete, fully-audited corpus for
a future doc-19 closure run.

---

## 6. Mistakes made this session — corrected, recorded so they are not repeated

1. **"Pruned values are bit-identical to brute force."** They are not. The dice transition
   probabilities sum to `1 - 2.554e-15`, so brute force returns a forced win as `1 - O(1e-15)`
   while pruning returns exactly `1.0`. Worst observed drift 4.44e-16 — and **the pruned value
   is the more accurate one**. Tests assert a 1e-12 tolerance, not equality.
2. **First repeat-cap fix only guarded the `newest` bucket.** `sample_pool` drew the older union
   uncapped, and in early stages that union *is* the small shells — `D_1` reached ~3,060
   effective repeats against a cap of 100. Fixed by the per-shell budget in `plan_stage`.
3. **`pres:new` ratios reported before that fix were understated** (3.0× where the truth was
   10.2×), because the uncapped older bucket was silently supplying most of the exact gradient.
4. **"~16k games needed"** was extrapolated from `K=3` density. `K=7` yields ~9× more undecided
   records per game (26.9 vs 3.0).
5. **A `self_play_tests` failure was blamed on the code.** It was contention: the suite ran
   against a 22-core job and took 68s instead of 8.2s, missing a wall-clock deadline.
6. **Generation was launched without a monitor** and ran 25 minutes unwatched. Arm the monitor
   at launch.

---

## 7. Resume instructions

### 7.1 Regenerate the corpus (only if it is lost, or a spec argument must change)

Generation is complete (§2); this is here because changing any trainer argument forces a rerun.

```bash
cd /home/sorin/pro_yams_ai
rm -rf artifacts/endgame_pilot/sp10_500k_k7_64k
nohup ./build/src/tools/endgame_exact_gen \
  --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
  --benchmark-report artifacts/endgame_pilot/benchmark.json \
  --experiment-spec artifacts/endgame_pilot/experiment_spec.json \
  --lucky-yams --games 64000 --min-horizon 1 --max-horizon 7 --undecided-fraction 0.85 \
  --preservation-per-game 32 --batch-games 128 --solver-threads 22 --tensor-check-roots 64 \
  --seed 20260805 --split-seed 1701 \
  --out artifacts/endgame_pilot/sp10_500k_k7_64k \
  > artifacts/endgame_pilot/gen_k7_64k.log 2>&1 &
echo $! > artifacts/endgame_pilot/gen.pid
```

### 7.2 Verify the corpus

```bash
python3 - <<'PY'
import json
c=json.load(open('artifacts/endgame_pilot/sp10_500k_k7_64k/manifest.json'))['corpus']
for h,v in sorted(c['train_shell_balance'].items(), key=lambda kv:int(kv[0])):
    print(f"D_{h}: {v['undecided']:>7,} undecided + {v['decided_kept']:>6,} anchors "
          f"= {100*v['achieved_undecided_fraction']:.1f}% undecided")
print('dedup:', c['train_duplicates_removed'], '+', c['validation_duplicates_removed'])
PY
```

Expect the §2 table: all shells at 85.0%, 1,604,176 undecided exact records.

### 7.3 Commit before training — DONE 2026-08-07

The pilot is committed on `feat/tensor-v3-risk-features-and-lr-backoff` as `640d57b` (exact
pre-roll EV), `46aca15` (trainer), `c0254ae` (endgame library, tools, tests) and `4574f83`
(these docs), with the full suite green at 16/16.

The corpus manifest still records `git: {commit: bfc1d29, dirty: true}`, and cannot be fixed
retroactively. That dirty tree *is* `c0254ae`'s tree for every file the generator depends on —
no `src/endgame` or `src/tools/endgame_*` file changed after generation — so the corpus is
reproducible from `c0254ae`. The training run will record a clean commit.

### 7.4 Train

The full suite must be green and the machine idle first.

```bash
ctest --test-dir build --output-on-failure          # expect 16/16
./build/src/tools/endgame_exact_train \
  --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
  --corpus artifacts/endgame_pilot/sp10_500k_k7_64k/manifest.json \
  --min-horizon 1 --max-horizon 7 \
  --steps-per-stage 4000 --batch-size 8192 --learning-rate 0.0001 \
  --eval-every 500 --eval-chunk 8192 --eval-cap-per-pool 50000 \
  --tensor-threads 24 --max-preservation-p95 0.20 --max-record-repeat 100 \
  --max-decided-mae-ratio 1.5 \
  --seed 1701 --out checkpoints/endgame_pilot/sp10_500k_k7_64k
```

`--max-decided-mae-ratio` is optional in the experiment spec: corpora prepared before the gate
existed default it rather than being invalidated, but a spec that declares it makes it binding
like every other argument.

Every argument must match `artifacts/endgame_pilot/experiment_spec.json` or the trainer refuses
to start — deliberately, so nobody fishes for hyperparameters after seeing results. Changing any
of them means regenerating the corpus (~3.4h), even though the corpus does not depend on them.
**This coupling is worth revisiting**: the spec should probably separate corpus-affecting
arguments from trainer-only ones.

Needs ~16 GB RAM for tensor materialisation (45 GB free).

### 7.5 The first thing to look at in the training report

`checkpoints/endgame_pilot/sp10_500k_k7_64k/training_report.json`, per stage:

- `training_audit.newest_exact.bce` vs `exact_validation_by_horizon` — **if training BCE
  collapses while validation stalls, we are data-limited**; 128k games is 6.8h and the obvious
  next move. If both move together, more data was never the constraint.
- `preservation_validation.p95_abs_error` — must stay under 0.20 or no checkpoint is accepted.
- `cumulative_repeats_by_shell` — should end at ≤100 everywhere. If not, the budget allocator is
  wrong again.
- `batch_counts` — expect roughly D_1 5.7%, D_2 21%, D_3 31%, D_4–D_6 50%, D_7 12.7% newest.
- `exact_validation_by_decidedness` and each shell's `by_decidedness` — the split that the first
  run lacked. Undecided MAE should fall; decided MAE is the one that quietly rose 2.2× last time
  (§11.3). `decided_ok` false anywhere means the gate caught it.

### 7.6 Then tournament (the only real gate)

Doc 18 §10: 5,000-game collapse smoke first, then the 30,000-game comparison against
SP10-500k, analysed with `tools/tournament_report.py --ref SP10-500k --boot 1000`.
Held-out BCE is a health check, never a substitute.

---

## 8. Reference numbers from the completed 32k corpus

`artifacts/endgame_pilot/sp10_500k_k7_32k_steps10k/` — superseded (its spec pins
`steps_per_stage: 10000`) but kept for comparison. 101.5 min wall, 30.4 solver-core-hours,
192,000 roots, 0.38 GiB shards, 144,995 + 15,015 duplicates removed.

```text
 shell  undecided  anchors     total   undec%
   D_1     16,026    2,828    18,854    85.0%
   D_2     59,531   10,505    70,036    85.0%
   D_3     86,051   15,185   101,236    85.0%
   D_4    158,237   27,924   186,161    85.0%
   D_5    189,062   33,363   222,425    85.0%
   D_6    279,806   49,377   329,183    85.0%
   D_7     17,681    3,120    20,801    85.0%
 TOTAL    806,394  142,302   948,696
train 1,868,635 records | validation 196,166 (100,144 exact)
```

Shell sizes are **U-shaped**: `D_1` is thin because it is 87% decided and gets trimmed hardest,
`D_7` is thin because it holds one on-policy root per game, `D_6` is fattest because it receives
counterfactuals from the wide depth-7 roots (~18 requests each).

### Why 64k and not more

At `steps_per_stage 4000`, 64k already puts D_4–D_6 (78% of the exact records) at the full 50%
newest share. Beyond that:

```text
  games |    D1     D2     D3     D4     D5     D6     D7 | pres:new  undec exact    RAM   time
    64k |  5.7%  21.4%  30.9%  50.0%  50.0%  50.0%  12.7% |     1.7x       1.61M  15.2GB  3.4h
   128k | 11.5%  42.7%  50.0%  50.0%  50.0%  50.0%  25.4% |     1.1x       3.23M  30.3GB  6.8h
   256k | 23.0%  50.0%  50.0%  50.0%  50.0%  50.0%  50.0% |     0.7x       6.45M  60.7GB 13.6h
```

- `D_1` and `D_7` stay cap-bound at any plausible count (they need ~556k and ~504k games).
- The trainer materialises all tensors in RAM, so **128k is the hard ceiling** on this machine
  (30.3 GB of 45 GB free); 256k needs a streaming loader.
- `pres:new` below ~1 may be actively wrong — preservation is what stops the fine-tune damaging
  the 96% of the game the corpus does not cover.
- ~~We do not yet know whether the pilot is data-limited.~~ It is, in `D_1`/`D_2`/`D_7` only —
  see §11.4. More `K=7` games is the wrong instrument for that; see open item 1.

---

## 9. Open items

1. **Feed the starved shells.** §11.4 shows `D_1` (7.6×) and `D_7` (2.8×) overfitting badly while
   `D_6` does not (1.11×). A shallow `K=2` pool over many games costs self-play time only —
   depth-2 solves are free next to the depth-7 ones that dominate the 92 core-hours — and is much
   better targeted than a blanket 128k-game `K=7` regeneration, 78% of which lands on shells that
   are not data-limited.
2. **Frontier coverage.** `D_7` is on-policy-only at 0.65 records/game. Harvesting depth-8
   parents would give it dense request groups like every other shell — doc 18 §3's "one
   additional solve shell", ~7h at 32k games. This is the fix for `D_7`; more games is not.
3. **Subtree emission.** Root `h`'s entire search is a subtree of root `h+1`'s, so ~7% of solve
   time is redundant. Recovering it needs subtree emission, still a doc-18 §7.4 non-goal.
4. ~~**Spec/corpus coupling**~~ — **done**, §12. Prep owns every shaping argument now.
5. ~~**Commit the branch.**~~ — done, §7.3.
6. **Doc 19 is untouched** and still assumes dense complete groups. Any closure run must
   prep with `--undecided-fraction 0 --keep-duplicates`; the pool already keeps everything
   except `D_0`, which a closure pass rebuilds with one `compute_duel` per leaf.
7. ~~**Guard the decided half.**~~ — **done.** The trainer now splits every exact evaluation
   into decided/undecided (pooled and per shell), records the baseline's own decided MAE as a
   budget, and refuses to accept a checkpoint that exceeds it by more than
   `--max-decided-mae-ratio` (default 1.5), exactly as it refuses one that breaks preservation.
   Failing evals print `!` next to `dec-mae current/budget`; a stage where nothing passes is
   marked `acceptance_ambiguous` and falls back to `_final`.
8. **Lower the learning rate.** Every stage's best checkpoint lands at step 500–2000 of 4000.
   Now cheap to test: re-prep costs seconds (§12).

---

## 11. Results of the first training run — 2026-08-07

Trained from `artifacts/endgame_pilot/sp10_500k_k7_64k`, 28,000 steps in 136 seconds
(15.4 GiB of tensors materialised in 3.7s). Output in
`checkpoints/endgame_pilot/sp10_500k_k7_64k/`; baseline verified unchanged.

### 11.1 Read BCE against its floor, or you will misread everything

The exact targets are perfect-play win *probabilities*, so cross-entropy carries an irreducible
`E[H(y)]` that a model outputting exactly `V*` would still pay:
`BCE(p,y) = H(y) + KL(y‖p)`. Measured over the validation shard:

```text
shell   n        mean y   H(y) floor   y<0.02   y>0.98   0.2<y<0.8
 D_1    3,732     0.862      0.2047     6.5%    24.9%      6.6%
 D_2   13,950     0.510      0.1987    14.2%    15.7%      5.9%
 D_4   36,981     0.523      0.2046    19.0%    23.3%     13.7%
 D_6   66,075     0.524      0.2091    21.7%    25.3%     16.2%
 D_7    4,168     0.522      0.2102    22.2%    26.2%     16.6%
 ALL  189,389     0.550      0.2070
```

**~89% of the reported BCE is that constant.** The zero-floor views are KL (BCE minus the floor)
and MAE. Note this also refutes doc 18's "undecided tail positions are genuine coin-flips":
an 85%-undecided pool cannot score 0.23 BCE if its targets sit near 0.5 — the floor would be
0.59. "Undecided" means the *bound* could not prove a winner, not that the position is close.

### 11.2 What the fine-tune actually did

```text
      floor  |  sp10    h7best  |  excess: sp10   h7best  | closed
 D_1  0.2047 | 0.2520   0.2258  |       0.0473   0.0211   |  55%
 D_2  0.1987 | 0.2395   0.2281  |       0.0408   0.0294   |  28%
 D_4  0.2046 | 0.2315   0.2263  |       0.0269   0.0217   |  20%
 D_6  0.2091 | 0.2296   0.2253  |       0.0205   0.0162   |  21%
 D_7  0.2102 | 0.2283   0.2237  |       0.0181   0.0135   |  25%
```

Preservation p95 peaked at 0.0246 against the 0.20 budget and was never the binding constraint;
`acceptance_ambiguous` false in all seven stages; repeat caps held at exactly 100.

### 11.3 Tournament: no change — and the probe says why

`logs/tournaments/endgame_pilot_smoke_5k.json`: **49.27%**, CI [47.9, 50.7] over 5,000 games.
Not a collapse, not a win. `endgame_decided_probe`, 500 fresh games each, exact to horizon 7:

```text
                    sp10-500k   h7_best   h7_final
undecided  MAE         0.0491    0.0425    0.0394
           BCE         0.2743    0.2751    0.2514
decided    MAE         0.0029    0.0063    0.0049
           err>0.10    5         17        14
```

**The fine-tune bought undecided accuracy by selling decided accuracy** — `D_1` decided MAE
0.0039 → 0.0122. Decided positions are 60% of tail afterstates, so this plausibly cancels.
The 15% anchors were not enough, and nothing in the acceptance gate watched them.

Caveat: each probe plays its own games, so `h7_final` vs `h7_best` is confounded by distribution;
on the shared corpus validation set they are identical to four decimals. Do not conclude one is
better. The decided regression is trustworthy — it appears in both checkpoints at every horizon.

This also **meets §3.3's own re-open condition** for decidedness tensor features: there is now
measurable error on decided positions. It was created by our own fine-tune rather than found in
the baseline, but the capacity argument now has the evidence it lacked.

### 11.4 It is data-limited after all

Subtract the floor and the train/valid gap inverts. The training pool is the newest shell (seen,
repeated up to the cap); validation is held out:

```text
      records  repeats |  KL train  KL valid  ratio
 D_1   37,312     50.0 |    0.0092    0.0175   1.90x   (step 500)
 D_1                   |    0.0023    0.0174   7.63x   (step 4000)
 D_2  139,614     50.0 |    0.0124    0.0294   2.37x
 D_3  200,012     50.0 |    0.0184    0.0255   1.39x
 D_4  370,381     44.2 |    0.0148    0.0222   1.50x
 D_5  442,176     37.1 |    0.0085    0.0183   2.15x
 D_6  656,302     25.0 |    0.0146    0.0162   1.11x
 D_7   41,465     99.9 |    0.0049    0.0135   2.78x
```

`D_1`'s training error falls 4× while validation moves by 0.0001 — §7.5's data-limited signature,
and the ratio tracks shell size monotonically. **An earlier reading of this session called the run
"not data-limited"; that was computed from raw BCE gaps without subtracting the floor, where the
0.207 constant squashes a 7.6× ratio into a 0.015 nothing.** The plateau is memorisation, not
gradient noise: `V*` is a deterministic function of the board, so at `p=y` the per-example
gradient is exactly zero and there is no label noise to average over.

---

## 12. Pools and prep — generate once, shape freely

Corpus generation used to be one step, so changing a pure filter cost a full regeneration:
288 minutes and 92 solver core-hours. The split now follows the cost.

```bash
# Slow, additive, append-only. One directory per batch. --batch-id MUST be unique.
./build/src/tools/endgame_exact_gen --checkpoint <stem> --benchmark-report <bench.json> \
  --lucky-yams --games 64000 --max-horizon 7 --preservation-per-game 64 \
  --seed 20260805 --batch-id 0 --pool-out artifacts/endgame_pilot/pool_b0

# Seconds. Every shaping argument lives here and is free to vary.
./build/src/tools/endgame_corpus_prep \
  --pool artifacts/endgame_pilot/pool_b0 --pool artifacts/endgame_pilot/pool_b1 \
  --experiment-spec artifacts/endgame_pilot/experiment_spec.json \
  --min-horizon 1 --max-horizon 7 --undecided-fraction 0.85 --preservation-per-game 32 \
  --out artifacts/endgame_pilot/<corpus>
```

A pool is raw on purpose: every shell from `D_1` to `K`, decided and undecided alike, duplicates
intact, both splits in one shard. Prep filters, subsamples preservation, deduplicates, balances
and splits. `--max-horizon` can be **narrowed** at prep but never widened.

**The one thing a pool does not store is `D_0`**, and the reason is not §5's "it carries no
signal" — it is that a terminal value is a single `compute_duel` call on a full sheet, so storing
it is redundancy rather than deferred optionality. The decided/undecided ratio is a real choice
worth deferring because every decided record cost an exact solve; `D_0` costs nothing to rebuild
from the `D_1` boards, including for a future doc-19 closure. The floor also stops the depth-1
root being solved at all, which produces nothing else: its own `D_1` label is a duplicate of a
depth-2 root's counterfactual, and prep would drop it. Measured on a 300-game `K=3` pool: 19.1%
smaller, one third fewer root solves, and the prepped corpus byte-identical either way.
Prep refuses `--min-horizon 0` rather than silently producing an empty shell.

**What is baked into the games and cannot be reconciled at prep:** the baseline checkpoint (it
played the games *and* labelled the preservation set), the ruleset, the split seed, and the
seed scheme. Prep refuses to merge pools that disagree on any of them.

**Batch identity is load-bearing.** `game_id` is now `(batch_id << 32) | local_index` and the
per-game RNG seed is a hash of it. The old derivation was `seed + local_index`, under which two
batches seeded 1000 and 1001 replayed 63,999 of the same 64,000 games and every batch restarted
`game_id` at 0 — which would have corrupted the split, `root_id` and all dedup provenance on the
first merge. Manifests record `game_seed_scheme: 2`; prep refuses to mix schemes. **This changes
which games a given `--seed` produces, so pre-2026-08-07 corpora are only reproducible from their
recorded commit.**

The integration test pins the properties that make this safe: a single-pool prep is byte-identical
to the old one-shot generator on the same games, merging is independent of `--pool` order, two
batches sharing a seed produce different games, and a duplicate `--batch-id` is rejected.

**What the split costs.** Fishing for hyperparameters used to cost 3.4 hours; it now costs
seconds. Prep still writes a hashed `preflight_manifest.json` freezing the trainer arguments
before a single record is written, and the corpus manifest names it — so the declaration still
precedes the corpus. But the guard is now a record, not a barrier. The real protection remains
the tournament being the only gate.

---

## 10. Tool cheat-sheet

```bash
# Depth benchmark, with/without pruning
./build/src/tools/endgame_exact_bench --checkpoint <stem> --lucky-yams \
  --max-live-depth 7 --roots-per-depth 100 [--no-decidedness-pruning] --json-out out.json

# Is the checkpoint already right about decided positions? (§3.1/§3.2)
./build/src/tools/endgame_decided_probe --checkpoint <stem> --lucky-yams \
  --games 500 --gate-horizon 15 --exact-horizon 6 --exact-threads 20 --json-out out.json

# Pool generation (slow, additive) / corpus shaping (seconds): §12
# One-shot corpus generation / training: §7.1 / §7.4
```

Test suites: `ctest --test-dir build -R 'endgame|solver_tests'`. `endgame_tests` runs with
`PRO_YAMS_NO_DP=1` for speed; `endgame_tensor_equivalence_with_dp` re-runs the tensor check with
the 3.4 GB DP cache mmap'd, and is skipped if `cache/dp_tables/dp_v1.bin` is absent.
