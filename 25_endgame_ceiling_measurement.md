# 25 — The exact-endgame method has a ~+1 ELO ceiling, and we measured it

Date: 2026-08-10 (overnight run following doc 24's retraction)

## Summary

The endgame programme is not failing because of a bug. It is working about as
well as it can, and its maximum possible payoff is roughly **+1 ELO** — one to
two orders of magnitude below what our tournaments can resolve.

We established this by measuring, against exact ground truth, how much win
probability the 2v2 baseline actually gives up inside the exactly-solvable tail.
The answer is: almost none.

## The measurement

`src/tools/endgame_policy_regret_2v2.cc`, run on `positions_v4_20k.bin`
(7,024,025 records, 20,000 games, verified v4 corpus).

For one game, the chosen afterstate at horizon `h+1` **is** the parent board of
the decision that produces horizon `h`. So:

* `V*(chosen(h+1))` values that position with everyone — including the upcoming
  decision — playing **optimally**.
* `V*(chosen(h))` values it after the baseline actually made that decision,
  optimal thereafter.

Their difference is the one-ply loss for the realized dice. Averaged over 20,000
games the dice integrate out, so the mean **is** the policy regret in win
probability. The parent value is converted to the decider's team before
subtracting (2v2 teams are seats by parity).

Structural validation: `parent.board.current_player == child.perspective_player`
held for **all 140,000 pairs**, zero mismatches. If the two records were ever
not consecutive plies the number would be meaningless, so this is load-bearing.

## Result

| horizon of resulting afterstate | mean one-ply regret | 95% CI | suboptimal rate |
|---|---|---|---|
| D_1 | −0.000122 | [−0.00088, +0.00063] | 7.05% |
| D_2 | +0.000191 | [−0.00052, +0.00090] | 10.80% |
| D_3 | +0.000056 | [−0.00066, +0.00077] | 15.26% |
| D_4 | +0.000277 | [−0.00056, +0.00112] | 22.07% |
| D_5 | +0.000239 | [−0.00059, +0.00107] | 26.87% |
| D_6 | +0.000603 | [−0.00016, +0.00136] | 32.21% |
| D_7 | +0.001669 | [+0.00104, +0.00230] | 37.11% |
| **ALL** | **+0.000416** | [+0.00013, +0.00070] | 21.62% |

The baseline plays a suboptimal endgame move 21.6% of the time, but those
mistakes are near-ties costing ~0.004 win probability each. Summed over the
last 7 plies the total given up per game is **0.0029 win probability**.

## Why that is a +1 ELO ceiling

Those 7 decisions alternate between the two teams, so our side's share is about
0.00146 — 0.146 percentage points of win rate. Win probability is zero-sum
between teams, so upgrading our team to perfect tail play while the opponent
stays baseline gains exactly our own forfeited share:

```
p = 0.50146  ->  ELO = 400 * log10(p/(1-p)) = +1.0
```

Crediting both teams' errors gives at most +2.

## This retroactively explains every result

**The 1v1 gain is real.** An earlier draft of this document claimed it was never
significant; that was wrong, because it looked only at the 30k-game tournaments
and missed the 550,000-game mega tournament, where every number rests on 100,000
games:

| 1v1 mega tournament (100k games each, pooled vs field) | win% | 95% CI | |
|---|---|---|---|
| Sweep-v1 (one sweep) | 50.75% | [50.44, 51.06] | **separates** |
| Sweep-v2s3 | 50.58% | [50.27, 50.89] | **separates** |
| SP10-500k (baseline) | 50.22% | [49.91, 50.53] | ns |
| SP10-200k | 49.07% | [48.76, 49.38] | separates |
| March | 48.58% | [48.27, 48.89] | separates |

Sweep-v1 also beats Sweep-h256 head to head at +8.1 ELO [+1.3, +14.9]. The
recorded "+3 ELO [+0,+6]" for one 1v1 sweep stands. Only the small 30k pairings
are individually ns, which is a statement about their power, not about the
effect.

The 2v2 arms, by contrast — a complete 2x2 over propagation and budget, every
cell 20,000 games against SP3-450k:

| | 30,400 steps | 121,600 steps |
|---|---|---|
| **no-backup** | +2 [−3, +7] | +1 [−4, +6] |
| **backup** | −1 [−6, +4] | +2 [−3, +7] |

All four indistinguishable from the baseline and from each other. This closes
three explanations at once: propagation does not help (rows match), it does not
hurt, and compute is not the constraint (columns match). No-backup is NOT better
at scale.

So the honest statement is **not** "the method never works". It is: the method
pays about +3 ELO in 1v1 and the 2v2 ceiling measured here is ~+1, which no 2v2
tournament we can afford could resolve.

### Why the two formats differ — MEASURED, and it predicts both results

The 1v1 corpus does survive (`artifacts/endgame_pilot/corpus_natural_d1d6/`,
64,000 games). `src/tools/endgame_policy_regret_1v1.cc` measures the same
quantity there. Its shape differs — one on-policy record per game, the live
pre-roll board at D_6, with counterfactual afterstates at D_1..D_5 — so the
chosen node at each depth is recovered as the unique member of level h that
every member of level h-1 extends by exactly one filled cell. Zero ambiguous
matches, zero perspective mismatches across 235,863 plies.

| ply | 1v1 regret | 2v2 regret |
|---|---|---|
| D_5 | +0.002410 [+0.00183,+0.00300] | +0.000239 |
| D_4 | +0.002019 [+0.00138,+0.00266] | +0.000277 |
| D_3 | +0.001891 [+0.00124,+0.00255] | +0.000056 |
| D_2 | +0.001295 [+0.00058,+0.00201] | +0.000191 |
| per-ply mean | **+0.001914** | **+0.000416** |
| summed | **0.007615** (4 plies) | 0.0029 (7 plies) |

Ceilings, taking our side's half of the forfeited probability:

```
1v1   0.007615 / 2 = 0.0038  -> +2.6 ELO   (LOWER BOUND: D_1 and D_6 absent)
2v2   0.0029   / 2 = 0.00145 -> +1.0 ELO
```

**Observed: 1v1 one sweep = +3 ELO [+0,+6]. 2v2 = null.** The predicted ceiling
reproduces the 1v1 gain and predicts the 2v2 null, from an independent
measurement that never looks at a tournament.

The mechanism is NOT tail coverage. It is regret per ply, 4.6x higher in 1v1.
The same remaining cells are divided among twice as many players, so at a given
horizon a 2v2 mover holds ~1.5 empty cells against ~3 in 1v1 (branching ~9
versus ~13.8 children). **The 2v2 endgame is more forced**, and a more forced
endgame has less to win back.

Caveats, stated because the agreement is close enough to be seductive: the two
corpora were produced by different baselines (1v1 SP10-500k mlp-256, 2v2
SP3-450k mlp-512), so some of the 4.6x may be net quality rather than format;
1v1's D_1 and D_6 are unmeasured so its total is a lower bound; and the halving
assumes decisions split evenly between sides, which is exact only on average.

## The deeper problem: regret lives where we cannot solve

Regret per ply rises steeply toward the frontier — roughly tripling from D_6 to
D_7:

```
D_3 0.00006   D_5 0.00024   D_6 0.00060   D_7 0.00167
```

The exact tail is precisely the region the bot has already mastered; a position
with three cells left has few options and little to get wrong. The errors are
earlier, in the midgame, where the branching is wide — and that is exactly where
exact solving is unaffordable. Exact endgame values target the part of the game
with the least headroom.

Extending the tail does not rescue this. Solving cost grows exponentially with
horizon while the recoverable regret grows only polynomially in the number of
plies covered, so each additional ply of exact solving buys progressively less
per unit of compute.

## The propagation operator is CORRECT — checked separately

`backup_quality_2v2` scores backed-up labels against exact V* at D_8 and reports
`backup error - network error`. Negative means the backed-up label is closer to
ground truth than the raw network value:

| model | mean delta |
|---|---|
| baseline SP3-450k | −0.001013 |
| v4_nobackup_30k | −0.002481 |
| v4_backup_30k | −0.002262 |
| v4_backup_121k | −0.002806 |

All negative. One ply of backup genuinely improves label accuracy, so there is
no bug in the propagation algorithm — it simply has almost nothing left to
recover. Combined with the three arms landing at +2 / −1 / +2 ELO, and with
quadrupling the step budget (30,400 → 121,600) changing nothing, the "it needed
more compute" explanation is also excluded.

## Is SEARCH the lever instead? Preliminary answer: probably not

`src/tools/search_headroom_2v2.cc` compares the deployed one-ply policy
(`argmax_c V_net(c)`) against a two-ply policy (`argmax_c` pre-roll expectimax
over c's children scored by the same network — the backup operator used as a
decision rule) and reports the win probability the one-ply policy leaves on the
table.

Preliminary run, 24 positions per horizon:

| horizon | search gap | move changed | mean children |
|---|---|---|---|
| D_4 | +0.000016 | 33.3% | 4 |
| D_6 | +0.000444 | 25.0% | 8 |
| D_12 | +0.001617 | 16.7% | 11 |
| D_40 | +0.000040 | 12.5% | 39 |
| D_80 | +0.000059 | 4.2% | 67 |
| D_160 | +0.000006 | 4.2% | 121 |
| D_240 | +0.000572 | 12.5% | 184 |
| D_300 | +0.000070 | 4.2% | 295 |

Calibration holds: at D_4/D_6 the estimator reports the same order of magnitude
as the exact regret measured above (0.0002–0.0006), so it is not manufacturing
signal. But midgame gaps are tiny and the two-ply policy changes the move only
~4% of the time at deep horizons.

The 96-position run sharpened this, and added a stakes column — how much win
probability separated best from worst at that decision:

| horizon | stakes (spread) | search gap | gap/stakes | move changed |
|---|---|---|---|---|
| D_8 | 0.0797 | +0.000002 | 0.00% | 16.7% |
| D_32 | 0.1332 | +0.000629 | 0.47% | 14.6% |
| D_96 | 0.1619 | +0.000114 | 0.07% | 10.4% |
| D_160 | 0.1547 | +0.000257 | 0.17% | 8.3% |
| D_280 | 0.1383 | +0.000356 | 0.26% | 11.5% |

Midgame decisions carry LARGE stakes — 0.10–0.18 win probability, ~30x the
entire endgame tail's budget — and the one-ply policy captures 99.5–99.9% of
them. Several gaps exclude zero.

### But those gaps are SELECTION BIAS — measured, not assumed

`gap = max_c V2(c) − V2(pick_1ply)` is NON-NEGATIVE BY CONSTRUCTION, because
pick_2ply maximises V2. Summed over ~156 plies the per-decision gaps would imply
a large total, so the bias had to be settled before acting on them.

`src/tools/search_vs_exact_2v2.cc` lets exact V* arbitrate instead, scoring both
policies on the same candidate set:

A first pass at n=120/horizon gave wildly unstable rows (D_8 +0.000913, D_9
−0.002304) and I briefly wrote it up as "search is dead". That was wrong: with
n=500 D_8 flips sign entirely. Recorded because the instability is the lesson —
the policies agree on 80–85% of decisions, so a row rests on a handful of
differing outcomes and means swing freely.

Powered run, 500 positions per horizon, with intervals:

| horizon | 1-ply | 2-ply | delta | 95% CI | better / worse |
|---|---|---|---|---|---|
| D_6 | 0.000289 | 0.000464 | +0.000175 | [−0.00009, +0.00044] | 7 / 2 |
| D_7 | 0.000254 | 0.000934 | +0.000680 | [−0.00034, +0.00170] | 3 / 10 |
| D_8 | 0.000983 | 0.000232 | −0.000751 | [−0.00188, +0.00037] | 6 / 6 |
| D_9 | 0.001601 | 0.001172 | −0.000429 | [−0.00129, +0.00043] | 10 / 6 |
| **ALL** | 0.000782 | 0.000700 | **−0.000081** | [−0.00052, +0.00036] | 26 / 24 |

**No measurable benefit from a second ply** — 26 better versus 24 worse is a
coin flip and the aggregate estimate is essentially zero.

IMPORTANT LIMITATION: this is measured at D_6..D_9 only, because that is where
exact V* is affordable — and that is exactly where the stakes are smallest. It
does NOT settle whether search helps in the midgame, where spreads are
0.10–0.18. No offline measurement can settle that; it needs an N-ply participant
in the player and a tournament. The claim established here is only that the
positive gaps from `search_headroom_2v2` are not evidence, being non-negative by
construction.

## Measurement implications

To detect a true +1 ELO effect at 95% confidence requires roughly **1.8 million
games** (`SE_p < 0.00037`). Our 20,000-game tournaments resolve ±4–5 ELO and the
40,000-game head-to-head ±3.4. No feasible tournament can measure this. Any
future claim of a small endgame gain must state its power, or it is noise.

## Why accurate values do not buy better play

Value error is far larger than policy regret on the same network and positions:

```
held-out value error vs exact V* (MAE)   ~0.016-0.023
actual one-ply policy regret              0.000416
```

### A tempting explanation that is WRONG — tested and refuted

The obvious reading is that the error is COMMON-MODE: siblings differ in one
cell, so the network misjudges them all in the same direction and the error
cancels in the argmax. That would imply the sweep optimises the wrong thing
(pointwise level rather than within-group differential) and would recommend a
ranking loss.

`src/tools/error_decomposition_2v2.cc` splits each group's error into the group
mean (invisible to argmax) and the deviation from it (the only part that can
flip a move). It does not hold:

| horizon | MAE | RMS common | RMS differential | ratio | argmax agree |
|---|---|---|---|---|---|
| D_1 | 0.01328 | 0.05187 | 0.04447 | 1.2x | 100.0% |
| D_4 | 0.02455 | 0.05350 | 0.05419 | 1.0x | 93.3% |
| D_7 | 0.02635 | 0.06054 | 0.03807 | 1.6x | 93.3% |
| **ALL** | 0.02281 | 0.05665 | 0.04521 | **1.3x** | **96.4%** |

A ratio of 1.3x is not cancellation. The differential error is real and roughly
as large as the common part, so the common-mode story is refuted and the
ranking-loss recommendation that followed from it is withdrawn.

### What is actually going on

The network's ranking agrees with exact V* on 96.4% of groups DESPITE a
differential error of ~0.045. That is only possible because the exact values
within a group are usually near-tied — mean spread over a group is 0.0596, and
only ~14.5% of groups have spread above 0.01 at all. Where the ranking is wrong,
there is almost nothing at stake.

So the explanation is not a training-objective pathology. It is the ceiling
again, seen from a second angle: **most endgame decisions are inconsequential**,
so even a substantially inaccurate value function plays them about as well as a
perfect one. Fixing the values cannot buy what the positions do not offer.

(A group-relative loss remains defensible on its own terms — the differential is
what the argmax consumes — but tonight's data do not support it as an
explanation of the nulls, and any gain it produced in the tail would still be
bounded by the same ~+1 ELO ceiling.)

## Model soup: the one training-free candidate

Since only the DIFFERENTIAL error can change a move, averaging several networks
should reduce it. Output averaging would need a new participant type in the
player; WEIGHT averaging produces an ordinary checkpoint that drops into the
existing tournament unchanged — and a tournament reaches the midgame, which no
offline measurement here can.

`src/tools/model_soup_2v2.cc` averages `checkpoint_step_450000` with all four
v4 swept models. This is only legitimate because every v4 model is fine-tuned
FROM 450k and therefore shares its loss basin; the tool prints the check:

```
v4_backup_30k     L2 distance from reference 15.78  (norm 319.16,  4.94%)
v4_backup_121k    30.36  ( 9.51%)
v4_nobackup_30k   11.91  ( 3.73%)
v4_nobackup_121k  21.41  ( 6.71%)
```

3.7–9.5% of the weight norm — same basin, so the average is meaningful.
Averaging independently-initialised nets would be garbage (hidden-unit
permutations), so do not point this at unrelated runs.

Effect on the error decomposition:

| | MAE | RMS differential | argmax agree |
|---|---|---|---|
| baseline SP3-450k | 0.02281 | 0.04521 | 96.4% |
| soup5 | 0.01695 | **0.04281** | 95.7% |

Value error down 26%; differential error — the part that moves decisions — down
5.3%. Modest, and offline metrics have misled repeatedly in this programme, so
the verdict is a tournament rather than these numbers.

### Tournament: 60,000 games

```
soup5 vs SP3-450k   +2 ELO [-0, +5]   50.32% [49.9, 50.7]   z ~ 1.58, p ~ 0.11
```

The best number of the night, and the only positive one from a TRAINING-FREE
change — but the interval touches zero, so it is a trend, not a result.

**Confound that must not be glossed:** soup5 contains the four v4 swept models,
which individually scored +2, −1, +2, +1. This +2 may simply BE the endgame
effect its ingredients already carried rather than a variance-reduction bonus
from averaging; the magnitudes are indistinguishable. Separating them needs a
soup of models that never saw endgame training (e.g. the 400k/425k/450k
self-play snapshots), noting those are individually weaker so a null there would
not cleanly refute averaging either.

### Tournament: 200,000 games — CONFIRMED

```
soup5 vs SP3-450k   100604-99389-7   50.30% [50.1, 50.5]
ELO  +2  [+1, +4]  *   (CI excludes 0)
```

**A real, statistically significant +2 ELO gain, with no retraining** — five
existing checkpoints averaged into one drop-in file, no player changes. This is
the only positive result the whole endgame programme produced in 2v2, and it did
not come from the endgame method.

Attribution is still open: soup5's ingredients each scored +2/-1/+2/+1
individually, so this may be their endgame training rather than the averaging.
The control is `soup3_selfplay` = mean(450k, 425k, 400k), which contains NO
endgame training. Note it is biased DOWNWARD, since 400k/425k are genuinely
weaker checkpoints — so a positive result there is strong evidence for
averaging, while a null is weak evidence against it.

## Recommendation

Stop investing compute in exact endgame values as a strength lever in 2v2. The
machinery is correct and worth keeping — corpus, solver, verifier, and the
regret tools are reusable, and the regret tool in particular is the right way to
ask "is there headroom here?" BEFORE building anything. Applying it first would
have saved this entire programme in 2v2.

Do not pursue deeper search either: measured against exact V*, a second ply does
not improve move selection (above).

What is left is the evaluation function itself. Midgame decisions carry stakes
of 0.10–0.18 win probability each — that is where the game is decided, and no
cheap trick reaches it. That means doc 24's structured/cardinal/DP-aware
representation work, or more self-play, both of which are full training runs.

### End-to-end check, and its limits

`verify_mechanism.sh` regenerated a corpus with the SWEPT model acting and
re-measured regret:

```
baseline SP3-450k    +0.000416  [+0.00013, +0.00070]   n=140,000
swept backup_121k    +0.000516  [-0.00006, +0.00109]   n= 35,000
```

No detectable change in play. But the difference is +0.0001 +- 0.00065, while
the entire available improvement is <=0.0004 — so this test CANNOT resolve what
it was built to find. The 5,000-game corpus has a quarter the samples and twice
the standard error; it was under-sized. Closing that would need ~50,000 games
(~3.5h) and still reach only ~2 sigma. Recorded as underpowered rather than
quietly reported as a null.

## Tools built for this investigation

All are reusable and cheap. The first one in particular should be run BEFORE
building anything else on a new idea — it would have capped this programme in an
hour instead of a fortnight.

| tool | question it answers |
|---|---|
| `endgame_policy_regret_2v2` | how much win probability does the bot forfeit per decision, vs exact V*? |
| `endgame_policy_regret_1v1` | same for 1v1 (different corpus shape; recovers the chosen node by structure) |
| `error_decomposition_2v2` | is the value error common-mode or differential? |
| `search_headroom_2v2` | what would a second ply be worth (BIASED — see below) |
| `search_vs_exact_2v2` | does a second ply actually pick better, with exact V* arbitrating? |
| `model_soup_2v2` | weight-average several checkpoints, with a basin sanity check |
| `ensemble_regret_2v2` | does output-averaging several nets pick better moves? |

## Methodological lessons, stated so they are not relearned

1. **Ask "is there headroom?" before building the thing that exploits it.** The
   regret tool is ~200 lines and settles in one hour what four tournaments and
   two weeks of engineering could not.
2. **Any metric of the form `max_c f(c) − f(chosen)` is biased upward** and
   cannot demonstrate improvement. `search_headroom_2v2` looked like it showed
   real headroom; with exact V* arbitrating, the effect vanished.
3. **Check the candidate set is the real one.** Requests enumerated at
   `rolls_left=2` union all dice outcomes, which made the baseline look
   catastrophically anti-optimal when it was not.
4. **Small n on a heavy-tailed statistic will lie with a straight face.** At
   n=120 the two-ply deltas alternated sign and looked decisive; at n=500 D_8
   flipped entirely. Report intervals, or report nothing.
5. **Underpowered nulls are not nulls.** The end-to-end mechanism check resolves
   ±0.00065 against an effect of ≤0.0004. Recorded as underpowered.
6. **Check the tournament that has the games in it.** The claim "1v1 was never
   significant" came from reading the 30k pairings and missing the 550k
   mega tournament, where it does separate.

## Artifacts

* `src/tools/endgame_policy_regret_2v2.cc` — the measurement
* `artifacts/endgame_2v2/positions_v4_20k.bin` — verified v4 corpus (PASS)
* `logs/tournaments/2v2_v4_nobackup_30k.json`, `2v2_v4_backup_30k.json`

## A metric that does NOT work, recorded so it is not retried

Comparing the chosen afterstate against the best of its sibling group. The
solver enumerates requests with `rolls_left = 2` — the start-of-turn legal set
with **no concrete dice** — so a sibling group is the union of placements over
all dice outcomes. The highest-V* sibling usually requires dice the bot never
rolled. Scored that way the baseline appears catastrophically anti-optimal
(2.58% optimal at D_7, far below chance, and argmin 37%), which is an artifact
of including unreachable actions, not a property of the policy.
