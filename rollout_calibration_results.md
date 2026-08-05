# Rollout calibration: is the 0.486 plateau irreducible?

**Date:** 2026-08-05
**Tool:** `src/tools/rollout_calibration` (committed as `d80da75` — per-turn buckets, turn-uniform overall, 2.9× speedup)
**Checkpoints measured:**
- SP10-500k — `checkpoints/mlp-256/selfplay10/checkpoint_step_500000` (3×256, input 986)
- RunB-500k — `checkpoints/mlp-512/selfplay12/checkpoint_step_500000` (3×512, input 1010)

**Run parameters:** `--positions 2040 --rollouts 500 --threads 24 --cohort 64 --device cuda --seed 4242`
**Wall time:** 2420 s (SP10), 2417 s (RunB) — ~40 min each.

---

## 1. The question

Self-play training loss on `mlp-256/selfplay10` sat at ~0.486 for hundreds of thousands of
steps. Two explanations were on the table:

- **(a)** the loss is at the entropy floor — the outcome is genuinely that unpredictable, and
  no amount of further training can move the number; or
- **(b)** the net still has real prediction error and the plateau reflects a training failure.

The tool answers this by taking positions the net's own policy actually visits, running 500
Monte-Carlo rollouts per position **under that same policy** to get an empirical `p_true`, and
comparing the net's `p_hat` against it. Subtracting the rollout noise floor `p(1-p)/X` gives a
debiased MSE; the entropy `E[H(p_true)]` gives the irreducible part of the BCE, and
`BCE - E[H]` is the **headroom** — reducible error the net could in principle still remove.

## 2. Weighting matters (turn-uniform, not equal-weight)

Positions are bucketed by placements already made. The buckets are not equal width
(31/32/32/32/28 turns), so an equal-weight average over the five buckets mis-weights the
opening. The correct aggregate weights each bucket by its turn width.

| SP10-500k | equal-weight | turn-uniform |
|---|---|---|
| irreducible E[H(p_true)] | 0.47555 | **0.48124** |
| BCE against p_true | 0.48014 | **0.48573** |
| headroom | 0.00460 | **0.00449** |
| RMSE (win prob) | 0.03831 | 0.03804 |
| directional accuracy | 0.94804 | 0.94752 |

The 0.0056 shift is the bucket-width correction. It matters: equal-weight would have put the
measured BCE (0.48014) *below* the reported training loss (~0.486), which is incoherent.
Turn-uniform gives **0.48573 vs ~0.486** — a match to three decimals, and a strong independent
validation that the rollout measurement meters the same quantity the training loop reports.

## 3. Headline result — the plateau is ~99% irreducible

Turn-uniform aggregates:

| | E[H] | BCE | headroom | % of BCE | RMSE | dir. acc |
|---|---|---|---|---|---|---|
| SP10-500k (3×256) | 0.48124 | 0.48573 | **0.00449** | 0.92% | 0.03804 | 0.9475 |
| RunB-500k (3×512) | 0.48176 | 0.49039 | **0.00864** | 1.76% | 0.05411 | 0.9261 |

For SP10, headroom is 0.00449 nats = **0.92% of the loss**. Driving self-prediction error to
zero would move the training loss from 0.486 to 0.481 and no further. Question (a)-vs-(b) is
answered decisively in favour of **(a)** at the aggregate level.

**The E[H] comparison is fair.** `E[H]` is policy-dependent — each net is measured on the
positions its own play reaches — so a large gap would have invalidated the cross-net BCE
comparison. The gap is 0.0005 (0.48124 vs 0.48176), well inside the ~0.005 error bar, and the
per-bucket `E[H]` values track each other closely. Both nets visit positions of essentially
equal decidability, so the BCE difference is real signal.

## 4. The error is not evenly distributed — it concentrates in the endgame

### SP10-500k (3×256)

```
  bucket        n   mean p_emp   mean|e|   deb.MSE     RMSE   dir.acc     E[H]      BCE  headroom
  1-31         408      0.49996   0.02555   0.00061  0.02466   0.89951  0.66117  0.66249   0.00133
  32-63        408      0.50494   0.02979   0.00106  0.03260   0.94853  0.60018  0.60275   0.00257
  64-95        408      0.50228   0.03155   0.00136  0.03691   0.94363  0.51064  0.51434   0.00370
  96-127       408      0.51796   0.03168   0.00190  0.04360   0.96814  0.39733  0.40319   0.00586
  128-155      408      0.52815   0.02695   0.00240  0.04903   0.98039  0.20841  0.21795   0.00954
```

### RunB-500k (3×512)

```
  bucket        n   mean p_emp   mean|e|   deb.MSE     RMSE   dir.acc     E[H]      BCE  headroom
  1-31         408      0.50192   0.03196   0.00116  0.03408   0.84804  0.66030  0.66274   0.00244
  32-63        408      0.48914   0.03574   0.00175  0.04185   0.93137  0.58973  0.59388   0.00415
  64-95        408      0.50813   0.03759   0.00213  0.04620   0.93382  0.50785  0.51355   0.00570
  96-127       408      0.49673   0.03938   0.00302  0.05500   0.95833  0.41635  0.42513   0.00878
  128-155      408      0.50456   0.03726   0.00704  0.08390   0.96078  0.20562  0.22943   0.02381
```

Three things stand out for SP10, all monotone across five buckets and far outside the
~±0.0006 per-bucket error bar:

- **Headroom rises 7×** (0.00133 → 0.00954). As a share of that bucket's own loss it goes from
  0.20% to 4.38% — a **22× relative degradation**. Whatever prediction error remains lives
  almost entirely in the last third of the game.
- **Debiased MSE rises 4×**; win-prob RMSE doubles (0.025 → 0.049). The value head is least
  accurate where positions are most decided.
- **Directional accuracy runs the opposite way**, 90.0% → 98.0%. No contradiction: late
  positions are lopsided, so calling the winner is easy even while the probability itself is off.

The MSE result is counterintuitive but coherent. Opening positions cluster at p≈0.5 (mean
`p_emp` 0.49996), where "predict a coin flip" is nearly optimal and hard to get wrong. Endgame
positions have sharp discrete outcomes — one placement can flip the result — so precision there
is genuinely demanding. And the endgame is where a ranking error converts most directly into a
lost game, since there are few remaining moves to wash it out: small absolute nats,
disproportionate strength cost.

### RunB is worse than SP10 in every bucket

```
  bucket     SP10 headroom   RunB headroom   ratio    RMSE 256 -> 512
  1-31         0.00133         0.00244       1.85x    0.0247 -> 0.0341
  32-63        0.00257         0.00415       1.61x    0.0326 -> 0.0418
  64-95        0.00370         0.00570       1.54x    0.0369 -> 0.0462
  96-127       0.00586         0.00878       1.50x    0.0436 -> 0.0550
  128-155      0.00954         0.02381       2.50x    0.0490 -> 0.0839
```

Doubling the width doubled the headroom and made the win-prob RMSE 42% worse. It holds in
every bucket, so it isn't a tail effect. RunB's endgame headroom is **10.4% of its own bucket
loss**.

## 5. Why the 256 net stopped gaining strength through self-play

Two facts together, neither sufficient alone:

- *"Self-prediction is saturated"* alone would be unremarkable — a converged V^π is the normal
  state of policy evaluation, not a pathology.
- *"No head-to-head gain"* alone leaves open that the value head hadn't finished fitting.

Together they pin it down: the evaluation step has converged (headroom 0.0045 nats), and
greedy-over-that-value reproduces a policy that can't beat its own predecessor (50.06% at
200k→500k). **That is a fixed point of greedy policy iteration.**

The important part is what a fixed point is *not*: optimal. Under function approximation,
greedy policy iteration routinely stalls at policies nowhere near best. So:

- **Ruled out:** "the value head needs more steps / more capacity to fit its target." It fits
  its target to 0.9% of the loss. More of the same self-play cannot move that number, and the
  0.486 plateau is fully explained as outcome entropy rather than model error.
- **Not ruled out, and invisible to this measurement:** *ranking* errors. Both the training
  loss and this rollout measurement are strictly **on-policy** — they evaluate the states the
  net actually enters. An afterstate the policy never selects receives no gradient and can be
  valued arbitrarily wrongly, and neither metric will ever show it, while the argmax that
  decides strength runs over exactly those states. The documented SS/LS poison blind spot is a
  concrete instance: the net commits LS low in high-coefficient columns because it can't see
  the opponent's poison threat. Perfect self-prediction, wrong ranking.

That on-policy narrowness is not incidental. `selfplay10.yaml` / `selfplay12.yaml` both set
`initial_temperature: 0.001`, `min_temperature: 0.001`, `initial_epsilon: 0` — self-play is
effectively deterministic-greedy. `past_opponent_probability: 0.2` adds variety in the
*opponent*, but the learner's own action selection explores essentially nothing. A fixed point
is exactly what you'd predict, and the headroom number now says the value head has nothing left
to give within it.

## 6. Correction: RunB was still improving when it stopped

An earlier reading of these numbers concluded "capacity is not the binding constraint — the 512
net fits V^π worse, so width fails." **That conclusion was wrong**, because it leaned on the
flat training loss as a progress signal — the exact signal this exercise just proved is ~99%
noise.

`logs/mlp-512/selfplay12/training_log.csv` — loss vs step, lr constant at 0.00045 throughout:

```
  25k 0.477502    150k 0.481473    300k 0.479747    425k 0.486824
  50k 0.481944    175k 0.482551    325k 0.483302    450k 0.486068
  75k 0.483797    200k 0.486846    350k 0.482514    475k 0.488378
 100k 0.479326    225k 0.488017    375k 0.487455    500k 0.488253
 125k 0.482082    250k 0.478014    400k 0.488617
```

No trend, 0.477–0.489 the whole way. Meanwhile the **eval win rate against the reference
heuristic was climbing** (`logs/mlp-512/selfplay12/eval_log.csv`, 10k games per point):

```
   25k 0.7757    150k 0.7920    300k 0.8139    425k 0.8230
   50k 0.7765    175k 0.7950    325k 0.8152    450k 0.8218
   75k 0.7881    200k 0.8004    350k 0.8116    475k 0.8142
  100k 0.7844    225k 0.7923    375k 0.8223    500k 0.8199
  125k 0.7829    250k 0.8003    400k 0.8118
```

**+4.3pp across the run, still climbing at the end.** The LR backoff correctly never fired
(no `lr_backoff_log.csv`) — it triggers on eval win rate, not loss, and the run was genuinely
improving.

> **Correction (2026-08-05).** An earlier version of this section cited SP10's three LR
> back-offs (0.00045 → 0.000315 → 0.0002205 → 0.00015435) as independent corroboration that
> SP10 had plateaued. That is not valid. SP10 ran under the *old* ratchet criterion ("did this
> eval beat the best so far"), which `training_config.h:20-29` documents as firing on noise by
> construction — and names selfplay10 as the worked example of the failure. Those back-offs are
> evidence about the old criterion, not about SP10. The conclusion that SP10 plateaued still
> holds; it rests on the flat eval curve alone. selfplay12 ran under the current windowed test.

The headroom corroborates independently: RunB has 0.00864 nats of reducible error — by
definition not noise, and removable by further training. SP10 has 0.00449 and is at its floor.

| | eval win rate | headroom | verdict |
|---|---|---|---|
| SP10-500k | 0.8289, flat over 350k–500k (0.827–0.838, pure noise) | 0.00449 — at floor | **exhausted** |
| RunB-500k | 0.8199, rising 0.7765 → 0.8199 | 0.00864 — 2× reducible left | **not converged** |

Two independent measurements, same conclusion.

**Caveats on betting on it:**
- RunB is still ~1pp behind SP10 on the same reference (0.8199 vs 0.8289), consistent with the
  "~22 Elo behind its teacher" note in `selfplay12.yaml`. It has closed much of the gap but
  hasn't caught up.
- The climb is decelerating. Replaying the project's own plateau test
  (`lr_backoff_improving`, 3-eval windows, z=1.0) over selfplay12's eval history gives an
  unbroken "improving" verdict from 150k through 375k — then `False, True, False, True, False`
  from 400k to 500k. The non-improve streak never reaches the patience of 3, so no back-off was
  due; but the run entered the transition zone at ~400k, and 3 of the final 5 windows show no
  statistically visible gain.

## 7. The tournament gate — RUN, and it answers the width question

> Added 2026-08-05. These results existed in `logs/tournaments/` but had never been written up,
> so §6's "worth continuing" recommendation was made without them. **They supersede it.**

Two round-robin tournaments are on disk:

- `logs/tournaments/300k_raw.json` — 9 bots, 3000 games/matchup, 108k games (2026-08-03 16:58)
- `logs/tournaments/500k_raw.json` — 10 bots, **5000 games/matchup, 225k games** (2026-08-04 01:09)

The 500k grid satisfies the `selfplay12.yaml:18-21` decision rule exactly (endpoint vs
SP10-500k, ≥5000 games).

### The gate verdict

| bot | vs SP10-500k | 95% CI | avg margin |
|---|---|---|---|
| D-70k (start) | 47.27% | ±1.38 | −560.8 |
| RunB-300k | 45.02% | ±1.38 | −789.6 |
| RunB-350k | 46.63% | ±1.38 | −495.8 |
| RunB-400k | 47.53% | ±1.38 | −454.0 |
| RunB-450k | 48.38% | ±1.39 | −210.0 |
| RunB-475k | 47.15% | ±1.38 | −419.8 |
| **RunB-500k** | **47.96%** | **±1.38** → [46.58, 49.34] | −462.8 |

Against the rule — `>52%` capacity effect / `~50%` no gain / `<48%` 512 is worse — the endpoint
lands at **47.96%**, sitting on the "512 is worse" boundary with a CI that excludes 52%
decisively. **There is no capacity effect. The Run B hypothesis is answered, negatively.**

### The whole 500k run bought +0.69pp

The distilled student D-70k started at 47.27% against SP10-500k. RunB-500k ends at 47.96%.
**Half a million steps of self-play moved the net 0.69pp against a fixed strong reference** —
and it never recovered the distillation deficit, let alone exceeded it.

Against the weaker SP10-200k reference the trend is cleaner and monotone, but no faster:

```
  D-70k 46.94%  ->  b300 47.33%  ->  b400 48.41%  ->  b500 49.28%
```

≈ +0.6pp per 100k steps, still short of parity with the *200k* checkpoint of the 256 net.

### This is the heuristic proxy failing, exactly as the config predicted

The heuristic-V2 eval curve showed **+4.3pp** over the run (0.7757 → 0.8199). The head-to-head
against a real opponent shows **+0.69pp**. The proxy inflated the gain by ~6×. `selfplay12.yaml`
lines 6-8 called this in advance: a reference "where both nets score ~0.83 and a 3pp
head-to-head difference is invisible."

### Overall leaderboard (mean win rate, all 9 opponents)

```
  SP10-500k  55.88%      RunB-450k  53.01%      D-70k      52.36%
  SP10-200k  54.51%      RunB-400k  52.91%      RunB-300k  51.52%
  RunB-500k  53.98%      RunB-350k  52.41%      HeuristicV13 20.01%
  RunB-475k  53.43%
```

Every RunB checkpoint sits below **both** SP10 checkpoints.

### Marginal return is already at zero

RunB-500k against its own earlier selves:

```
  vs b300  51.70% ±1.39   SIGNIFICANT
  vs b350  51.08% ±1.39   not significant
  vs b400  52.02% ±1.38   SIGNIFICANT
  vs b450  51.30% ±1.39   not significant
  vs b475  50.80% ±1.39   not significant
```

The last 25k steps bought nothing measurable.

### ~~⚠️ Caveat: run-to-run variance exceeds the binomial CI~~ — RETRACTED 2026-08-05

An earlier version of this section claimed the true tournament error bar was nearer **±2pp**
than the binomial ±1.4, citing RunB-300k vs SP10-500k reading **47.20% ±1.79** in the 300k
tournament and **45.02% ±1.38** in the 500k one — a 2.2pp gap on the same matchup.

**That was a selection error.** It took the largest of five available cross-tournament
comparisons and generalised from it. Five fixed pairings appear in *both* tournaments:

```
  sp10_500 vs v13        80.65% (n=3000)  vs  81.38% (n=5000)   -0.80 SE
  sp10_200 vs v13        81.67%           vs  80.43%            +1.37 SE
  sp10_500 vs sp10_200   50.62%           vs  51.46%            -0.73 SE
  d70k     vs sp10_500   46.07%           vs  47.27%            -1.04 SE
  b300     vs sp10_500   47.20%           vs  45.02%            +1.89 SE
```

Mean |z| ≈ 1.2, and 1.89 is unremarkable as the largest of five draws. **There is no evidence
of excess run-to-run variance — binomial is the error bar.** So doubling games genuinely buys
the full √2: SE 0.71 → 0.50pp at 5k → 10k, 95% CI ±1.39 → ±0.98pp.

Two consequences. The b300 dip is *real*, not partly artifact — it needs no special pleading.
And keeping `sp10_500` plus a fixed heuristic in every tournament is worth its cost, because
those repeated pairings are what make this check possible at all.

## 8. Conclusions

1. **The 0.486 plateau is explained.** It is outcome entropy, ~99% irreducible, for both nets.
2. **⚠️ Neither the training loss nor the heuristic eval is a trustworthy progress signal.**
   The loss sat flat at 0.477–0.489 while the net changed; the heuristic curve showed +4.3pp
   where the real gain was +0.69pp. **Only head-to-head tournaments count.**
3. **SP10-500k is done.** At its self-prediction floor and flat on eval for 150k steps.
4. **RunB-500k is done too — not because it converged, but because it is going nowhere useful.**
   §6 concluded "worth continuing" from the eval curve and the headroom. The tournament
   overrides both: +0.69pp per 500k steps against a fixed reference, marginal return at zero
   over the last 25k, and still below its own distilled starting point relative to SP10.
5. **Width is refuted, not untested.** RunB's larger headroom reflects under-fitting, but the
   endpoint gate is what the hypothesis was defined on, and it reads 47.96%. Capacity is not
   the ceiling.
6. **Standing caveat:** the calibration tool measures V^π *self-prediction*, not strength.
   Small headroom does not imply no strength is available — Group H already showed values and
   rankings can come apart.

## 9. Leads, ranked

> **Exploration was tested and rejected — do not re-propose it without new evidence.**
> An earlier version of this section ranked exploration first, reasoning from the on-policy
> fixed point. That prediction was already falsified by experiments in `logs/mlp-256/`:
>
> - **`selfplay5/6/7` — a clean 3-arm A/B off one parent** (step-0 row byte-identical at 0.8402,
>   margin 7452.14; 10k-game evals). `T=0.01` → 0.8402 flat with margin +546. `T=0.001` →
>   −1.25pp (selfplay6) and flat-after-a-dip (selfplay7). Mild exploration: a wash.
> - **`selfplay8` — aggressive, `T=0.1` decaying to 0.001 over 300k** (training log confirms the
>   schedule actually traversed 0.0736 → 0.00102; 20k-game evals). **0.84285 → 0.83605.** Dipped
>   to 0.8219 at 50k, recovered to 0.84225 at 200k, finished ~0.7pp *below* its start.
>
> The low-temperature recipe is deliberate and validated: sharp self-play makes the TD targets
> crisp, the evaluation step converges tightly (headroom 0.00449 confirms it), and the
> approximation/play bootstrap closes. That cycle also predicts its own terminus — it runs until
> the greedy policy stops changing, i.e. the 50.06% at 200k→500k. SP10 did not stall; it
> *finished*.
>
> Residual caveat, for whoever revisits this: those tests were scored on heuristic-V2, the same
> proxy §7 measures as inflating +0.69pp into +4.3pp. A wash on that instrument is weaker
> evidence of a true wash than it appears, and the *margin* column — which did favour `T=0.01`
> (7998 vs 7328/7066) — is the more sensitive signal in those logs. Any revisit needs a
> head-to-head tournament, not another heuristic eval.

- **Endgame concentration.** Residual error is 22× worse relatively in buckets 128-155, where
  errors cost most and there are fewest remaining moves to wash them out. Now the top lead.
- **Training volume for the 512.** The 256 line cost ~2.25M self-play steps / ~37M games across
  9 chained runs to reach SP10-500k; RunB has had 500k steps / 4.9M games — 4.5× fewer steps,
  7.6× fewer games. Distillation transferred the teacher's *function*, not the experience that
  produced it. See §10.
- **Exploration.** ~~Top lead~~ **tested and rejected** — see box above.
- **Width.** ~~Untested~~ **closed** at 47.96%, though confounded with the volume gap above.

## 10. The 512 has had far less training than the 256 ever did

Lineage reconstructed from step-0 eval fingerprints (each run's opening eval identifies its
parent; `selfplay5/6/7` all open at 0.8402, so they are three branches off one parent, not a
chain):

```
seed 100k -> selfplay 30k -> selfplay2 300k -> selfplay3 300k -> selfplay4 120k
  -> selfplay7 100k -> selfplay8 300k -> selfplay9 500k -> selfplay10 500k
```

**≈ 2.25M self-play steps, ~37M games.** RunB: **500k steps, 4.9M games.**

This is a live confound on the §7 gate verdict. RunB is simultaneously the widest net *and* by
far the least-trained one, so 47.96% cannot cleanly separate "width does not help" from "width
has not had a comparable run." The 500k → 800k extension (launched 2026-08-05) is a first,
partial probe of that.

Caveat on reading the chain: it spans tensor version changes (selfplay9 opens at 0.7988 after
selfplay8 closed at 0.83605), so absolute win rates are **not** comparable across runs. The step
and game counts are solid; the cross-run win-rate trajectory is not.

Note that a further extension of selfplay12 changes nothing: from 47.96%, at the observed
~+0.6pp/100k, reaching the 52% gate needs ~700k more steps (~26 h) while extrapolating a
decelerating curve. A 300k extension lands ~49–50% — squarely in the "recovered the
distillation deficit only; no capacity gain" bucket the config already pre-labels as no signal.

## 11. The 800k extension and its tournament (2026-08-05)

Run and settled in one session. **Read this section before proposing anything about RunB.**

### What was run

`selfplay12` extended 500k -> 800k (config committed as `39f2db7`), resumed with optimizer and
replay buffer intact, ~11 h. Then a 4-bot tournament at **10,000 games/matchup** (60k games,
`logs/tournaments/800k_raw.json`) — a deliberately narrow field replacing the old 10-bot grid,
which buys +/-0.98pp per pairing instead of +/-1.39pp at a quarter of the cost.

### The gate: no capacity effect at 800k

```
                b775     b800   sp10_500      v13        leaderboard (mean of 3)
b775              —    50.47%    48.75%    80.90%        SP10-500k    61.27%
b800         49.53%        —    48.67%    80.32%        RunB-775k    60.04%
sp10_500     51.25%   51.33%         —    81.23%        RunB-800k    59.50%
v13          19.10%   19.68%    18.77%         —        HeuristicV13 19.18%
```

**RunB-800k vs SP10-500k = 48.67%, CI [47.69, 49.64]** — excludes the 52% bar decisively, sits
just under parity. Both checkpoints agree (48.75 / 48.67) and `b775` vs `b800` = 50.47% says the
last 25k did nothing.

### ⚠ But "closed" is the WRONG conclusion — the trend is not dead

An earlier draft of this section said width was closed. That conflated *"no significant gain over
300k steps"* with *"the rate is zero"*. The full trajectory against the frozen SP10-500k
reference:

```
d70k 47.27%  ->  b300 45.02% (trough)  ->  b500 47.96%  ->  b775 48.75%  ->  b800 48.67%
```

| window | rate | significance | 95% CI on rate |
|---|---|---|---|
| 300k -> 500k | +1.47pp/100k | 2.9 SE | [+0.49, +2.45] |
| 500k -> 800k | +0.24pp/100k | 0.8 SE | **[-0.33, +0.80]** |

From the trough it is **+3.65pp over 500k steps** — genuinely upward. The rate decelerated ~6x,
but the recent window cannot distinguish zero from +0.80pp/100k. Cost to reach the bar:

```
                        -> 50% parity     -> 52% bar
recent point estimate      554k / 21h      1387k / 52h
CI upper end               166k /  6h       416k / 16h
```

Also unrebutted: RunB has had 800k self-play steps against SP10's ~2.25M across nine chained
runs (§10). It is at ~1/3 the training and 1.3pp behind.

**The discriminating experiment is another ~300k** (800k -> 1.1M, ~11 h). At 0.24pp/100k it lands
~49.4%; at 0.80 it lands ~51.1%. Those are ~1.7pp apart, comfortably resolvable at +/-0.98pp.
Not started — pending a decision.

### The LR back-off: a real proxy gain that did not convert

The back-off fired at 675k (`lr_backoff_log.csv`: 0.00045 -> 0.000315) after three consecutive
non-improving windows, and the heuristic eval stepped up immediately:

```
pre-backoff  (525-675k, n=7)  0.8231   max 0.8252
post-backoff (700-800k, n=5)  0.8314   min 0.8260     +0.82pp, 3.7 SE
```

All five post-back-off evals exceed all seven prior ones — P = 1/C(12,5) ~ **0.13%**
distribution-free. The step change was real and is not in dispute. **It produced no measurable
strength**: the whole 500k->800k window, back-off included, moved head-to-head +0.71pp at 0.8 SE.

Third instance of the same pattern on this project:

| | proxy said | tournament said |
|---|---|---|
| Group H | BCE +0.00396 (t=9.4), heuristic +0.75pp | **-1.2pp Elo** |
| selfplay12 to 500k | heuristic +4.3pp over the run | **+0.69pp** |
| LR back-off | heuristic +0.82pp (3.7 SE, P=0.0013) | **+0.71pp, 0.8 SE** |

The two heuristics also disagree with each other: on V2 (training eval) RunB-800k reached parity
with SP10; on V13 it sits ~1pp behind. Neither matched the direct result.

### The cross-tournament control worked

`SP10-500k vs HeuristicV13`, the fixed pairing now carried through all three tournaments:

```
300k tourney   80.65% +/-1.41  (n=3000)
500k tourney   81.38% +/-1.08  (n=5000)
800k tourney   81.23% +/-0.77  (n=10000)
```

All overlapping — direct confirmation that tournament variance is binomial and that the "+/-2pp
real variance" claim retracted in §7 was indeed a selection error. **Keep `sp10_500` plus a
fixed heuristic in every future tournament**; those repeated pairings are the only reason this
check exists.

---

---

### Housekeeping notes

- Tool changes committed as `d80da75`. The new turn-uniform block was verified to reproduce the
  hand-derived numbers field-for-field before commit; the one 5th-decimal difference in debiased
  MSE is expected, since the tool reweights raw−noise at full precision while the hand check
  reweighted rounded bucket values.
- `.claude/settings.local.json` and the untracked `Testing/` were left alone.
