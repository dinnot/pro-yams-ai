# Sweep v1 — results and where the propagation stands

Written 2026-08-08. Reads cold; assumes only that you know the goal is to
propagate exact endgame values backward toward turn 0.

## What was run

`endgame_sweep` (src/tools/endgame_sweep.cc), the fixed all-horizon buffer
design. One buffer holding positions at every horizon 1..155, every training
batch sampling all horizons roughly equally, labels replaced shell by shell
from the endgame outward.

    ./artifacts/endgame_pilot/sweep_v1.sh          # start
    ./artifacts/endgame_pilot/sweep_v1.sh resume   # after any interruption

- baseline: `checkpoints/mlp-256/selfplay10/checkpoint_step_500000`
- pools: `pool_k7_b0` + `pool_k8_b1..b3` (9.66M records)
- `--shell-from 8 --exact-through 7`: D_1..D_7 keep exact V*, D_8..D_155 swept
- 30k positions/horizon, exact horizons capped at 150k, 400 steps/shell,
  batch 8192, LR 1e-4
- 148 shells in **23.2 minutes**; output `checkpoints/endgame_pilot/sweep_v1/`

## Result: parity. Not a gain, but no longer a loss.

30k games/matchup, three-way (`logs/tournaments/sweep_v1_30k.json`):

    Sweep-D155    +1 ELO  [ -2, +4]     h2h 50.28% [49.7,50.8]  vs SP10-500k
    March-D155   -11 ELO  [-14, -7] *   h2h 48.36% [47.8,48.9]  vs SP10-500k

The march was included as a control and reproduced its known deficit exactly.
So the structural fix **did** work as a fix: it removed the march's 1.65pp
loss. It did not produce a gain.

This is now the third route to the same wall:

| approach | ELO vs SP10-500k |
|---|---|
| Phase 1, exact supervision D_1..D_6 | +0 [-3,+3] |
| Phase 2, shell-by-shell march | -14 (confirmed -11 [-14,-7]) |
| Sweep v1, all-horizon buffer | +1 [-2,+4] |

## FINAL RESULT (2026-08-08): one sweep is the whole product

550k-game mega tournament, 11 participants, 10k games/matchup, 100k games
behind every number. `logs/tournaments/mega_10000.json`,
`artifacts/endgame_pilot/mega_tournament_report.txt`.

    #  Bot                Win%        95% CI      ELO vs SP10-500k
    1  Sweep-v1          50.7%   [50.4,51.1]      +3  [ +0, +6] *
    2  Sweep-v2s3        50.6%   [50.3,50.9]      +2  [ -0, +5]
    3  Sweep-h512        50.4%   [50.1,50.7]      +1  [ -2, +4]
    4  Sweep-v3s3        50.3%   [50.0,50.6]      +1  [ -2, +4]
    5  SP10-500k         50.2%   [49.9,50.5]       0
    6  Sweep-h256        50.2%   [49.9,50.5]      -0  [ -3, +3]
    7  Sweep-h256b       50.0%   [49.7,50.3]      -1  [ -4, +2]
    8  Sweep-h512b       49.9%   [49.6,50.2]      -2  [ -5, +1]
    9  RunB-800k         49.9%   [49.6,50.2]      -2  [ -5, +1]
    10 SP10-200k         49.1%   [48.8,49.4]      -7  [-10, -4] *
    11 March-D155        48.6%   [48.3,48.9]     -10  [-13, -7] *

**Only Sweep-v1 separates from the baseline, and only barely.** The 256 line
decays monotonically with more sweeping -- five points in exact rank order,
Spearman rho = -1, p ~ 0.017:

    sweeps    1       4       7      13      25
    win%    50.75%  50.58%  50.30%  50.21%  50.02%     (SP10-500k = 50.22%)

By 25 sweeps it is BELOW where it started. Sweep-h256 (13) loses head-to-head
to Sweep-v1 (1) at 48.83%, significant on its own with no modelling.

**Capacity does not help.** Both lines gained the same from their first pass:

    mlp-256   SP10-500k 50.22% -> Sweep-v1   50.75%   +0.53pp
    mlp-512   RunB-800k 49.92% -> Sweep-h512 50.40%   +0.48pp

**Mechanism.** Each pass re-derives labels from a value function that has
drifted further from any outcome-grounded anchor, so the exact truth at
D_1..D_7 is progressively diluted by 148 shells of recycled opinion. That is
the fitted-value-iteration drift flagged in the "outcome grounding" section
below and deliberately deferred. It is now the load-bearing open problem.

It also explains why accuracy metrics improved while strength fell: the network
gets better at predicting its own backups, which KL against exact V* at
D_1..D_8 does not measure once the labels past the frontier are self-referential.

### The halved-recipe confound, ruled out

h512 was built from six HALVED sweeps, so the erosion could in principle have
been an artefact of the weaker recipe (15k positions, 200 steps) fitting each
shell less completely rather than a property of iterating. One FULL-settings
sweep (30k/150k, 400 steps, seed 1901) on top of h512, with both checkpoints in
ONE tournament:

    Sweep-h512   50.3%  [49.9,50.7]   +3 ELO [-0,+6]
    Sweep-f512   50.0%  [49.6,50.4]   +1 ELO [-2,+5]     h2h: h512 beats f512 50.3%
    SP10-500k    49.7%  [49.3,50.1]    0

f512 finished 29996-29995 against SP10-500k -- dead even -- and lost to the
checkpoint it was built from. The full recipe extracted nothing the halved one
had missed. `logs/tournaments/f512_30k.json`.

The D_8 honest metric predicted this before the games ran: the full pass moved
D_8 by -0.00013, against -0.00373 for the FIRST sweep on the same line, ~30x
less. The line was simply converged.

**Erosion is a property of iterating, not of the recipe or the model width.**

### METHODOLOGICAL LESSON: never compare across tournaments

Two claims made and retracted the same evening, both from cross-tournament
arithmetic:

1. "+11 ELO on the mlp-512 line" -- actually ~+3. Computed by comparing RunB
   and h512 to SP10-500k in two SEPARATE tournaments. RunB matches up unusually
   badly against SP10-500k specifically (48.8% h2h vs 49.9% against the field),
   so anchoring to that one pairing inflated the apparent gap.
2. "The sweep has a fixed point at ~50.2%" -- an artifact of two 30k pairings
   landing on 50.27/50.28. At 100k games each the lines keep their relative
   order and simply shift up ~0.5pp.

Head-to-head against a FIXED reference is stable across tournaments (Sweep-v1
scored 50.28% twice). Differences INFERRED through a shared third party are
not. Put both checkpoints in one tournament.

### Scale check

SP10-200k at -7 ELO means 300k additional self-play steps bought ~7 ELO, so the
entire sweep program lives inside a band narrower than the tail of the original
training run. March-D155 last at -10 while holding the best endgame KL in the
field -- the standing proof that endgame accuracy is not strength.

## UPDATE: three more chained sweeps added nothing (2026-08-08)

`sweep_v2_chain.sh` ran three further full sweeps from sweep v1, each with a
new seed (fresh random sample of every horizon) and each re-seeding its labels
from the previous iteration's network. 148 shells each, ~23 min each.

    Sweep-v2s3    +3 ELO  [-0, +6]    h2h 50.35% vs SP10-500k
    Sweep-v1      +2 ELO  [-2, +5]    h2h 50.28% vs SP10-500k
    v2s3 vs v1 head-to-head: 50.2%  [49.6, 50.8] -- inside noise

**Three extra sweeps produced no MEASURABLE gain** -- which is not the same as
no gain, and the distinction matters. The head-to-head point estimate favours
v2s3 (50.2%); the CI merely includes 50. A 30k tournament resolves to +/-0.57pp
~ +/-4 ELO, and a 3-sweep block appears to move things by ~1 ELO, so the design
cannot see a per-block effect of that size at all. Meanwhile KL to perfect kept
falling: 20% of the gap closed by v1, 25% by v2s2.

The right way to test it is CUMULATIVE: the effect against SP10-500k grows with
each block while the noise stays fixed, so a real trend separates from the
baseline even when block-to-block steps do not. That is what the v3 chain and
its four-way ladder tournament are for.

Per-sweep held-out deltas also show the chain converged after the first sweep,
and that the residual movement is noise -- the SIGNS FLIP between iterations:

    sweep            D_1 delta  D_2 delta  D_8 delta
    v1 (seed 1701)   -0.00197   -0.00289   -0.00348
    v2s1 (seed 1702) +0.00032   +0.00026   -0.00090
    v2s2 (seed 1703) -0.00046   -0.00072   +0.00024

The chain also calibrated its own noise floor for free: because each sweep
re-draws the holdout, the SAME weights get scored twice. v2s1 finished D_8 at
0.02064 and v2s2 opened at 0.02092 on those identical weights, so **~0.0003 is
pure holdout-resampling noise** and the per-sweep deltas above are barely
above it.

Conclusion: per-block gains, if real, are ~1 ELO and below the resolution of a
single 30k tournament. Judge them cumulatively against SP10-500k over several
blocks, not block-to-block.

## KL, not MAE

MAE is the wrong functional -- linear in the error, so it scores a 0.01 miss
near p=0.5 the same as near p=0.99, when only the latter flips a decision.
KL(V* || p) has a true zero floor against exact targets (BCE's floor is H(y),
which moves with corpus composition). `endgame_shell_eval` now reports KL in
its table and keeps MAE in the JSON.

    network        mean KL over D_1..D_7    ELO
    SP10-500k             0.01350            0 (ref)
    Sweep v1              0.01080  (-20%)   +2
    Sweep v2s2            0.01010  (-25%)   +3
    March-D155            0.00847  (-37%)  -11

Careful with the march row: it is a CONFOUNDED comparison, not a refutation of
KL. It changed two things at once (better endgame, damaged midgame), so it
shows that wrecking the midgame costs 11 ELO -- not that endgame KL fails to
predict strength. The sweep is the clean case.

Rough ceiling estimate: v1 closed 20% of the KL gap for ~1-2 ELO, so closing
all of it scales to ~+5 ELO. The error bar scales too ([-10,+20]), so treat it
as an order of magnitude, not a number. Either way the endgame ceiling is
small, and the sweep has already taken a large fraction of it.

## Do NOT use endgame_midgame_calibration to settle this

It measures |V_net - V^pi| with each checkpoint rolling out under its OWN
policy, so every network is scored against a different target. Low error there
means self-consistent, not accurate: a network perfectly calibrated to its own
mediocre play scores zero, and a network genuinely moving toward V* should
score WORSE. It cannot separate attenuation from conversion failure. This was
queued and cancelled before it ran.

The measurement that needs no ground truth is **midgame policy disagreement**:
take positions at horizons 12..120, compute each network's greedy choice over
the same afterstates, count how often they differ. Near-zero disagreement means
the propagation never reached the midgame (attenuation). Substantial
disagreement with flat ELO means the changed decisions were not better
(conversion failure). Forward passes only, no rollouts. NOT YET BUILT.

## The propagation mechanism itself is working

This is the part worth keeping. Held-out exact MAE, positions excluded from the
buffer entirely (`sweep_report.json`):

    horizon   baseline    sweep      delta
    D_1       0.01032    0.00835    -0.00197
    D_4       0.02278    0.02001    -0.00277
    D_7       0.02634    0.02174    -0.00459
    D_8       0.02534    0.02186    -0.00348
    mean      0.02157    0.01843    -0.00314

**Read D_8 and nothing else as evidence about the backup.** With
`--exact-through 7`, horizons D_1..D_7 are TRAINED on their exact labels, so
their held-out MAE is ordinary supervised generalisation. D_8 is the only
horizon that has exact records to score against but is trained solely on
`1 - PreRollExpectimax` labels. It improved by 0.0035. That is direct evidence
the backed-up target teaches the truth — the mechanism the whole plan rests on.

(The tool now prints which held-out horizons are which, because this is easy to
conflate and I got it wrong once already.)

Per-shell accuracy ladder (`sweep_v1_shell_eval.json`) is monotone across the
sweep — no shell degrades the endgame as the sweep proceeds, structurally
unlike the march.

## The trap to remember

March-D155 has the **best endgame MAE of anything measured** (0.0149 mean over
D_1..D_7, vs the sweep's 0.0176 and the baseline's 0.0204) and is **-11 ELO**.
Endgame value accuracy is not strength. Keep the march in every tournament as
the control that enforces this.

That does not contradict "strength is dictated by expectimax over the value
function" — it means the error that matters is not where we are measuring. The
march's damage was midgame, where nothing held it and nothing measured it.

## Where the remaining error must live

The sweep improved accuracy at D_1..D_8 and held the rest of the curve, and got
+1 ELO. So the decisions that separate these networks are dominated by horizons
we have no ground truth for. Two candidates, untested:

1. **Midgame value error dominates.** `endgame_midgame_calibration` was built
   for exactly this and has not been run against the sweep. Do this first — it
   is cheap and it is the only instrument pointed at the region that killed the
   march.
2. **Labels below the frontier go stale.** Every D_k label was computed from V
   as it stood when the sweep reached shell k. By D_155 the D_9 labels are 146
   shells out of date. A second sweep over the same buffer would refresh them.
   Cheap to test: 23 minutes per sweep, and `--resume` makes it interruptible.

## Not yet addressed: outcome grounding

TD self-play targets are anchored in `terminal_for(my_player)` — a real played
result. The sweep's targets past D_7 never touch an actual outcome; they are
the network's own opinion passed through expectimax and fed back, 148 times.
That is textbook fitted-value-iteration drift.

The perspective semantics are NOT the problem (checked): self-play records the
chosen afterstate from the placer's perspective with target = P(placer wins),
and `1 - PreRollExpectimax` is the same quantity from the same perspective.
Play is greedy by default (`exploration_enabled = false`), so the policy
assumption matches too. The gap is grounding, not semantics.

Mixing genuine TD targets from fresh self-play into horizons past the frontier
would close it. Deferred deliberately, not forgotten.

## Tooling state

`endgame_sweep` is **resumable and verified**. `labels.bin` is written after
every shell (rename-last), the buffer is fingerprinted over pools/seed/caps/
shell-range/holdout so a mismatched resume is refused, batch RNG is seeded per
shell, and SIGINT/SIGTERM stop at a shell boundary. Verified by killing a run
mid-sweep and resuming: `labels.bin` and every checkpoint came out
**byte-identical** to an uninterrupted run.

`--exact-cap` (default 150k) exists because holding D_1..D_7 uncapped costs
20 GiB — 56% of the buffer — for horizons that uniform-by-horizon sampling
gives 4.5% of the gradient. Peak RSS 43 GiB uncapped vs 26 GiB capped, against
49 GiB available. `--exact-cap 0` restores take-everything.
