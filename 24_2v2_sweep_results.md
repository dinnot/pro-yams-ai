# 2v2 endgame sweep — EVERY RESULT IN THIS DOCUMENT IS RETRACTED

> **FINAL RETRACTION (2026-08-09, second review).** Do not cite any number in
> this document. Not the -115, not the -262, not the depth curve, not the step
> curve, not the "propagation teaches 4.6x more", not the backup-quality
> figures. All of them were measured on corpora that record games the network
> never played.
>
> **The cause: a pooled-inference row-stride bug in endgame_gen_2v2.**
> Afterstate rows are written at Yams2v2::kTensorSize (2174) but the tool built
> its Torch view as {count, cfg.input_size} (2126), reading a contiguous block.
> Row 0 of each batch is correct; row n is offset by 48*n floats. Measured on
> real pooled batches: **12,431 of 12,432 rows differ** from per-row evaluation.
>
> So every game in every 2v2 corpus was played by a network reading corrupted
> inputs for all but the first afterstate of each batch. The trajectories, the
> positions sampled from them, and every tournament run against them describe a
> pipeline that does not exist.
>
> Why nothing caught it: row 0 is always right, so single-row checks pass; and
> the tensor-equivalence test compares ENCODINGS, not batched inference, so it
> passed too. The 1v1 generator always did this correctly (view at kTensorSize,
> then slice); the 2v2 tool grew its own copy of that function.
>
> **This supersedes the earlier correction below**, which attributed the
> invalidity to missing counterfactual siblings. That was a real and separate
> fault, also fixed — but it is not why these numbers are void. Both faults were
> present; the stride bug alone is sufficient to void everything.
>
> Fixed in 7fced69 and ac3fb31: 1v1 and 2v2 now share
> `endgame_tool::pooled_forward`, covered by an automated CTest suite that also
> self-checks it still detects the original construction. Corpus magic bumped to
> v3; v1 and v2 files are rejected with explanatory errors. All affected corpora
> quarantined under artifacts/endgame_2v2/QUARANTINE/.
>
> **What survives:** the tooling and its correctness probes (tensor equivalence,
> V* team algebra, backup identity, pooled inference), and the reasoning about
> what an experiment needs — sibling coverage, game-level holdout, decision
> diversity, fixed step budgets. Every empirical conclusion has to be re-earned
> on a v3 corpus.


> **CORRECTION (2026-08-09, after review).** The conclusions below are WRONG.
> The 2v2 corpus was built differently from the 1v1 one in a way that
> invalidates the comparison, and the "structurally closed" verdict and its
> K~16 argument do not follow.
>
> **The fault: no counterfactual action coverage.** endgame_gen_2v2 records
> only the afterstate the baseline actually selected (one per turn) and
> exact-solves only that. The 1v1 generator emits the live root plus EVERY
> immediate sibling with an exact value, via evaluate_live_pre_roll. Merged 1v1
> pools hold 436,500 on-policy roots against 5,063,449 counterfactual siblings
> — about 92% of its exact decision data is counterfactual. The 2v2 file holds
> 160,000 chosen states and ZERO siblings.
>
> The sweep's own counterfactual top-up would have partly covered this, but it
> is gated on `candidates[h] >= positions_per_horizon * 2`, and 20,000
> candidates against ppd=10,000 hits that boundary exactly — so it was skipped
> at every horizon. The 1v1 run had ~27,675 candidates against a 60,000
> threshold, so its deeper shells did get counterfactual children.
>
> Fraction of each live action set that the single chosen state represents:
> exact tail 14-17%, D_20 7.5%, D_40 4.4%, D_120 1.4%, D_310 0.29%.
>
> **Why that produces exactly the observed contradiction.** The network picks
> moves by RANKING all candidate afterstates, but training and retention
> constrained only the action the old policy chose. MAE on that narrow slice
> improves while the rejected alternatives — which decide rankings — drift
> freely. As the policy shifts it visits precisely the unprotected states. More
> swept shells means more global updates and worse covariate shift, which
> reproduces the "depth curve" without propagation being the cause.
>
> This was already known and written down: 21_endgame_plan_of_record.md says
> expectimax needs the rejected placements, and doc 22 calls the counterfactual
> children "the structurally important half". I did not carry it into the 2v2
> generator.
>
> **Secondary error:** the "Supervised, NO backup" row is mislabelled. That run
> used `--backup-to 8`, which backs D_8 up once (mean move ~0.079). The tool
> could not express a genuinely backup-free run, so that row does not show
> exact labels alone are harmful.
>
> **Still valid:** the three correctness probes (3,798 tensor comparisons, 48
> team-algebra checks, 50 backup-identity checks) all pass, so the
> perspective/team/backup implementation is sound. The tournament numbers are
> real *for this chosen-state-only pipeline*. What does not follow is any claim
> about the method, the variant, or anchor coverage.
>
> **A corrected experiment must:** emit complete exact sibling groups through
> D_7; deliberately mix counterfactual children into every deeper retention
> shell; split validation by game/root; and re-run a small supervised/D_20 gate
> before another full sweep.


Written 2026-08-09 overnight. Reads cold. Assumes only that you know the 1v1
result: one sweep of exact-endgame propagation was worth ~+3.5 ELO and further
sweeps gave it back (doc 23).

## Headline

**The same method costs over 100 ELO in 2v2, while making the endgame
measurably more accurate.** The damage scales with how far the backup
propagates, and the accuracy benefit saturates within the first ~30 shells, so
the deep shells are pure cost.

    run                              ELO vs SP3-450k
    Sweep v1   (backup to D_311)      -115  [-120,-110]
    Sweep v2   (two full sweeps)      -168  [-173,-162]

## The depth curve — the real result

All with a FULL 311-horizon buffer; only the backup range varies. 20k games
per tournament against the 450k self-play baseline.

    configuration                       ELO            significant
    Supervised (exact labels, NO backup)  -7  [-12, -2]   yes
    backup to D_20                        -4  [ -9, +1]   no - parity
    backup to D_40                       -20  [-24,-14]   yes
    backup to D_100                      -24  [-29,-19]   yes
    backup to D_120                      -41  [-46,-36]   yes
    backup to D_311                     -115  [-120,-110] yes
    two full sweeps                     -168  [-173,-162] yes

A clean dose-response: harm grows monotonically with how far the backup
propagates. There is NO depth at which propagation helps in 2v2 — the best
case is doing almost none of it.

**And the supervised row closes the remaining door.** With ZERO propagation —
exact V* at D_1..D_7, the baseline's own values everywhere else as retention,
20k training steps — endgame MAE roughly halves (D_8 0.1096 -> 0.0814) and the
network still loses 7 ELO. So it is not only propagation that fails to convert:
the exact endgame labels themselves buy nothing in 2v2.

This separates the two ingredients cleanly. The exact labels are fine: endgame
accuracy improves 34-41% whether the backup reaches D_40 or D_311. It is the
PROPAGATION that costs strength, at a measurable price per shell.

Accuracy moved the other way, hard. Held-out MAE against exact V*:

    sweep            mean            D_8 (honest test)
    v1        0.0736 -> 0.0339 (-54%)   0.1106 -> 0.0727 (-34%)
    v2        (cumulative)               0.0792 -> 0.0397 (-50%)
    D_40 only 0.0742 -> 0.0359 (-52%)   0.1163 -> 0.0691 (-41%)

**33 shells of backup capture the whole accuracy gain that 304 shells do** —
D_8 actually ends up BETTER with the shallow sweep. Everything past ~D_40 adds
no accuracy and destroys ~95 ELO.

## Why 2v2 fails where 1v1 succeeded

Two structural differences, both pushing the wrong way:

                        1v1 sweep   1v1 march   2v2 sweep
    unanchored shells       148         148        304
    anchor : game ratio    1:21        1:21       1:43
    backup move size      0.015       0.015       0.09
    ELO                   +3.5         -11       -115

The 2v2 board is 312 cells, so the same K=8 exact anchor covers proportionally
HALF the game. And the 2v2 network starts much further from backup-consistency
(moves 0.09 vs 0.015), so each pass rewrites far more of it from
self-referential targets. This is the 1v1 march's failure mode with both
factors amplified.

The user's premise was right on the accuracy axis — the 2v2 net's endgame error
was 4.4x larger than 1v1's (D_8 0.111 vs 0.025) and the sweep cut a third of it
on the first pass. It simply does not convert.

## What was built

- `src/endgame/exact_solver.cc` — teams, not seats. Three 1v1 assumptions, all
  answered by `are_teammates`; since `Yams1v1::are_teammates(p,q)` is `(p==q)`,
  1v1 is provably unchanged and its tests still pass.
- `src/endgame/decided_bound.cc` — decidedness pruning generalised to teams,
  same substitution. VALIDATED against unpruned brute force: 336 exact targets,
  zero differences. Worth 10.6x fewer nodes at depth 6, ~15x at depth 8.
- `src/tools/endgame_gen_2v2.cc` + `endgame_position_file_2v2.h` — 2v2 position
  generator writing a POD file rather than the corpus schema (CorpusRecord
  embeds a Yams1v1 board; templating its serialiser risked silent label
  corruption).
- `src/tools/endgame_sweep_2v2.cc` — derived from the 1v1 sweep so the
  buffer/backup/labels/resume logic carries over; only the front end differs.
- `--backup-to` — bounds the SWEPT range without shrinking the buffer.

## Two mistakes worth not repeating

**`--shell-to` bounds the buffer, not just the sweep.** A "partial sweep to
D_40" therefore trained only on positions with <=40 cells left, and the network
forgot the rest of the game: -186 ELO, worse than the full sweep, pointing the
diagnosis in exactly the wrong direction. `--backup-to` now separates the two,
and the corrected run scored -20. Read what a flag bounds before building an
experiment on it.

**`pgrep -x` silently matches nothing for names longer than 15 characters** —
the kernel truncates `comm`. `endgame_sweep_2v2` is 17, so a pipeline wait loop
fell straight through and aborted, and the stage monitor never saw the sweep at
all. The mirror of the `pgrep -f` self-match problem: `-f` matches too much,
`-x` too little. Use `-x` for short names and bracket-trick `-f` for long ones.

## Two follow-up curves, and one refuted hypothesis

Both use `--backup-to` (full buffer, only the swept range varies) or
`--exact-through` (only the anchor size varies). Same pools, seed, settings and
network throughout each curve.

**1v1 depth curve — propagation HELPS here, the opposite sign to 2v2:**

    backup reaches   1v1 h2h    2v2 h2h
    D_20             50.01%     49.45%
    D_40             50.20%     47.18%
    D_80 / D_120     50.24%     44.16%
    full             50.28%     27.57%

Four ordered points each, rising in 1v1 and falling steeply in 2v2. The 1v1
steps are individually inside +/-0.57pp, but four landing in exact order is a
pattern (p ~ 0.04). So propagation is not intrinsically harmful — it is
beneficial in 1v1 and harmful in 2v2.

**1v1 coverage curve — the gain scales with how much game the anchor covers:**

    1v1 anchor    coverage    h2h       ELO
    D_1..D_4        2.6%     49.94%    -0  [-4,+3]
    D_1..D_6        3.8%     50.23%    +2  [-2,+6]
    D_1..D_7        4.5%     50.28%    +3  [+0,+6]

Halving the anchor removes the entire gain. Coverage governs the MAGNITUDE of
the benefit.

**But it does not explain 2v2.** The K=4 run was designed to reproduce 2v2's
exact ratio (4/156 = 2.56% = 8/312) inside 1v1, holding everything else fixed.
The prediction was that it would go negative. It did not — it scored -0, while
2v2 at the same coverage scores -115. So coverage is NECESSARY to explain the
1v1 gradient and INSUFFICIENT to explain the 2v2 collapse.

What remains as a candidate is total rewrite magnitude rather than coverage:
2v2 sweeps 304 shells to 1v1's 148, with per-shell corrections 6x larger
(moves 0.09 vs 0.015) — roughly 12x more of the network overwritten by
backed-up labels. That is consistent with the 2v2 depth curve, but it is
untested, and consistency is exactly the standard that just failed for
coverage. Treat it as a hypothesis, not a finding.


## Round 2 (2026-08-09): corpus fixed, and a NEW confound of my own making

The corpus fault above was fixed: complete sibling groups (6.5/root), explicit
counterfactual mixing at 0.532, game-level holdout, v1 files rejected. Results
on the corrected corpus, 12,000 games:

    arm                          D_8 held-out   ELO vs SP3-450k
    gate nobackup  (D_20,  5.2k steps)  -14.4%   -3  [ -8, +2]
    gate backup    (D_20,  5.2k steps)  -37.8%   -4  [ -9, +1]
    full nobackup  (D_311, 121.6k)       -7.2%   -6  [-11, -1] *
    full backup    (D_311, 121.6k)      -33.2%  -262 [-268,-256] *

**Propagation demonstrably teaches real information**: at matched gradient
budget and identical buffer, backups improve the honest-test horizon 4.6x more
than the control (-33.2% vs -7.2%), measured against exact values from held-out
GAMES. That part is solid and reproduces at both scales.

**But the -262 vs the broken corpus's -115 is NOT a valid comparison.** I cut
games 20,000 -> 12,000 in the same change that fixed the corpus, reasoning that
12,000 "oversupplies the sampler" -- which counted POSITIONS and ignored
DECISIONS, the exact error already corrected once that day:

    corpus        games  train  distinct games per batch
    broken (v1)   20000  16000   6411  (40.1% of corpus)
    corrected(v2) 12000   9600   5510  (57.4% of corpus)

So diversity moved the wrong way at the same time as the fix, and sibling groups
add correlated positions from those same trajectories: more records, fewer
independent games. Do not attribute -262 to the corpus design.

### Why diversity is the binding constraint

A game contributes one position at EVERY horizon, and those share the whole
early board -- a D_50 snapshot is the D_100 snapshot plus 50 placements. So
positions drastically overstate independent data:

                          1v1        2v2 (12k games)
    distinct decisions     64,000     9,600
    siblings per decision  ~21 (D_6)  ~6.5
    pool at the anchor     1,212,680  ~78,000
    selected per sweep     150,000    40,000
    fraction of pool taken  12%        51%
    draws per decision      49         334
    batch covers            12%        57% of all games
    correlated snapshots
      per game in buffer    86         346

1v1 sampled a DIFFERENT 12% of a large pool each sweep; 2v2 takes half of
everything, so consecutive batches are near-duplicates. That is the mechanism
behind the measured overfitting: at 121,600 steps the anchors reach -52% while
generalisation to D_8 FALLS to -7.2%, against -14.4% at 5,200 steps.

### The run in flight

80,000 games -> 64,000 training games -> 12% batch coverage, matching 1v1
exactly. --max-games carves the same corpus into a 20,000-game arm, giving the
like-for-like counterpart to the broken -115 that I destroyed by changing two
variables at once. Arms: v2@20k, v2@80k, v2@80k --no-backup.

## Where this leaves the programme

The 1v1 conclusion stands and is now better explained. There, one sweep helped
(+3.5) and more decayed; here the same shape appears but starts negative,
because the anchor covers half as much game against errors 4x larger. The
common factor is that backed-up labels past the anchor's reach are
self-referential, and their harm grows with the number of shells they cover.

That makes outcome grounding — mixing real played results into the horizons
past the exact frontier — the load-bearing open problem for 1v1.

**For 2v2 the door is structurally closed, and it is worth being precise about
why.** 1v1's K=8 anchor covers 8/156 = 5.1% of the game. Matching that fraction
in 312 cells needs K≈16. Exact solving costs ~7.5x per additional ply, so K=16
is on the order of 1e7 times the compute of K=8 — and K=9 alone measured at
5.2h for 20k games. A proportionally comparable anchor is not reachable in 2v2
on any plausible hardware.

So do not retry this on 2v2 with more compute, a bigger buffer, or more sweeps.
The binding constraint is the ratio of exactly-solvable tail to game length, and
2v2 is twice as long with the same reachable depth. Improving the 2v2 bot needs
a different idea entirely — the endgame is simply too small a fraction of it.
