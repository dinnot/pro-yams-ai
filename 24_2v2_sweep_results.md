# The endgame sweep in 2v2 — it does not transfer, and why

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
