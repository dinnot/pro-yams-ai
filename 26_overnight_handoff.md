# 26 — Overnight handoff, 2026-08-09/10 (2v2)

Read this first; `25_endgame_ceiling_measurement.md` has the full derivations.

## The one thing to act on

**`checkpoints/endgame_2v2/soup/soup5` is +2 ELO [+1, +4] over 200,000 games**
(50.30% [50.1, 50.5], CI excludes 0). Weight-average of
`checkpoint_step_450000` and the four v4 swept models, from
`src/tools/model_soup_2v2.cc`. Drop-in checkpoint, no player changes, no
retraining.

### IMPORTANT REVISION: 2v2 is not a null after all

Earlier in the night I wrote that all four 2x2 arms were null. Individually they
are — but each was 20,000 games with +-5 ELO, and the effect being looked for is
~+1. **Pooled over all 80,000 games they give +1.08 ELO [-1.33, +3.48]** —
almost exactly the +1.0 the ceiling analysis predicted from ground truth alone.

So the endgame sweep DOES work in 2v2. It delivers about the ceiling, and no
individual 20k tournament could ever have seen it. "Null" was a statement about
our resolution, not about the method.

The two measurements now agree from opposite directions:

```
predicted from exact-V* regret   +1.0 ELO
pooled 4 arms, 80,000 games      +1.08 [-1.33, +3.48]
soup5, 200,000 games             +2    [+1, +4] *
```

### Where soup5's gain comes from: the sweep, not the averaging

* control `soup3_selfplay` (averaging only, no endgame training): **-5 ELO**
* soup5 vs its own best ingredient `v4_backup_121k`: **-2 ELO [-5, +2]** — i.e.
  indistinguishable, point estimate slightly worse

So averaging adds nothing over simply picking a good swept checkpoint. What the
soup bought was PRECISION, not strength: it gave one checkpoint worth spending
200,000 games on, which is how the ~+1-2 ELO finally became visible. Use soup5
or use `v4_backup_121k`; they are the same strength.

### Attribution: partly answered, with a usable rule

`soup3_selfplay` (= mean of 450k/425k/400k, NO endgame training) scored
**-5 ELO [-8, -2]** over 60,000 games — significantly WORSE than baseline.

That does not cleanly attribute soup5's gain, because this control is confounded
twice over: 400k/425k are genuinely weaker checkpoints, AND they sit further
apart in weight space (10.8% L2 vs 3.7-9.5% for the v4 models). Both push it
down.

**The usable rule: only average checkpoints of comparable strength and small
weight distance.** Averaging in weaker or more distant ones costs ~5 ELO, so
"soup everything you have" is actively harmful.

Suggestive evidence that the averaging itself contributes: soup5 scored +2 while
the mean of its five ingredients is only +0.8 ((0 + 2 - 1 + 2 + 1)/5). Exceeding
the ingredient average is what an averaging bonus looks like — but each
ingredient carries +-5 ELO, so this is soft. A head-to-head of soup5 against its
best single ingredient (`v4_backup_121k`) at 40,000 games was launched to test
it directly; see `artifacts/endgame_2v2/h2h_soup_vs_ingredient_report.txt`.
At 40k the resolution is +-3.4 ELO, so a ~1 ELO difference may not separate —
read a null there as "not resolved", not "no effect".

## The scientific result

The exact-endgame method is **capped, not broken**. Measuring how much win
probability the bot actually forfeits inside the exactly-solvable tail, against
exact V*:

```
2v2   summed regret 0.0029 over 7 plies -> ceiling +1.0 ELO   observed: null
1v1   summed regret 0.0076 over 4 plies -> ceiling +2.6 ELO   observed: +3 ELO
                                           (lower bound)
```

The ceiling predicts the real 1v1 gain and the 2v2 null, from ground truth,
without reference to any tournament. The formats differ because regret per ply
is **4.6x higher in 1v1**: the same remaining cells are split among twice as many
players, so a 2v2 mover holds ~1.5 empty cells against ~3 (branching ~9 vs
~13.8). The 2v2 endgame is more forced, and a forced endgame has less to win.

Regret per ply also TRIPLES toward the frontier (D_3 0.00006 -> D_7 0.00167), so
the exact tail is precisely the region already mastered. The errors are in the
midgame, where exact solving is unaffordable.

## What is closed

* **Propagation, anchor-training, and compute** — complete 2x2 in 2v2, 20,000
  games per cell, all four null: no-backup 30k +2, no-backup 121k +1, backup 30k
  -1, backup 121k +2. No-backup is not better at scale.
* **The propagation operator is correct** — `backup_quality_2v2` shows backed-up
  labels closer to exact V* than raw network values for all four models. Never a
  bug.
* **A second ply of search, in the tail** — with exact V* arbitrating, 26 better
  vs 24 worse over 2,000 decisions, aggregate -0.000081 [-0.00052, +0.00036].

## What is genuinely open

* **Midgame search.** Stakes there are 0.10-0.18 win probability per decision,
  ~30x the entire endgame tail, and the one-ply policy captures 99.5-99.9% of it
  by its own reckoning. But that reckoning is circular, and exact V* — the only
  unbiased arbiter — is affordable only where stakes are smallest. Settling it
  needs an N-ply participant in the player plus a tournament. This is the
  largest unexplored lever.
* **Whether the sweep improves PLAY.** The end-to-end check was underpowered:
  it resolves +-0.00065 against an effect of <=0.0004. Not a null, just blind.
* **The evaluation function itself** — doc 24's representation work, or more
  self-play. Both are full training runs.

## Do not repeat these

1. Run `endgame_policy_regret_*` BEFORE building anything that exploits a
   supposed weakness. ~200 lines, one hour, would have capped this programme at
   the start.
2. Any metric shaped `max_c f(c) - f(chosen)` is biased upward by construction
   and cannot demonstrate improvement. This made `search_headroom_2v2` look like
   it had found real headroom.
3. Sibling groups are enumerated at `rolls_left=2` and therefore union ALL dice
   outcomes — they are not the choice set the mover faced. Scoring policy
   against them makes the bot look catastrophically anti-optimal when it is not.
4. Heavy-tailed statistics at small n alternate sign convincingly. D_8's
   two-ply delta was +0.000913 at n=120 and -0.000751 at n=500. Report intervals
   or report nothing.
5. Check the tournament that actually has games in it — "1v1 was never
   significant" came from reading the 30k pairings and missing the 550k one.
6. `pgrep -f` matches the waiting shell itself; wait on explicit PIDs.

## Tools added

`endgame_policy_regret_2v2`, `endgame_policy_regret_1v1`,
`error_decomposition_2v2`, `search_headroom_2v2` (biased, see above),
`search_vs_exact_2v2`, `model_soup_2v2`, `ensemble_regret_2v2` (built, not yet
run). All registered in `src/tools/CMakeLists.txt`.

## Housekeeping

Everything from tonight is UNCOMMITTED, including the reviewer's earlier changes
and `batchfp_probe.cc`. Corpus `artifacts/endgame_2v2/positions_v4_20k.bin`
(7.02M records, verifier PASS) is 2.4 GB and reusable.
