# Future work — where did the Group P Elo come from?

Written 2026-09-28, after the Group P models were confirmed, won both tournaments and went live
(`TOURNAMENTS_2026-09-28.md`, `reports/tournaments_2026-09/`). Open question: are the gains from the
new **features**, or from the **retraining recipe** that came with them?

## What was gained this week, by source

| Step | 1v1 | 2v2 |
|---|---|---|
| Checkpoint averaging of a noisy (lr 1e-4) plateau | +7 → +11 Elo vs Sweep-v1 | +17 → +21 vs soup5 |
| TD(λ) fix (old-network values no longer leak into targets) | a few Elo (single ckpts 50.6–50.8% vs 49.9–50.4%) | part of the above; not isolated |
| **Group P** (poison-risk inputs) + restart + soup | **+4** (100k h2h 50.58%; tournament +5 [−0, +10]) | **+14.5** (100k h2h 52.09%; tournament +16 [+12, +20]) |

## Evidence so far

**For "retraining + averaging alone had run out":**
- 1v1: restarting from the soup (cycle 1, 60k steps) lost to its parent, 49.67% (32k games); an EMA-acting
  run tied (50.08%); the raw long run was flat from 60k to 120k.
- 2v2: the pre-Group P run (`long_tdfix`) plateaued — newest window 220k–315k scored 49.84% (64k games)
  against 120k–220k.
- Group P started from those plateaus and gained.

**For "the features do something specific":** the targeted behaviour changed in both directions.
Poisoned Large Sum wipes: 2v2 0.301 → 0.124 per game, 1v1 0.065 → 0.033; and the new models poison
their opponents ~60% more often (offensive features in use).

**Against "the gain IS the blunder fix"** — tournament games (1,840 per pairing), split by poisoning:

| | share of games | new-model score |
|---|---|---|
| 2v2, all games | 100% | 53.1% ± 2.3 |
| 2v2, no poisoning on either side | 56% | 52.9% ± 3.1 |
| 2v2, only the old model poisoned | 33% | 55.1% ± 3.9 |
| 2v2, only the new model poisoned | 7% | 48.1% ± 8.4 |
| 1v1, all games | 100% | 52.6% ± 2.3 |
| 1v1, no poisoning on either side | 88% | 52.8% ± 2.4 |

The edge is as large in games without any poisoning. Caveat: this conditions on a post-treatment
outcome (a model that avoids exposure plays differently everywhere), but a pure blunder fix would show
a clearly smaller edge there.

## Hypotheses

1. **The features help general play.** Group P also encodes, per player × column, the Large Sum's value
   (points × coefficient) and each player's distance to the SS cell under the fill order — useful state
   the network previously had to infer.
2. **The retraining recipe did it.** The Group P runs also had: fresh Adam, a new pool of near-equal
   opponents (3 soups), and another soup. The 1v1 counter-evidence (cycle 1) was only 60k steps; 2v2
   has no control at all.
3. **Spill-over.** Safer Large Sum play changes decisions throughout the game.

## Proposed experiments

1. **Control run (decisive, ~10 h GPU).** Repeat the 2v2 Group P run exactly — start `soup_120_315`,
   fresh Adam lr 1e-4, pool = `soup_120_315`/`soup_120_220`/`soup_20_315`, TD fix, 5k checkpoints —
   but with **tensor V1 (2126 inputs, no Group G/P)**. Train 90k steps, soup 30k–90k, screen vs
   `soup_120_315` on seed block 11100000000 (16k games) and compare with `gp_30_90` (51.18%, same seeds).
   ≈ 51% → the recipe explains the gain; ≈ 50% → the features do.
2. **Second control (only if 1 is inconclusive).** Same with tensor V2 (Group G incl. the 2v2 G0 fixes,
   no Group P) to separate G from P.
3. **Reliance check (minutes).** Zero the Group P inputs of `gp_90_210` and play it against itself and
   `soup_120_315`. Shows how much the network uses them (off-distribution, so not causal).
4. **If the recipe is the driver:** make "restart from soup + new near-equal pool + soup" a loop and test
   whether it compounds (1v1 cycle 1 said no at 60k steps; retest at ~150k steps and with a pool change).

## Pointers

- Runs: `checkpoints/exploration_2v2/{long_tdfix,groupp}`, `checkpoints/exploration_1v1/{long_v4,poison_1v1}`;
  configs `config/exploration_2v2/{long_tdfix,groupp}.yaml`, `config/exploration/poison_1v1.yaml`.
- Evaluation: `tools/eval_2v2.py`, `tools/eval_1v1p.py` (paired, turn-coupled; report wipes split into
  poisoned / self-inflicted); tournaments `tools/tournament_paired.cc` + `tools/tournament_paired_report.py`.
- Memory notes: `project_group_p_2026-09`, `project_long_v4_league_2026-09`, `project_td_opponent_leak`.
