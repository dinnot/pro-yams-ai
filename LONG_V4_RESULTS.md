# 1v1 optimization run — 23–24 September 2026

**Result: first confirmed improvement over Sweep-v1 — about +11 ELO.**

Winner: `checkpoints/exploration_1v1/long_v4_soups/tdfix_250_400`
(weight average of 31 checkpoints, steps 250k–400k, of the TD-fix long run). V4 tensor, 3×384 MLP.
Nothing was deployed; live serving weights and ports 8090/8091 were not touched.

| Test (fresh seeds, never used before) | Games | Score | 99% interval |
|---|---:|---:|---|
| vs Sweep-v1 (paired, turn-coupled evaluator) | 100,000 | **51.611%** | [51.29, 51.93] |
| vs earlier plateau soup (+7 ELO, below) | 32,768 | 50.368% | [49.82, 50.92] |
| vs SP10-500k (field check) | 32,768 | 52.565% | [52.00, 53.13] |

The earlier plateau soup (`long_v4_soups/plateau_60_120`, pre-fix) was also confirmed:
51.035% [50.71, 51.35] on 100k paired games, and 51.15% [50.43, 51.86] on 32k games with the
original independent-game evaluator (`policy_match_1v1`), so the paired evaluator agrees with the old one.

## What was tried, in order

All screens: 16,384 paired games vs Sweep-v1 on seed block 5300000000 (±0.6pp at 95%). That block was
reused across candidates, so every winner was re-tested on fresh seeds.

| # | Idea | Outcome |
|---|---|---|
| A | Long V4 run: continue the V4 model (dp_duel 10k) at lr 1e-4 instead of 1e-5, 120k updates | Dip to ~49.4%, back to parity (50.1–50.4%) by 60k, flat. **No gain from length/LR alone.** |
| B | League: 50% of games vs SP2/4/6/8, SP10 ×2, Sweep-v1; opponent redrawn every 100 updates | **46.8%** at 20k and 40k — stopped. Values learn win-prob against the training opponent mix; weak opponents teach risky play. |
| C | TD(λ) fix (below) on the long run, from 120k | Single checkpoints 50.5–50.8% vs 49.9–50.4% before (suggestive, not significant alone). |
| D | Weight soups of plateau windows | **The gain.** Pre-fix 60k–120k: 51.59% screen → 51.04% confirmed. Fix 250k–400k: 51.99% screen → **51.61% confirmed**. Wider windows score higher (17 ckpts 51.3%, 31–56 ckpts ~52.0%). |
| E | Iterated averaging (restart from soup, train 60k, soup again) | **Does not compound.** Raw ckpts stay ~50.3–50.6%; cycle-1 soup lost 49.67% head-to-head to its parent. |
| F | EMA acting network (`ema_decay` 0.99998: self-play/targets from the running average) | EMA snapshot 52.12% screen, but **50.08% head-to-head** vs the winner. Same strength as post-hoc soups, no better. |

Conclusion: the soup gain is a one-off removal of SGD noise at a noisy (1e-4) learning rate.
Training on stronger (averaged) self-play data did not move the plateau.

## Code changes (uncommitted, on `explore/midgame-policy-improvement`)

- **TD(λ) opponent-value leak fixed** — `src/self_play/training_data.cc`. In past-opponent games the
  recursion bootstrapped through the old network's values at the opponent's steps (~half of the
  bootstrap mass in 1v1, all of it in 2v2 for TD(0)). Now it bootstraps from the next *kept* step;
  identical targets in pure self-play. Test: `TrajectoryTest.TDLambda_ExcludedSeatValuesDoNotLeakIntoTargets`.
  Affects every earlier historical-opponent run in both formats.
- `opponent_pool_dir`, `opponent_refresh_interval` (training config) — opt-in fixed league.
- `ema_decay` (training config) + `ModelTrainer::update_ema / clone_ema_for_inference / save_ema_checkpoint`;
  EMA snapshots go to `<checkpoint_dir>/ema/`. Test: `TrainerTest.EmaTracksWeightsAndClonesWithoutTouchingLiveModel`.
- `PRO_YAMS_RESUME_LR` env var in `src/main.cpp` — override the optimizer LR on `--resume`.
- `model_soup_1v1 --step N --temperature T` — write resume metadata into a soup.
  **Trap:** the soup tool also writes a *fresh* `.optimizer` (default lr 1e-3). When staging a resume
  folder, run the soup tool first and copy the real `.optimizer` in afterwards (this bit the first EMA launch;
  that run was discarded, logs in `logs/exploration_1v1/ema1_invalid_lr1e-3`).
- `tools/eval_long_v4.py` — paired, turn-coupled match vs Sweep-v1 or any baseline; refuses seed reuse.
- Build: `build-long-v4/` (current tree, `PRO_YAMS_DP_DUEL_EXPERIMENT=ON`, tests ON); paired evaluator
  rebuilt there as `build-long-v4/src/tools/policy_match_paired_1v1`.
- Tests passing: trajectory 13, self-play 49, trainer 19, config 16.

## Artifacts

- Runs: `checkpoints/exploration_1v1/{long_v4, league_v4, cycle1, ema1}`, pool `league_v4_pool`, soups `long_v4_soups/`.
- Every evaluation: `logs/exploration_1v1/long_v4/eval_*.summary.json` (+ raw report, games CSV, log).
- Configs: `config/exploration/{long_v4, league_v4, cycle1, ema1}.yaml`.

## Recipe for 2v2 (next)

Start from soup5, constant noisy LR, TD fix on (it matters more in 2v2), checkpoints every 5k steps,
then soup a wide plateau window (≥30 checkpoints). Do NOT soup coarse (25k) checkpoints from a run with
LR back-off — `soup3_selfplay` lost 5 ELO that way. Keep past-opponent pools to near-equal-strength models.
Needs a scripted 2v2 match tool first (with a check that the pooled-inference stride fix holds).
