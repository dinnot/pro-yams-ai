# 22 — Propagation: what happened, what it taught, what to run next

**Written:** 2026-08-07, end of session
**Read first.** This supersedes doc 21 §3 and §4 wherever they disagree. Doc 21 remains the
plan of record for measurement discipline (§5) and for the corrections list (§6).
**Nothing is running.** The overnight K=8 generation completed — see §9.

---

## 1. One-paragraph status

Phase 1 (exact supervision on `D_1..D_6`) is finished and **lands exactly at parity**: ELO +0,
CI [−3, +3] over 30,000 games. Phase 2 (propagating outward shell by shell, `endgame_propagate`)
is finished and **lost 14 ELO**, CI [−20, −9]. The diagnosis is specific and is not "propagation
doesn't work": the tool's batches were ~65% the current shell, so horizons it was not currently
training drifted unchecked. Measured afterwards, the marched net has the *best endgame accuracy
of any checkpoint we have built* while playing worse — the damage is entirely in the midgame.
A replacement tool, `endgame_sweep`, fixes that structurally and is built, smoke-tested and
committed but **has not been run**. That run is the next action (§6).

---

## 2. The numbers

### 2.1 Strength (30,000 games/matchup, binomial error bars)

```text
Bot                        W-L-D   Win%          95% CI   ELO vs SP10-500k
Phase1-D1D6        30404-29587-9  50.7%     [50.3,51.1]    +0  [ -3, +3]
SP10-500k         30383-29607-10  50.6%     [50.2,51.0]     —
March-D155         29199-30792-9  48.7%     [48.3,49.1]   -14  [-20, -9] *
```

### 2.2 The march's strength by depth (135,000 games, 10-bot pooled Bradley-Terry)

```text
March-D7     -3  [ -8, +2]      March-D87    -8  [-14, -3] *
March-D27   -27  [-32,-21] *    March-D107  -11  [-16, -6] *
March-D47   -21  [-27,-16] *    March-D127  -12  [-17, -6] *
March-D67   -15  [-20,-10] *    March-D147  -13  [-19, -7] *
                                March-D155  -14  [-20, -9] *
```

A **V shape**: one backup shell is harmless, shells 8–27 do the damage, 28–87 recover two
thirds of it, 88–155 erode ~6 back. The worst point coincides with where the backup was
largest (`backup_move` 0.0098 → 0.0053 across those shells).

### 2.3 Endgame accuracy, MAE vs exact `V*`, same 20k positions per shell

```text
                    D_1      D_2      D_3      D_4      D_5      D_6      D_7     mean
SP10-500k       0.00996  0.01642  0.01947  0.02238  0.02360  0.02506  0.02571  0.02037
Phase1          0.00691  0.01207  0.01479  0.01787  0.01907  0.02095  0.02146  0.01616
March-D27       0.00804  0.01316  0.01620  0.01899  0.01997  0.02147  0.02181  0.01709
March-D87       0.00712  0.01133  0.01433  0.01694  0.01833  0.01962  0.02060  0.01547
March-D155      0.00717  0.01126  0.01363  0.01590  0.01744  0.01849  0.02041  0.01490
```

**`March-D155` has the best endgame accuracy we have ever produced and is 14 ELO worse than
the baseline.** It improved because retention fed exact `D_1..D_7` records into ~5% of every
batch for 149 shells — an accidental continuation of phase 1. The midgame is where the ELO went,
and we have no measurement there at all.

---

## 3. What this actually taught

**3.1 The backup operator is sound.** At `D_7`, against exact truth on 64,000 positions:
`direct` MAE 0.02201 / KL 0.00970 versus `backed-up` 0.01848 / 0.00710 — **16% and 27% better**.
One ply of expectimax over `V_6` genuinely manufactures accuracy. Whatever went wrong, it is not
that backups are uninformative.

**3.2 The failure is batch composition, not fitted value iteration.** Training shell k while
nothing in the batch represents the other 148 horizons lets the network drift everywhere it is
not currently looking. That is the whole finding, and it is fixable by construction.

**3.3 "Value accuracy and strength moved in opposite directions" is a false statement** and it
was made in this session. Play is `argmax` of expectimax over V, so strength is *entirely*
determined by V. What actually happened is that V was measured on 7 shells out of 156 — 4.5% of
a game — and a conclusion was drawn about V as a whole. A second, smaller error in the same
claim: even within a shell, MAE is the wrong functional, because the solver compares ~20 sibling
afterstates and takes an argmax, so what matters is their *ordering*.

**3.4 We were blind outside the exact frontier — now instrumented.** The only signal past `D_7`
was `backup_move_from_student`, which measures how much the backup *changes* the value, not
whether it *corrects* it. 149 shells ran on a statistic that cannot tell those apart.
`endgame_midgame_calibration` now measures it: fixed positions at chosen horizons, X rollouts
each with the checkpoint's own policy, debiased. **It measures `V^π` calibration, not accuracy
against `V*`** — a network can be perfectly self-consistent and weak — so report it as
calibration and never as error.

One detail that would silently corrupt the measurement: **MAE is unusable against rollout
targets.** Its bias is `~sqrt(2p(1-p)/(πX))` ≈ 0.008 at X=2500, comparable to the errors being
measured, with no clean correction. BCE is unbiased (linear in the target); KL is biased by
exactly `1/(2X)` and MSE by `p(1-p)/X`, both subtracted. The tool reports debiased RMSE and KL
and deliberately does not print MAE.

**3.5 Self-play TD has already made the network a near fixed point of the backup.** TD's
objective *is* `V ≈ backup(V)`, so applying one more ply finds little to change in the midgame.
The `backup_move` decay (0.0098 at `D_7` → 0.0010 at `D_155`) is the injected exact information
diluting as it travels. Its useful range looks like ~20–40 shells, not 149.

---

## 4. Settled earlier the same day (do not re-litigate)

- **Balancing the corpus was a mistake.** `--undecided-fraction 0` (keep the natural mix) beats
  the 0.85 used by every earlier run: weighted MAE 0.01858 → 0.01695, and 41% better at `D_1`.
  Nine arms tested; shell-adaptive targets do not beat flat. Doc 21 §4.5.
- **Eight things are NOT the constraint on endgame accuracy**: identifiability (structural),
  capacity, more steps (actively hurts past ~3,000), more data (4× → 0.4%), learning rate
  (33× → ~1%), batch size (16× → ~1%), the curriculum, preservation share (0 → 0.5 → 0%).
- **Entropy floors depend on corpus composition**, not just the shell. Natural-mix floors are
  0.026–0.135; the 85%-undecided floors were 0.199–0.210. Subtracting the wrong one yields
  negative KL. Prefer MAE across corpora.
- **"% of reducible error closed" is meaningless without naming the corpus** — the same
  checkpoint closes 21.5% on natural-mix validation and ~34% on 85%-undecided.

---

## 5. Artifacts on disk

```text
pool         artifacts/endgame_pilot/pool_k7_b0/            8.9M records, 1.65 GiB, K=7, 64k games
             (exact D_1..D_7, preservation at horizons 8..156, ~27k per horizon)
phase 1      checkpoints/endgame_pilot/natural_d1d6/stage_h6_best     ELO +0
march        checkpoints/endgame_pilot/march_full/shell_7 .. shell_155  (149 checkpoints, 661 MB)
tournaments  logs/tournaments/march_30k.json, march_ladder.json,
             natural_d1d6_smoke_5k.json, endgame_pilot_smoke_5k.json
```

The pool is the expensive artifact — 193 minutes, 51.9 solver core-hours. Everything else is
reproducible from it in minutes. It is append-only; new batches merge via `endgame_corpus_prep`.

---

## 6. Next action: run the sweep

`endgame_sweep` is built, smoke-tested, committed (`e9dcd9d`), and **not yet run**. It replaces
shell-by-shell fine-tuning with one fixed buffer covering every horizon:

- horizons 1–6 load **every exact record the pool has** (4.73M, minus the holdout) and hold
  **exact `V*` permanently** — never overwritten by a backup. Those labels cost 51.9 solver
  core-hours; there is no reason to leave 90% of them on disk, and uniform-by-horizon sampling
  means a larger slice buys diversity within the horizon without changing its share of the batch
- horizons 7..155 hold `--positions-per-horizon` each (default 30,000)
- horizons 7–155 seed from the **baseline's own evaluations**, so unvisited horizons are pinned
  to known-good behaviour rather than left free
- the sweep replaces horizon k's labels with backups as it reaches them
- **every training batch samples all horizons roughly equally** — this is the fix
- a capped slice of exact `D_1..D_7` is held out of the buffer and scored throughout

**Memory.** ~4.6M exact + 149 × 30,000 = ~9.1M positions ≈ **36.7 GiB of tensors**, against
~48 GiB free on an idle machine. It fits, but with little headroom — if anything else is running,
drop to `--positions-per-horizon 20000` (~30.7 GiB). The tool prints the buffer size before
materialising, so a bad configuration is visible in the first few seconds.

**Use the K=8 pools from §9**: with `D_7` now dense, hold exact through 7 and start the sweep
at 8. `--exact-through` defaults to `--shell-from` minus 1, so passing `--shell-from 8` is
enough, and `--pool` is repeatable.

```bash
cd /home/sorin/pro_yams_ai
./scripts/cpu_power.sh status          # want "normal"; the march ran at 5662 MHz

nohup ./build/src/tools/endgame_sweep \
  --checkpoint checkpoints/endgame_pilot/natural_d1d6/stage_h6_best \
  --baseline-config checkpoints/mlp-256/selfplay10/config.yaml \
  --pool artifacts/endgame_pilot/pool_k7_b0 \
  --pool artifacts/endgame_pilot/pool_k8_b1 \
  --pool artifacts/endgame_pilot/pool_k8_b2 \
  --pool artifacts/endgame_pilot/pool_k8_b3 \
  --lucky-yams --shell-from 8 --shell-to 155 --positions-per-horizon 30000 \
  --steps-per-round 400 --batch-size 8192 --learning-rate 0.0001 \
  --eval-every-shells 10 --tensor-threads 24 --seed 1701 \
  --out checkpoints/endgame_pilot/sweep_full > artifacts/endgame_pilot/sweep_full.log 2>&1 &
```

`--resume` continues from the deepest `shell_<k>` in `--out` if it dies.

**Read `holdout_mae` in the log as it goes.** It is exact-truth MAE on positions never trained
on. If it degrades across the sweep, the same failure is recurring and the run can be stopped
early rather than after a tournament.

### Then measure, in this order

```bash
# 1. per-shell endgame accuracy vs exact V*, seconds, no games needed
./build/src/tools/endgame_shell_eval \
  --checkpoint checkpoints/endgame_pilot/natural_d1d6/stage_h6_best \
  --checkpoint checkpoints/endgame_pilot/sweep_full/shell_155 \
  --baseline-config checkpoints/mlp-256/selfplay10/config.yaml \
  --pool artifacts/endgame_pilot/pool_k7_b0 --lucky-yams --max-per-shell 20000

# 2. tournament — the only strength gate. 30k/matchup, 3 participants.
#    artifacts/endgame_pilot/march_tournament.sh is the working template;
#    edit the participant list, it handles server start/stop and the report.
```

If the tournament is **positive**, repeat the sweep from the improved checkpoint — the labels
below the frontier are stale by then and a second pass refreshes them.
If it is **at parity**, the propagation is real but too weak to matter, and the lever is a deeper
exact frontier (§7) rather than more sweeps.
If it is **negative again**, stop propagating and build the midgame measurement (§3.4) before
anything else.

---

## 7. Standing options, unchanged

- **Deeper exact frontier.** `K=8` costs ~14× `K=7` per root; ~2,000 depth-8 roots is ~1.5h and
  would give exact ground truth one shell past the frontier — both a better teacher and the
  measurement that phase 2 lacked. Doc 21 §4.6.
- ~~**Midgame measurement.**~~ Built: `endgame_midgame_calibration`. Run it on
  SP10-500k versus any propagation output to see where the value moved. The default set is
  ~156M placements per checkpoint, ~1.4h at full clock.
- **Decidedness tensor features.** Re-opened by evidence, still a tensor-width change and so
  incompatible with fine-tuning SP10-500k. Doc 21 §4.2/§4.3.
- **A wider network is contraindicated** — doc 21 §4.1 showed the residual is a generalization
  limit, so more capacity overfits sooner.

---

## 8. Tooling built today

```text
endgame_corpus_prep      merge raw pools -> corpus; owns every shaping argument
endgame_exact_gen        --pool-out writes append-only raw pool batches
endgame_identifiability  does the tensor determine V*? (yes, structurally)
endgame_backup_probe     backed-up vs direct value, against exact truth
endgame_backup_gen       rewrite a shell's targets as backups (offline)
endgame_propagate        shell-by-shell march  — SUPERSEDED, lost 14 ELO
endgame_sweep            fixed all-horizon buffer — the current approach
endgame_shell_eval       per-shell MAE vs exact for many checkpoints, fast
endgame_midgame_calibration  V^pi calibration past the frontier, rollout-based, debiased
scripts/cpu_power.sh     night/normal clock cap
```

---

## 9. K=8 generation — done 2026-08-08 09:20

Extended the exact frontier. Each game solves one depth-8 root, yielding **one `D_8` label and
~19 counterfactual `D_7` children** — the second is the structurally important half, because
`D_7` was on-policy-only and that is exactly why phase 2 had to start there.

```text
pool             games    wall   core-h   D_7 / D_8
pool_k8_b1       2,500   2.62h    55.7   47,367 / 2,500
pool_k8_b2       2,500   2.81h    58.7   47,308 / 2,500
pool_k8_b3       2,500   4.26h    65.3   47,565 / 2,500
```

### Exact `V*` records now on disk, all pools

```text
  D_1      346,714      D_5    1,055,441
  D_2      737,703      D_6    1,355,345
  D_3      738,884      D_7      206,240   <- was 64,000, on-policy only
  D_4    1,052,122      D_8        7,500   <- new
                      TOTAL    5,499,949
```

**`D_7` is now a proper exact shell** — 206,240 records, ~69% counterfactual — so the sweep
should hold exact through 7 and start at 8. **`D_8` is a verification set, not a training
shell**: 7,500 records is the first ground truth past the old frontier, which lets a backed-up
`D_8` value be checked against truth instead of against a move statistic that cannot tell
correction from corruption.

### Two cost lessons

**Solve cost: 80–85 core-seconds per game at the 3.0 GHz night cap.** The depth-8 benchmark
predicted 43.7 — an 83% underestimate — because it sampled 12 roots from a distribution whose
maximum was 183 s. With that tail the mean is set by rare expensive roots and a dozen samples
cannot see them. **Budget deep-solve work from a large sample or from elapsed time, never from
a small-sample mean.**

**A single root can cost hours.** Batch 3 took 4.26h wall against 65.3 core-hours; fully
parallel that is 2.97h, so one root held a core for ~1.3h alone while 21 sat idle. It finished
correctly — the search is finite — but nothing bounds it. `endgame_exact_gen` now handles
SIGTERM/SIGINT by abandoning the root in flight and writing everything already solved
(`2f09094`), so an interrupt costs one root rather than a batch. **The real fix is still open:
a per-root node or time budget so pathological roots are skipped automatically, with the
manifest recording which, so the corpus does not silently acquire a hole.**

`D_9` is not viable: ~552 core-seconds per root puts ~1,000 roots in an entire night.

---

Test suites green at 16/16 as of this commit. `endgame_generator_integration` covers
pool→prep→train, merge determinism, and thread-count independence.

### Two bugs found while smoke-testing `endgame_sweep` — both fixed, worth knowing

**The backup pass was allocating the whole shell at once.** Children per position run ~20 at
`D_7` to ~390 at `D_150`, so a 30,000-position slice would have asked for ~47 GB in a single
allocation and died somewhere past `D_100` — hours in. It is chunked by `--backup-chunk` now,
and the fix was verified by running `D_150` directly rather than by reasoning about it.

**The held-out scoring set was keyed off `--shell-from` rather than off the labels.** Started at
`--shell-from 150` it held out horizons 1..150 and scored baseline-labelled positions as though
they were exact truth — a number that looks fine and means nothing. It is keyed off
`Entry::exact` now, so a sweep started at any depth holds out only genuine `V*`.

The general lesson, which cost real time twice today: **smoke-test at the extreme, not at the
convenient end.** Both bugs were invisible at `--shell-from 7 --shell-to 12`.
