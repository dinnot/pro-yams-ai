# Tournaments — 28 September 2026

Two round-robin tournaments, 20 players each (16 networks + 4 heuristics): the newest Group P models,
the previous bests, the best checkpoint of every earlier training run, and heuristics V1/V2/V3/V17.
Every pairing played paired seeds (each seed twice with seats/teams swapped) with turn-coupled dice on
fresh seeds. Tool: `tools/tournament_paired.cc`, validated game-for-game against the paired evaluator.

| | 1v1 | 2v2 |
|---|---|---|
| Games | 349,600 (1,840 per pairing) | 349,600 (1,840 per pairing) |
| Wall clock | 0.97 h (budget 1 h) | 2.88 h (budget 3 h) |

**Elo:** Bradley–Terry maximum likelihood over all games (draw = ½), field mean = 1500; 95% intervals
by bootstrap over seed pairs (200 resamples). **Δ vs previous best** is measured against the model that
was the best before the Group P work (1v1 `TDfix-soup-250-400`, 2v2 `Soup-120-315`), with its own
bootstrap interval. **Wipes:** committed Large Sums of the player's side wiped per game; *poisoned* = the
shared Small Sum floor had already reached the Large Sum — the SS/LS blunder Group P targets.

## Headlines

- **Both Group P models win their tournament.** 2v2: `GroupP-soup-90-210` +16 Elo [+12, +20] over the
  previous best, and the Group P models take places 1–4. 1v1: `GroupP-1v1-soup-150-350` +5 [−0, +10].
  Both agree with their 100,000-game confirmations (2v2 52.09%, 1v1 50.58% vs the previous best).
- **The SS/LS blunder is roughly halved.** 2v2: poisoned wipes 0.13–0.16/game for Group P vs 0.29 for the
  previous best and 0.37–0.45 for every older network. 1v1: 0.032 vs ~0.06 for all other top networks.
- **History is monotone:** 1v1 SP2 1501 → SP10 1577 → Sweep 1580 → soups 1593 → Group P 1599;
  2v2 SP2 1488 → SP3 1613 → soup5 1617 → TD-fix soups 1627–1639 → Group P 1655.
- Networks beat the best heuristic (V17) by ~300 Elo (1v1) and ~350 (2v2). The two 2v2 distillation
  models rank with the heuristics. Heuristics rarely get poisoned because they keep Large Sums very
  safe — a caution that costs them much more elsewhere.

## 2v2 standings

| # | Player | Type | Elo | 95% CI | Δ vs previous best | Win rate | Poisoned wipes/game | All wipes/game |
|---|---|---|---|---|---|---|---|---|
| 1 | GroupP-soup-90-210 | nn | 1655 | [1652, 1657] | +16 [+12, +20] | 66.57% | 0.145 | 0.343 |
| 2 | GroupP-soup-150-210 | nn | 1649 | [1646, 1652] | +10 [+5, +14] | 65.90% | 0.148 | 0.343 |
| 3 | GroupP-150k | nn | 1647 | [1645, 1650] | +8 [+4, +13] | 65.71% | 0.132 | 0.356 |
| 4 | GroupP-soup-60-150 | nn | 1644 | [1641, 1647] | +5 [+1, +9] | 65.30% | 0.157 | 0.347 |
| 5 | Soup-120-315 (prev best) | nn | 1639 | [1636, 1642] | +0 [+0, +0] | 64.73% | 0.290 | 0.379 |
| 6 | GroupP-30k | nn | 1637 | [1634, 1641] | -2 [-6, +3] | 64.53% | 0.192 | 0.364 |
| 7 | Soup-20-315 | nn | 1636 | [1633, 1639] | -3 [-7, +1] | 64.41% | 0.348 | 0.464 |
| 8 | Soup-20-120 | nn | 1627 | [1624, 1630] | -12 [-15, -7] | 63.35% | 0.373 | 0.554 |
| 9 | LongTDfix-30k | nn | 1624 | [1620, 1627] | -15 [-19, -11] | 62.91% | 0.379 | 0.559 |
| 10 | soup5 (Aug best) | nn | 1617 | [1614, 1620] | -22 [-27, -18] | 62.07% | 0.413 | 0.538 |
| 11 | SP3-300k | nn | 1616 | [1613, 1620] | -23 [-27, -18] | 62.02% | 0.447 | 0.618 |
| 12 | Endgame-v4-backup-121k | nn | 1616 | [1613, 1619] | -23 [-27, -18] | 61.92% | 0.406 | 0.527 |
| 13 | SP3-450k | nn | 1613 | [1610, 1616] | -26 [-30, -22] | 61.59% | 0.412 | 0.539 |
| 14 | SP2-100k | nn | 1488 | [1485, 1492] | -151 [-155, -146] | 46.51% | 0.397 | 0.481 |
| 15 | Heuristic-V17 | heuristic | 1301 | [1297, 1305] | -338 [-343, -332] | 26.80% | 0.044 | 0.108 |
| 16 | Distil-v14-mse-v2-200k | nn | 1258 | [1253, 1262] | -381 [-387, -375] | 23.03% | 0.034 | 0.111 |
| 17 | Heuristic-V2 | heuristic | 1255 | [1250, 1260] | -384 [-391, -378] | 22.80% | 0.069 | 0.144 |
| 18 | Heuristic-V3 | heuristic | 1252 | [1248, 1256] | -387 [-392, -382] | 22.54% | 0.069 | 0.143 |
| 19 | Distil-v16-mse-170k | nn | 1225 | [1219, 1229] | -415 [-420, -409] | 20.32% | 0.039 | 0.143 |
| 20 | Heuristic-V1 | heuristic | 1001 | [994, 1007] | -638 [-646, -631] | 6.99% | 0.279 | 0.601 |

## 1v1 standings

| # | Player | Type | Elo | 95% CI | Δ vs previous best | Win rate | Poisoned wipes/game | All wipes/game |
|---|---|---|---|---|---|---|---|---|
| 1 | GroupP-1v1-soup-150-350 | nn | 1599 | [1596, 1601] | +5 [-0, +10] | 61.94% | 0.032 | 0.108 |
| 2 | TDfix-soup-125-400 | nn | 1594 | [1590, 1597] | +0 [-4, +5] | 61.28% | 0.062 | 0.142 |
| 3 | TDfix-soup-250-400 (prev best) | nn | 1593 | [1589, 1596] | +0 [+0, +0] | 61.24% | 0.061 | 0.137 |
| 4 | EMA-520k | nn | 1592 | [1589, 1595] | -1 [-5, +4] | 61.11% | 0.063 | 0.139 |
| 5 | GroupP-1v1-350k | nn | 1589 | [1586, 1592] | -4 [-9, +0] | 60.67% | 0.040 | 0.120 |
| 6 | Plateau-soup-60-120 | nn | 1588 | [1585, 1592] | -5 [-9, -1] | 60.60% | 0.057 | 0.137 |
| 7 | Sweep-v2s3 | nn | 1580 | [1577, 1583] | -14 [-17, -10] | 59.41% | 0.063 | 0.146 |
| 8 | Sweep-v1 (Sep best) | nn | 1579 | [1577, 1582] | -14 [-18, -10] | 59.38% | 0.054 | 0.134 |
| 9 | SP10-500k | nn | 1577 | [1574, 1580] | -16 [-21, -12] | 59.13% | 0.056 | 0.140 |
| 10 | RunB-800k (512-wide) | nn | 1575 | [1572, 1578] | -18 [-23, -14] | 58.79% | 0.050 | 0.112 |
| 11 | SP10-200k | nn | 1567 | [1564, 1571] | -26 [-30, -21] | 57.78% | 0.051 | 0.143 |
| 12 | SP9-500k | nn | 1557 | [1555, 1560] | -36 [-40, -32] | 56.43% | 0.064 | 0.153 |
| 13 | SP4-120k | nn | 1527 | [1524, 1530] | -67 [-71, -62] | 52.28% | 0.071 | 0.157 |
| 14 | SP8-300k | nn | 1519 | [1516, 1523] | -74 [-78, -69] | 51.31% | 0.075 | 0.156 |
| 15 | SP6-50k | nn | 1515 | [1512, 1518] | -78 [-82, -73] | 50.72% | 0.064 | 0.129 |
| 16 | SP2-300k | nn | 1501 | [1498, 1505] | -92 [-96, -87] | 48.88% | 0.097 | 0.182 |
| 17 | Heuristic-V17 | heuristic | 1304 | [1300, 1307] | -290 [-294, -285] | 25.12% | 0.006 | 0.042 |
| 18 | Heuristic-V3 | heuristic | 1276 | [1272, 1281] | -317 [-322, -311] | 22.47% | 0.027 | 0.071 |
| 19 | Heuristic-V2 | heuristic | 1274 | [1270, 1278] | -319 [-324, -315] | 22.25% | 0.025 | 0.070 |
| 20 | Heuristic-V1 | heuristic | 1093 | [1088, 1099] | -500 [-506, -494] | 9.21% | 0.157 | 0.358 |

## Full reports

Head-to-head matrices and participant sources: `reports/tournaments_2026-09/tournament_2v2.report.md`,
`reports/tournaments_2026-09/tournament_1v1.report.md`; machine-readable ratings `*.ratings.json`; every game `*.games.csv.gz`.

## Deployment status

Nothing new is deployed. The Group P models use new input layouts (2v2 tensor V3, 2342 inputs;
1v1 tensor V6, 1424 inputs), so serving them needs ai_server builds with those layouts (2v2: current
source; 1v1: `-DPRO_YAMS_POISON_1V1_EXPERIMENT=ON`, see `build-poison-1v1/`).
