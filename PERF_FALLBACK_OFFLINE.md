# Speeding up the VPS fallback and the offline player

Started 2026-09-28. Goal: make the distilled-DP AI (VPS fallback server, offline/PWA player) fast,
with **low memory** (the VPS is memory-starved and shared; phones are memory-limited) and **≥ 49%
head-to-head against the real best** (real DP, full model) over 100k paired games.

## Where the time goes (measured)

`build-plain/src/tools/dp_cache_profile`, 1v1 `best.model` (Sweep-v1), one seeded game, CPU:

| | mean / decision | p50 | p95 | game wall time |
|---|---|---|---|---|
| distilled, as on the VPS | 513 ms | 382 ms | 1,210 ms | 80 s |
| distilled + exact query cache | **27 ms** | **24 ms** | **73 ms** | 4.2 s |

- **99.5% of decision time is DP queries** (the distilled MLP / quantised lookups); the value network and
  everything else is 0.5%.
- Per decision: ~10,000 DP calls, ~2,000 distinct (e.g. `upper_prob` 5,360 calls / 1,177 distinct).
  Over a game the exact cache hits 96%, holds ~60k entries (≈3 MB), and the game ends on an identical
  board (decisions unchanged).
- Real dense tables: 4–9 ms/decision on CPU, but 3.2 GB — not an option for the VPS or phones.
- The offline player (`pro-yams/packages/ai-local`) evaluates the same distilled DP MLPs in plain
  JavaScript loops, one query at a time — the same bottleneck, slower.

## Results so far (2026-09-28)

Exact curve cache inside `DistilledDpBackend` (`set_curve_cache_capacity`, one upper-MLP pass per
(T, variant, column state); `ai_server --dp-curve-cache N`, default 4096 curves/table, ≤ ~5 MB):

| one seeded game, CPU | 1v1 mean / p95 | 2v2 mean / p95 | decisions |
|---|---|---|---|
| distilled, as deployed | 516 / 1,206 ms | 814 / 2,060 ms | — |
| exact query cache | 27 / 73 ms | 27 / 62 ms | identical |
| **exact curve cache** | **6.1 / 14.7 ms** | **8.8 / 18.4 ms** | **identical** |

End to end over gRPC (`ai_server`, distilled + curve cache, CPU-libtorch build = the Docker image's):
1v1 p50 2 ms / p95 10 ms; 2v2 (Group P model `best-v3`) p50 5 ms / p95 16 ms; 0 illegal actions.

Memory (resident, CPU-libtorch 2.7.1 build, `build-cpu/src/tools/mem_probe`):

| stage | 1v1 | 2v2 |
|---|---|---|
| process start (libtorch CPU + MKL) | 103 MB | 103 MB |
| + distilled bundle (reports 36 MB; q8 tables likely expanded to float) | 194 MB | 194 MB |
| + model, + first decisions | 220 MB | 233 MB |
| full ai_server incl. gRPC, after games | 248 MB | 266 MB |

The ~1 GB RSS seen with the local GPU build is the CUDA libtorch's static initialisation (kernel
images registered in host memory), not our code — irrelevant for the CPU image.

Memory levers done (2026-09-28):
- middle/lower q8 tables kept quantised, decoded on read with the same float arithmetic (bit-identical):
  −43 MB/process (distilled stage 194 → 151 MB).
- `ai_server --variant both`: one process serves 1v1 and 2v2 (own ports, checkpoints, advertise
  addresses, instance ids, heartbeats; shared libtorch + tables + DP bundle). Docker: `VARIANT=both`.

Verified with `grpc_compare.js` (every decision asked of both the new server and reference
single-variant float-table servers): **0 disagreements in 5,082 decisions** (6 × 1v1, 3 × 2v2), using
the real `yams-ai:cpu-next` container. Container memory for both variants: **204 MiB** (VPS today:
~350 MB for the two old containers, measured 2026-09-28: 1v1 163 MB, 2v2 187 MB, almost all swapped out).

Not done: drop libtorch from the server (hand-written small-MLP inference, −~100 MB, near-exact).

VPS context (measured 2026-09-28): 4 vCPU, 3.8 GB RAM, 2 GB swap with 1.4 GB used; the local `mongod`
uses ~1 GB (234 MB RSS + 766 MB swap) although pro-yams uses MongoDB Atlas — worth checking.

## Decision: no DP-free student network

Rejected (user, 2026-09-28): expectimax decisions hinge on tiny win-probability differences between
near-equal afterstates, so ranking noise from a network that approximates the DP features flips exactly
the close calls, and systematic bias compounds over the game. Evidence agrees: DP features gave some of
the largest historical gains, and the two 2v2 distilled students rated 1225–1258 Elo in the 2026-09-28
tournament — with the heuristics, ~400 below the self-play models.

## Plan (exact first)

| Step | Speed-up | Strength | Memory |
|---|---|---|---|
| Exact per-query cache (`src/solver/dp_tables_caching.h`) | 19× measured | identical | ~3 MB cap |
| Exact per-curve cache inside the distilled backend (one MLP pass per column state) | est. ~2× more | identical | small |
| Batch cache misses; WASM SIMD / WebGPU for the DP MLPs in the browser | several × offline | identical up to float rounding | none |
| Optional: int8 DP-MLP weights | ~2× | near-exact — must pass the 49% bar | smaller |

Deployment notes:
- The VPS image must be a **plain build** (no experimental flags): the 1v1 V3/V4 risk features refuse
  distilled DP. A rebuild from current source also lets the VPS serve the 2v2 Group P model (Group P
  needs only the small probability tables). The 1v1 V6 model needs dense second moments, so the VPS
  keeps a V1-layout 1v1 model.
- Verification for exact steps: identical final boards over many seeded games (board hash), then latency
  on the VPS itself.
