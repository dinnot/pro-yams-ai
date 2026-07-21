# 16 — AI Inference Server (gRPC `YamsAI` service)

**Status:** implemented (2026-07-20) — `ai_server` binary builds and runs; see
§4.6 for what exists and what's still open.
**Depends on:** existing engine/solver/model code in this repo (all present); `pro-yams`
repo's `proto/ai.proto` contract (present) and `models/weights/*.model` checkpoints (present)
**Companion docs:** `pro-yams/docs/pro-yams-design-doc.md` §5.3, §6.1–6.2, §12
(architecture/contract); `pro-yams/docs/pro-yams-prd.md` AI-1..5, OQ-7 (product requirements);
this repo's `04_solver_precomputed_tables.md`, `06_state_tensor.md`, `07_neural_network.md`,
`08_solver_nn_async.md` (the subsystems this service wraps).

## 1. Purpose & scope

`pro-yams` (the game backend) treats the AI as an external dependency reached over gRPC —
by design, **"AI inference machines... run on separate inference machines built and
operated independently of this MVP"** (design doc §9/§12). This repo (`pro_yams_ai`)
already contains the entire decision-making stack (engine, solver, tensor builder,
trained value network) but has **no gRPC service** — every existing entrypoint
(`src/main.cpp`, `src/ui/ui_main.cpp`, `src/ui/play_main.cpp`, `src/tools/golden_gen.cc`)
is a CLI or an httplib-based dev/self-play tool, not the `YamsAI` service the backend
expects to call.

This doc scopes exactly what's missing: a thin gRPC server that wraps the existing
decision pipeline, loads the shipped checkpoints, and exposes `GetAction` per the
contract `pro-yams` already built its client against (T24, merged) and mocked against
(T25, merged). Nothing in the engine/solver/tensor/model layers needs to change —
this is almost entirely plumbing over code that already works.

## 2. Distilled DP tables

The DP tables are five precomputed dynamic-programming tables answering "given T turns
remaining and a column's current constraint state, what's the probability of not
scratching / the expected final score?" for the upper, middle, and lower sections.
They're the numeric backbone of both the solver's reroll expectimax (`solver_resolve`,
§4 below) and several tensor feature groups (E/F) fed to the value network.

**Full source (this repo, C++):**
- API + table layout: `src/solver/dp_tables.h`, `src/solver/dp_tables.cc`,
  `src/solver/dp_tables_compute.cc`, `src/solver/dp_tables_internal.h`.
- Query functions (O(1) after init): `get_upper_prob`, `get_upper_ev`, `get_upper_ev_sq`,
  `get_middle_prob`, `get_middle_ev`, `get_middle_ev_sq`, `get_lower_prob`,
  `get_lower_ev`, `get_lower_ev_sq` — all in `dp_tables.h`.
- The six logical tables are `dp_t1` (upper reach-probability), `dp_t4` (upper EV),
  `dp_t5` (upper EV², i.e. variance source — **not consumed by the tensor, not
  shipped anywhere**), `dp_mid`, `dp_low` (probability + EV each).
- Full computed tables persist to `cache/dp_tables/dp_v1.bin` (**~2 GB on disk**,
  never committed — rebuilt or loaded from cache via `init_dp_tables()`).

**Distilled artifacts (already committed in `pro-yams`, at `models/dp-features/`):**
compact MLP approximations of `dp_t1`/`dp_t4` (`t1.dpml`, `t4.dpml`) plus direct
uint8-quantized `dp_mid`/`dp_low` (`mid.q8`, `low.q8`), a sorted patch-store for
out-of-tolerance entries (`patches.bin`), a validation fixture (`fixture.jsonl`), and
error-budget stats (`report.json`). Bundle: **38.7 MB** total, worst-case shipped
error ≤0.02 prob (t1) / ≤2.0 pts (t4) — both under the tensor's own normalization
noise floor. This bundle was built **only** for `pro-yams`'s browser-side offline AI
(Phase 8C, T57), to approximate DP-table lookups client-side without a 2 GB table.

**Update (2026-07-20, §2.1/§2.2): the C++ server now supports this bundle too, as
a second, operator-selected mode** — see §4.4. The line that used to stand here
("the C++ AI server does not use the distilled bundle at all") is no longer
accurate as a blanket statement: it's true of the *default* mode, not of the
binary's capability. Do not confuse the two *consumers* (this server vs.
`pro-yams`'s browser AI) — they load the bundle independently and for different
reasons (memory footprint here, no-2GB-table-in-a-browser there) — but the
artifact and the query semantics are shared.

### 2.1 Empirical check: does the distilled bundle cost any game strength?

**Question:** the C++ server uses the real tables by design (§2), but *if* it ever
used the distilled bundle instead (e.g. to avoid the ~2 GB cache on a constrained
inference box), would decision quality measurably suffer? Tested 2026-07-20.

**Method:** `pro-yams/tools/dp-distill/distill.py`'s own model classes and `dpml`
loader (imported directly, not reimplemented) were used to evaluate `t1.dpml` /
`t4.dpml` over the full `(T, variant, sc)` grid on GPU, apply the exact
`patches.bin` overlay, and dequantize `mid.q8` / `low.q8` — then pack the result
into this repo's real `dp_v1.bin` on-disk layout (`src/solver/dp_tables.cc`'s
`CacheHeader`), so the existing engine consumed it with **zero code changes**,
just a second cache file. This materialized cache validated at **100% pass**
against `pro-yams`'s `fixture.jsonl` ground-truth sample before being used in play
(script: `materialize_distilled_dp.py` / `validate_distilled_dp.py`, not checked
into this repo — regenerable from `pro-yams/models/dp-features/` in a few
seconds on a GPU).

A new duel harness, `src/tools/dp_distill_duel.cc` (built as
`dp_distill_duel`), then played the same NN checkpoint against itself — one
seat's `solver_resolve` + tensor Group E/F generation backed by the real
`dp_tables`, the other by the distilled materialization — alternating which
seat is "real" each game to cancel positional bias. `dp_t5` (variance) is zero
in the distilled cache (not shipped, and confirmed unused by the NN tensor /
solver path — only the heuristic bot's `get_E_raw_var` touches it), so it
never enters the comparison. `best.model` for both variants predates the
Group G tensor widening, so the harness prefix-slices the tensor to the
checkpoint's `input_size` (mirroring `ui/session_manager.h`'s `make_nn_input`)
rather than reusing `eval::nn_play_turn` as-is.

**Result (N=10,000 games/variant, same checkpoint both sides):**

| Variant | Real-tables win rate | Distilled-tables win rate | Draws |
|---------|----------------------|----------------------------|-------|
| 1v1     | 50.52%               | 49.44%                     | 4     |
| 2v2     | 49.97%                | 50.03%                     | 0     |

Both variants land statistically indistinguishable from 50/50 (±~1% noise floor
at N=10,000) — **the distilled bundle costs no measurable game strength**,
consistent with `report.json`'s error budget sitting under the tensor's own
normalization noise floor (§2). This is a decision-quality result only, not a
green light to switch the server to the distilled bundle: real deployment of
the distilled artifacts evaluates the MLP per query and stays at the bundle's
**38.7 MB** memory footprint, whereas this experiment's materialized cache is
**3.4 GB** (full-grid precompute, chosen only so the existing `DPTables`-typed
code could consume it unmodified) — a real switch would need the on-the-fly
C++ query path this doc's §2 explicitly says doesn't exist yet, not the dense
cache used here.

### 2.2 Empirical check: turn latency, real tables vs. live distilled evaluation

**Question:** §2.1 showed the distilled bundle doesn't cost game strength, and
the C++ server's real motive for touching it would be memory (39 MB vs. 3.4 GB
resident). What would it cost in *decision latency* if the server queried the
distilled bundle live (real deployment shape — evaluate the MLP per query, no
precompute), and does putting that evaluation on GPU help? Tested 2026-07-20.

**Method — a real (if slow) C++ on-the-fly query path, not another
materialization:** `DPTables` (`src/solver/dp_tables.h`) gained an optional
`DPDistilledBackend` — a pure-virtual interface with one method per DP query
function (`upper_prob`, `upper_ev`, `middle_prob`, `middle_ev`, `lower_prob`,
`lower_ev`). `get_upper_prob`/etc. in `dp_tables.cc` now branch on it before
touching the dense arrays; `nullptr` (the default) is a no-op preserving
existing behaviour exactly. The interface is deliberately abstract so
`dp_tables.h`/`.cc` — part of the libtorch-free `solver` library that
`golden_gen` links — never gains a libtorch dependency.

The concrete implementation, `DistilledDpBackend`
(`src/solver/dp_tables_distilled.{h,cc}`, new `dp_tables_distilled` CMake
library, libtorch-dependent, linked only by tools that opt in), re-implements
`distill.py`'s `T1Net`/`T4Net`/feature-vector/patch-overlay logic natively in
C++ using `torch::Tensor` ops on a caller-chosen `torch::Device`, loading
`t1.dpml`/`t4.dpml`/`mid.q8`/`low.q8`/`patches.bin` directly (fp16 weights
read via `torch::from_blob(...).to(kFloat32)`). **No caching**: every query
re-runs a full MLP forward pass for its `(T, variant, sc)` row and reads one
point off the resulting curve — the honest worst-case cost of an on-demand
implementation with no cleverness added.

Wiring this in surfaced two guards that would have silently defeated it:
`dp_eval.cc`'s `get_E_raw`/`get_P_clean`/`get_E_raw_var` and
`tensor.cc`'s `compute_pc_data` all short-circuited DP-dependent tensor
features to 0 via `dp.dp_t1.empty()` (a check meant for the genuine
"no DP tables at all" fast-test path, `PRO_YAMS_NO_DP=1`) — since a distilled
backend deliberately leaves the dense arrays empty, this would have bypassed
it entirely. Fixed to `dp.dp_t1.empty() && !dp.distilled`. All 278 existing
engine/solver tests still pass after these changes.

Benchmark tool: `src/tools/dp_latency_bench.cc` (`dp_latency_bench`). Same
checkpoint self-plays full games under four configs — `real-CPU`, `real-GPU`,
`distilled-CPU`, `distilled-GPU` (DP backend device paired with NN-inference
device, matching how one deployment would pick a single device for
everything) — timing every `versioned_nn_play_turn` call (one call already
*is* one full player turn in this codebase's self-play harness: it loops
internally over all rerolls before returning, so this directly answers "how
long does a turn take", not just one solver decision).

**Result (2 games/config; 1v1 = 312 turns sampled, 2v2 = 624 turns; RTX 5080):**

| Config | 1v1 mean/turn | 1v1 p99 | 2v2 mean/turn | 2v2 p99 |
|---|---|---|---|---|
| real-CPU | 888 µs | 2.29 ms | 3.09 ms | 8.43 ms |
| real-GPU | 445 µs | 1.00 ms | 475 µs | 908 µs |
| distilled-CPU | 383 ms | 961 ms | 704 ms | 1.93 s |
| distilled-GPU | 388 ms | 974 ms | 709 ms | 1.93 s |

**The distilled bundle is ~430–1,500× slower per turn than the real dense
tables, and GPU does not help** — `distilled-GPU` and `distilled-CPU` are
within noise of each other in both variants. This confirms the cost is
per-query dispatch/kernel-launch overhead on a batch-of-1 MLP forward pass,
not compute a GPU could parallelize away; it's the same qualitative failure
mode §2's design notes flagged for on-device lazy DP in WASM ("~16s/column
early game — rejected"), just three orders of magnitude less bad in native
C++/libtorch with no caching, still nowhere near usable.

Memory footprint **is** real and matches the shipped bundle exactly: the
distilled backend's resident set (weights + patches + quantized tables) is
**38.68 MB** measured, against **3.25 GB** RSS for the real `mmap`'d dense
tables — confirming §2.1's caveat empirically, not just by bundle-size
arithmetic.

**Verdict:** memory savings are real and exactly as advertised, but naive live
evaluation is far too slow for this server — even the fastest distilled
config (383 ms/turn) would dominate pro-yams's 2s-per-call budget (§4.4) and
be catastrophic under concurrent load, where `InferenceEngine` already
serializes inference behind a mutex. **Caveat:** no caching was implemented;
a real integration would very plausibly memoize the curve per `(T, variant,
sc)` within one decision (candidates often repeat states), which would help
by roughly the redundancy factor across the `request_count` candidates one
decision evaluates — but closing a 400–1,500× gap purely through
within-decision memoization is unlikely, since a single decision still
enumerates many genuinely distinct `(T, variant, sc)` states across up to
`kMaxAfterstateRequests` candidates. Not investigated further; if memory
becomes a real constraint for a deployment target, the next step would be
benchmarking a *cached* distilled path before concluding it's unusable.

## 3. Protocol

**Source of truth:** `pro-yams/proto/ai.proto` (relative to the `pro-yams` repo root).
Full contract as of this writing:

```proto
syntax = "proto3";
package proyams.ai;

enum Variant { ONE_V_ONE = 0; TWO_V_TWO = 1; }

message ActionRequest {
  Variant variant = 1;
  repeated int32 cells = 2;        // [player][col][row] flattened; -1 empty, 0 scratch, 1..100
  repeated int32 coefficients = 3; // 6, the shuffled column coefficients
  int32 current_player = 4;
  repeated int32 dice = 5;         // 5 values, SORTED ascending
  int32 rolls_left = 6;            // 2 | 1 | 0
  int32 difficulty = 7;            // reserved; MVP ignores (single level, AI-1)
}

message Reroll { uint32 hold_mask = 1; }   // bits over the SORTED dice in the request
message Place  { int32 column = 1; int32 row = 2; }

message ActionResponse {
  oneof action {
    Reroll reroll = 1;
    Place  place  = 2;
  }
}

service YamsAI {
  rpc GetAction (ActionRequest) returns (ActionResponse);
}
```

**Critical convention (do not violate):** dice in `ActionRequest` are **sorted**, and
`Reroll.hold_mask` bits are indexed over that sorted order. `pro-yams` sorts before
calling and translates the returned mask back to its own display-order positions by
face-multiset matching (T26, `apps/backend/src/game/ai/`) — this server never sees or
needs to know about display order. `cells` encode the **full board for every player**
in the game (2 players for 1v1, 4 for 2v2), not just the requesting player's — build
the `BoardStateT<Traits>`/`GameContextT<Traits>` for the whole table, not one seat.

**Codegen location:** this repo has no proto tooling yet. Add `proto/ai.proto` here as
a **vendored copy** of `pro-yams`'s file (there is no shared build or CI between the
two repos, so this is a manual sync point, not a submodule) and generate C++ stubs via
`protoc --cpp_out --grpc_out` + `grpc_cpp_plugin` in the CMake build. **Risk:** nothing
currently detects drift between the two copies if `pro-yams` changes the contract
(their `codegen-check` CI gate only regenerates *their* TS/Dart output, not this
repo's C++). Recommended mitigation: a short script here that diffs the vendored copy
against the upstream file (fetched or supplied as a local path) and fails CI if they
differ, mirroring the spirit of `pro-yams`'s own codegen-check.

## 4. What the C++ AI server needs to achieve

### 4.1 The decision pipeline already exists — this is the part to wire up

Given a `GameStateT<Traits>` + `GameContextT<Traits>` (dice, rolls_left, board), the
existing solver produces exactly the decision `GetAction` needs to return, via four
calls already present in this codebase:

1. **`solver_get_requests<Traits>(state, ctx, tables, buffers)`** (`src/solver/solver.h`)
   — populates `buffers.requests[]` with every candidate afterstate (placement +
   score) worth evaluating, sets `buffers.request_count`.
2. **`generate_tensor_batch<Traits>(board, ctx, player, buffers.requests,
   buffers.request_count, tables, tensor_buffer)`** (`src/engine/tensor.h`) — builds
   one `kTensorSize`-float tensor per candidate, contiguous in `tensor_buffer`.
3. **`InferenceEngine::batch_inference(tensor_buffer.data(), request_count,
   buffers.evs)`** (`src/model/inference.h`) — one forward pass through the loaded
   `ProYamsNet`, writing a win-probability per candidate into `buffers.evs`.
4. **`solver_resolve<Traits>(state, ctx, tables, buffers, config, rng)`**, or its
   greedy convenience wrapper **`solver_resolve_greedy<Traits>(...)`** (no exploration,
   deterministic — this is almost certainly the one to use for a live server; MVP is
   "single superhuman difficulty", PRD AI-1) — runs the expectimax DP over reroll
   layers (combining the NN's placement EVs with the DP tables' reroll-outcome
   probabilities) and returns a `SolverResult { should_place, hold_mask, placement,
   score, expected_value, ... }`.

`SolverResult` maps onto `ActionResponse` almost directly: `should_place` selects the
`oneof` branch; `!should_place` → `Reroll{hold_mask}`; `should_place` → `Place{column,
row}` (the proto has no score field — `pro-yams`'s own engine recomputes and validates
the score server-side per its server-authoritative design, so don't send it).

**What's genuinely new:** a small adapter function, `GameState`/`BoardState` construction
from the flattened `ActionRequest.cells`/`coefficients`/`current_player`/`dice`/
`rolls_left` (a `rebuild_context`-style call, analogous to what `pro-yams`'s own TS
engine does — see `reference/cpp-engine/context_rebuild.cc` in the `pro-yams` repo for
the exact semantics to match, since golden-fixture parity across engines matters), and
the `SolverResult → ActionResponse` mapping. Everything else above is a direct call
into existing, tested code.

### 4.2 Existing tools this is *not*

Don't extend `nn_play_turn<Traits>` (`src/eval/evaluator.h`) into the server — it plays
a **whole turn autonomously**, including calling the RNG for its own rerolls. The
gRPC contract is single-decision-per-call: `pro-yams`'s backend rolls dice with its own
server-authoritative RNG, calls `GetAction` once, applies a reroll itself if returned,
then calls `GetAction` again with the updated dice — this repeats until `Place` comes
back (design §5.3, §6.1; PRD OQ-7: "multiple inference calls per AI turn"). The
building block to reuse is the four-step pipeline in §4.1, which `nn_play_turn`'s
internals already call in a loop — extract that inner logic, don't wrap the outer loop.

### 4.3 Model loading

Checkpoints (`pro-yams/models/weights/{1v1,2v2}/{best,alt1,alt2,alt3}.model`) are
**LibTorch-native serialized modules** — produced by this codebase's own
`ModelTrainer::save_checkpoint` (`src/model/trainer.cc`), via
`torch::serialize::OutputArchive` + `model_->save(archive)`, with embedded metadata
tensors: `training_step`, `hidden_layers`, `hidden_width`, `input_size`, `game_variant`
(1=1v1, 2=2v2 — **guards against loading a 1v1 checkpoint into a 2v2 process**),
`tensor_version`. **This is not the same format as Python's `torch.save`/`pickle`, and
not ONNX** — `ModelTrainer::load_checkpoint` (or a lighter inference-only sibling) in
this same codebase is the correct loader; no conversion is needed for this server.
(Aside, relevant to `pro-yams` Phase 8C / T59: this format distinction is exactly why
their on-device offline AI needs a **separate, genuine ONNX export step** — it can't
just `torch.load()` these files from Python. Worth flagging back to that project if
not already known there.)

The server should read `game_variant`/`tensor_version`/`input_size` from the loaded
checkpoint and fail loudly on a mismatch against the pool it's serving, rather than
trust the filename.

`alt1`–`alt3.model` per variant are **not used by this server for MVP** — they're
staged in `pro-yams` for a post-MVP randomized-model-selection feature with no task
defined yet (see `pro-yams/models/weights/README.md`). Load `best.model` only.

### 4.4 Service shape & operational requirements (from design doc / PRD)

- **Two independent pools, one per variant** (design §6.2, §12; PRD OQ-7) — this is a
  deployment/config decision, not a code branch: run separate server processes (or at
  minimum separate `InferenceEngine`+model instances) for 1v1 and 2v2, each loading
  only its own variant's `best.model`. `pro-yams`'s `ai-client` package already expects
  two independently-addressable endpoint lists (`AiClientConfig.endpoints1v1` /
  `endpoints2v2`, `packages/ai-client/src/ai-client.ts`) with its own circuit breaker
  per endpoint — this server doesn't need to know about that, just needs to be
  reachable at whatever addresses get configured on the backend side. **Note:** as of
  this writing the backend hasn't wired those config values to environment variables
  yet (T26 is in flight) — don't assume a specific env var name is already fixed;
  confirm with the `pro-yams` operator before hardcoding one into deploy scripts.
- **Per-call budget:** `pro-yams`'s client applies a **2s timeout + 1 retry** before
  falling back to a local greedy move (PRD OQ-7, T24 already implements this
  client-side) — so `GetAction` should comfortably clear well under 2s per call in the
  normal case; a single-call batch through `InferenceEngine` on CPU should already be
  fast given `request_count` is small (≤ legal-cell count, far below
  `kMaxAfterstateRequests = 512`), but confirm under real deployment hardware.
- **Stateless across calls:** each `GetAction` call is a fresh decision from the
  request's full board snapshot — no session/game state should be cached
  server-side keyed by game ID (the backend is the only source of truth for game
  state; design §2.1, §13 — "server-authoritative", extended to this service by not
  letting it accumulate state that could drift).
- **Single difficulty for MVP** (PRD AI-1, `difficulty` field reserved) — ignore the
  field; no branching logic needed yet, but don't remove it from the wire format.
- **Concurrency:** `InferenceEngine` is documented thread-safe (internal mutex,
  `src/model/inference.h`) but serializes inference under that lock — for a gRPC
  server fielding concurrent requests across many simultaneous games, benchmark
  whether a single `InferenceEngine` instance is a throughput bottleneck; consider
  multiple model replicas (`clone_model`, already provided) across a thread pool if so.
- **DP-table mode is a startup choice, not a fixed default** (decided 2026-07-20,
  after §2.1/§2.2's benchmarks): the server must support **both** the real dense
  `dp_v1.bin` (fast — sub-ms/turn, ~3.4 GB resident) and pro-yams's distilled
  bundle evaluated live (~39 MB resident, ~430–1,500× slower/turn per §2.2) as
  alternate `DPTables` backends, selected by an operator flag/env var at process
  start (e.g. `--dp-mode=real|distilled`), not compiled in as one-or-the-other.
  Rationale: RAM is the binding cost on small/cheap inference boxes, and even
  distilled-mode's worst-case latency is judged acceptable against a ~10s human
  turn time, especially if the client reveals the turn progressively (first-roll
  animation, then hold, then re-roll) rather than blocking on the full response —
  which also gives the client room to absorb per-call latency that isn't
  trivially small (see §2.2's stateless-per-call caveat: budget against the
  per-call figures, not the per-turn ones). The plumbing already exists and is
  tested, built for §2.2's benchmark rather than as a throwaway: `DPTables::distilled`
  (`src/solver/dp_tables.h`) is the query-time hook, `DistilledDpBackend`
  (`src/solver/dp_tables_distilled.{h,cc}`, CMake target `dp_tables_distilled`)
  is the live-evaluation implementation, and `dp_latency_bench.cc` is a working
  example of constructing both modes side by side. Remaining work for the real
  server: (1) wire a `--dp-mode` flag into the server's `main` (§4.5 step 6) that
  picks real (`init_dp_tables` from `dp_v1.bin`) or distilled (construct
  `DistilledDpBackend` against `pro-yams/models/dp-features/`, attach to
  `PrecomputedTables.dp_tables.distilled`, skip the dense load via the
  `PRO_YAMS_NO_DP=1` pattern `dp_latency_bench.cc` already demonstrates); (2) pick
  which `torch::Device` the distilled backend runs on (§2.2 found GPU doesn't
  help — CPU is simpler and no worse, so default distilled mode to CPU regardless
  of where the main NN runs); (3) decide whether within-decision memoization of
  `(T, variant, sc)` curves is worth adding before shipping distilled mode (not
  implemented for the benchmark — see §2.2's caveat).

### 4.5 Task breakdown

1. Vendor `proto/ai.proto` into this repo (`proto/`), wire `protoc`+`grpc_cpp_plugin`
   codegen into CMake, add the drift-check script against upstream (§3).
2. Write the `ActionRequest` → `GameStateT<Traits>`/`GameContextT<Traits>` builder
   (both variants — templated the same way the rest of this codebase is).
3. Write the four-step decision adapter (§4.1) as a plain function:
   `SolverResult decide_action<Traits>(state, ctx, tables, InferenceEngine&)`.
4. Write the `SolverResult` → `ActionResponse` encoder.
5. Write the `YamsAI::GetAction` gRPC service implementation gluing 2–4 together,
   with the request-decode error handling a real service needs (malformed cells
   array length, invalid variant, etc. — the proto gives no room for a typed error
   response, so decide the wire-level fallback, e.g. gRPC status codes, matching how
   `pro-yams`'s client already treats gRPC failures as retry/fallback triggers).
6. Add a small `main` that: loads `PrecomputedTables` + `DPTables` per the
   `--dp-mode` flag (§4.4) — `real` (from `cache/dp_tables/dp_v1.bin`,
   computing/persisting on first run if absent) or `distilled` (attach a
   `DistilledDpBackend` from `pro-yams/models/dp-features/`, skipping the dense
   load) — loads the variant's `best.model` checkpoint into an `InferenceEngine`,
   starts the gRPC server on a configurable port.
7. Load-test / benchmark under concurrent load (§4.4 concurrency note); decide
   single-instance vs. replica-pool based on results.
8. Deployment: containerize (or however this repo's ops conventions work — check for
   an existing deploy pattern before inventing one), one image parameterized by
   variant, run as the "1v1 pool" / "2v2 pool" the `pro-yams` operator points backend
   config at.

### 4.6 Implementation status (2026-07-20)

Steps 1–6 above are **done and verified working**, including a real
end-to-end smoke test against `pro-yams`'s shipped `best.model` checkpoints
(both variants, both DP modes) with a throwaway gRPC client. Steps 7–8 are
**not started** — deliberately deferred, see below.

**New code:**
- `proto/ai.proto` (vendored) + `proto/CMakeLists.txt` (protoc/grpc_cpp_plugin
  codegen → `ai_proto` static lib). Toolchain gap from earlier in this doc is
  resolved: `protoc`/`grpc_cpp_plugin`/`libgrpc++-dev` are installed on the
  build machine (Ubuntu, apt, `gRPCConfig.cmake` present).
- `src/ai_server/request_builder.{h,cc}` — `build_state_from_request<Traits>`:
  validates the wire request (sizes, dice sorted+in-range, cell/coefficient
  value ranges, current_player/rolls_left ranges) and reuses
  `rebuild_context_from_board<Traits>` (already existed, already tested in
  `tests/engine/context_rebuild_test.cc` — not reimplemented) for full
  `GameContextT` reconstruction from the bare board.
- `src/ai_server/decision_adapter.{h,cc}` — `decide_action<Traits>`: the §4.1
  pipeline run exactly once (no reroll loop, unlike `eval::nn_play_turn`),
  with the tensor prefix-slice fix for checkpoints predating the Group G
  widening (added an `InferenceEngine::input_size()` accessor,
  `src/model/inference.h`, to make this possible outside the engine itself).
- `src/ai_server/ai_service.{h,cc}` — `YamsAIServiceImpl<Traits>::GetAction`:
  variant-mismatch and validation failures map to
  `grpc::Status(INVALID_ARGUMENT, ...)`; a request_count==0 board-already-full
  edge case (§4.1's pipeline can't produce a placement from zero legal
  cells) maps to `FAILED_PRECONDITION` rather than fabricating an action.
- `src/ai_server/main.cc` (`ai_server` executable) — flags: `--variant`,
  `--checkpoint`, `--port`, `--device`, `--dp-mode`, `--dp-real-cache`,
  `--dp-distilled-artifacts`. Graceful shutdown needed a real fix during
  testing: calling `grpc::Server::Shutdown()` directly from the `SIGINT`/
  `SIGTERM` handler deadlocked against the main thread's `Server::Wait()`
  (reproduced once, aborted via absl's own deadlock detector) — the handler
  now only sets an atomic flag; a separate watcher thread polls it and calls
  `Shutdown()` from a normal thread context.
- `tests/ai_server/` — `request_builder_test.cc` (round-trip fidelity vs. real
  incremental play, both variants, plus negative validation cases) and
  `decision_adapter_test.cc` (dummy-mode `InferenceEngine`, both the
  matching-width and narrower-checkpoint tensor-slice paths, a full greedy
  playthrough to terminal). All 13 CTest suites pass, including this one.
- `tools/check_proto_drift.sh` — diffs the vendored copy against a sibling
  `pro-yams` checkout (or an explicit path), non-zero exit on drift.

**Deliberately not done (steps 7–8, plus the doc's other open questions):**
no load testing under concurrent traffic, no replica-pool support, no
containerization/deployment packaging, no CI wiring for the drift-check
script. These need real deployment context (target hardware, expected QPS,
this repo's ops conventions) that wasn't available while building this —
see §5.

## 5. Open questions

- Exact env var / config convention the `pro-yams` backend will use for pool
  endpoints — not fixed yet as of this doc (§4.4). Confirm before finalizing deploy
  scripts.
- Whether a single `InferenceEngine` per variant is sufficient throughput, or whether
  the server needs a replica pool from day one (§4.4).
- Malformed/invalid-request error convention over gRPC (§4.5 step 5) — no existing
  precedent in either repo to follow; needs a decision, not just an implementation.
