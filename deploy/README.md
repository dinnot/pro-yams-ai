# Deploying `ai_server` (YamsAI gRPC inference server)

CPU-only Docker image for the AI inference server (Task 16, step 8). One image
serves either variant; run two containers as the 1v1 and 2v2 pools the `pro-yams`
backend points its `endpoints1v1` / `endpoints2v2` config at.

> This file is the quick command reference. For the full guide — what it is, the
> deployment decisions, running locally, and a step-by-step **VPS deployment**
> (including networking/security) — see [`DEPLOYMENT.md`](DEPLOYMENT.md).

## Why CPU / Docker (not a static binary)

A single self-contained binary isn't achievable: `ai_server` dynamically links
libtorch, gRPC, protobuf, and absl, none of which static-link cleanly. So the
deliverable is a Docker image. It uses **CPU-only libtorch** — the §2.2 benchmark
puts real-CPU at 888 µs/turn (p99 2.3–8.4 ms), 40–90× under the 2 s per-call
budget, and inference is mutex-serialized, so a GPU adds ~5.5 GB of CUDA libs and
a driver dependency for no operational gain. Your **local CUDA build is untouched**
(`build/src/ai_server/ai_server --device cuda` still works as before).

The image base is `ubuntu:26.04` because the binary links the exact SONAMEs that
release ships (absl 20260107, grpc 1.51, protobuf 3.21).

## Build

```bash
# 1. Stage the baked data (best.model per variant + 41 MB distilled DP bundle)
#    from the sibling pro-yams checkout into deploy/assets/.
deploy/stage-assets.sh                 # or: deploy/stage-assets.sh /path/to/pro-yams

# 2. Build the image (from repo root).
docker build -f deploy/Dockerfile -t yams-ai:cpu .
```

The CPU libtorch version defaults to 2.8.0 stable (matching the local 2.8.x
major.minor so checkpoints load). Override if needed:
`docker build --build-arg LIBTORCH_URL=<zip-url> ...`.

## Run

Single pool:

```bash
docker run --rm -p 50051:50051 -e VARIANT=1v1 yams-ai:cpu
```

Both pools:

```bash
docker compose -f deploy/docker-compose.yml up --build   # 1v1:50051, 2v2:50052
```

## Configuration (env vars → `ai_server` flags)

| Env var                  | Default                                | Flag |
|--------------------------|----------------------------------------|------|
| `VARIANT`                | `1v1`                                  | `--variant` |
| `PORT`                   | `50051`                                | `--port` |
| `DP_MODE`                | `distilled`                            | `--dp-mode` |
| `DEVICE`                 | `cpu`                                  | `--device` |
| `CHECKPOINT`             | `/app/models/weights/$VARIANT/best` (no `.model` suffix — the loader appends it) | `--checkpoint` |
| `DP_DISTILLED_ARTIFACTS` | `/app/models/dp-features`              | `--dp-distilled-artifacts` |
| `DP_REAL_CACHE`          | `/data/dp_v1.bin`                      | `--dp-real-cache` |
| `BACKEND_URL`            | *(unset — heartbeat disabled)*         | `--backend-url` |
| `INSTANCE_ID`            | `ADVERTISE_ADDR`'s value                | `--instance-id` |
| `ADVERTISE_ADDR`         | `127.0.0.1:$PORT`                      | `--advertise-addr` |
| `HEARTBEAT_INTERVAL_MS`  | `300000` (5 min)                       | `--heartbeat-interval-ms` |
| `HEARTBEAT_RETRY_BASE_MS`| `15000`                                | `--heartbeat-retry-base-ms` |

## Heartbeat (optional, T63/T64)

If `BACKEND_URL` is set, `ai_server` POSTs `{instanceId, variant, endpoint, dpMode, device}`
to `$BACKEND_URL/v1/ai/heartbeat` every `HEARTBEAT_INTERVAL_MS` (first one sent
immediately on startup), so the `pro-yams` backend's live-pool registry (T63)
knows this instance exists and how to dial it — useful once you're running more
than one instance (e.g. a VPS pool plus a GPU box with real DP tables). Leaving
`BACKEND_URL` unset disables the heartbeat thread entirely; existing
single-endpoint deployments are unaffected. `ADVERTISE_ADDR` must be the address
*other hosts* dial, not the bind address — set it explicitly whenever the
backend isn't on the same host as this instance.

**The heartbeat is registration, not liveness.** Failure detection belongs on
the gRPC path, where the backend's per-endpoint circuit breaker sees real call
failures immediately and fails over to another instance. A heartbeat can only
offer a second, weaker opinion about the same question — and when it travels a
different path from the gRPC traffic (public HTTPS vs. an SSH tunnel), the two
opinions disagree exactly when it matters. So the interval is a slow lease
renewal, and two numbers must move together:

- `HEARTBEAT_INTERVAL_MS` here (default 5 min)
- `AI_POOL_STALENESS_MS` in the backend (default 3× that = 15 min)

Set the staleness window to at least 3× the interval, or instances will be
evicted between beats and the pool will sit empty.

Retry shape is deliberately inverted: the steady interval is the *ceiling*, not
the floor. A failed heartbeat means eviction is approaching, so the sender
retries after `HEARTBEAT_RETRY_BASE_MS` (15 s) and doubles up to the steady
interval — quick recovery from a blip, no hammering during a long outage.
Failures are logged on the first attempt and every 10th thereafter.

## DP modes

- **`distilled`** (default): 41 MB, baked in, fully self-contained. ~383 ms/turn —
  judged acceptable against the 2 s per-call budget (§4.4).
- **`real`**: sub-ms/turn but needs the 3.2 GB `dp_v1.bin` bind-mounted (not baked):

  ```bash
  docker run --rm -p 50051:50051 \
      -e VARIANT=1v1 -e DP_MODE=real \
      -v /host/path/dp_v1.bin:/data/dp_v1.bin:ro \
      yams-ai:cpu
  ```

## Out of scope

Concurrent-load / replica-pool testing (§4.5 step 7) and proto-drift CI wiring
are deliberately deferred — see `16_ai_inference_server.md` §4.6.
