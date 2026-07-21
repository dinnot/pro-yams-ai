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
