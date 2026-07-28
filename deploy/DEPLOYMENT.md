# YamsAI Inference Server — Deployment & Operations Guide

This document explains **what the AI inference server is**, the deployment
decisions behind it, and step-by-step instructions to **run it locally** and to
**deploy it on a VPS**.

For a terse command reference see [`README.md`](README.md). For the design/spec
see [`../16_ai_inference_server.md`](../16_ai_inference_server.md).

---

## 1. What this is

`ai_server` is a gRPC service (`proyams.ai.YamsAI/GetAction`) that wraps this
repo's existing decision stack — engine, solver, DP tables, tensor builder, and
the trained value network — behind the contract the `pro-yams` game backend
already calls. Each request carries a full board snapshot; the server returns one
action (a `Reroll` with a hold mask, or a `Place` at column/row). It is
**stateless per call** — the backend is the sole source of game state.

One process serves exactly one game **variant** (`1v1` or `2v2`), loading only
that variant's `best.model`. You run two processes ("pools"), one per variant,
and point the backend's `endpoints1v1` / `endpoints2v2` config at them.

### Key components

| Path | Role |
|------|------|
| `src/ai_server/` | request builder, single-decision adapter, `GetAction` service, `main.cc` |
| `proto/ai.proto` | vendored copy of the wire contract (+ CMake codegen) |
| `deploy/` | Dockerfile, entrypoint, compose, asset staging, docs (this file) |

---

## 2. Deployment decisions (the "why")

**Why not a single self-contained binary?** The 717 KB binary dynamically links
libtorch, gRPC, protobuf, and absl — none of which static-link cleanly (CUDA
can't at all), and its build-time RUNPATH points at absolute host paths. A truly
portable single file isn't achievable, so the deliverable is a **Docker image**.

**Why CPU-only libtorch?** The benchmark in `16_ai_inference_server.md` §2.2 puts
real-tables inference at **888 µs/turn** on CPU (p99 2.3–8.4 ms) — 40–90× under
the backend's 2 s per-call budget — and inference is serialized behind a mutex,
so a GPU adds ~5.5 GB of CUDA libraries and a driver dependency for no
operational gain. CPU-only drops the image from multi-GB to **651 MB** and lets
it run on any plain VPS with no GPU.

> Your **local GPU build is untouched.** The CPU path is a separate build used
> only for the image; `build/src/ai_server/ai_server --device cuda` still works.

**Why `ubuntu:26.04` as the image base?** The binary links exact library SONAMEs
(absl `20260107`, grpc `1.51`, protobuf `3.21`) that this Ubuntu release ships. A
different base would drift them. The container carries its own copies, so the
**VPS host distro does not matter** — only that it can run Docker.

### DP-table modes (operator's choice at startup)

| Mode | Footprint | Latency/turn | How it's provided |
|------|-----------|--------------|-------------------|
| `distilled` (default) | 41 MB, **baked into the image** | ~0.4–1 s | self-contained, no mounts |
| `real` | 3.2 GB `dp_v1.bin` | **4–9 ms/call** | bind-mounted at runtime |

Both produce **identical decisions** (verified). `distilled` is fully
self-contained and comfortably within budget; `real` is ~100–250× faster per call
if you can ship the 3.2 GB file and give the box ~4 GB RAM.

### Source changes that made the CPU build possible

All three keep the local CUDA build byte-for-byte identical:

1. **`CMakeLists.txt`** — `ENABLE_CUDA_LANG` (OFF drops the unused CUDA language
   so the image needs no `nvcc`) and `DEPLOY_PORTABLE` (`-march=x86-64-v3`
   instead of `-march=native`, so the binary won't `SIGILL` on a different CPU).
2. **`src/model/trainer.{h,cc}`** — the `c10::cuda` high-priority training-stream
   optimization is gated behind `PRO_YAMS_CUDA_STREAMS` (defined only in the CUDA
   build); CPU libtorch ships the `c10/cuda/*.h` headers but not the CUDA toolkit
   headers they include.
3. **`src/model/trainer.cc`** — `load_from` now maps checkpoints to CPU on read,
   so a CUDA-saved `.model` loads under CPU libtorch (`model_->to(device_)` still
   lands it on the target device). This makes checkpoints device-portable.

---

## 3. Running locally

### 3.1 Local native build (development / GPU)

This is the normal repo build; it uses your local libtorch and can run on GPU.

```bash
cmake -B build -S . -DCMAKE_PREFIX_PATH=/home/sorin/dev/libs/libtorch
cmake --build build --target ai_server -j"$(nproc)"

# 1v1 pool, real DP tables, GPU if available:
./build/src/ai_server/ai_server \
    --variant 1v1 --port 50051 --device cuda --dp-mode real \
    --checkpoint /home/sorin/pro-yams/models/weights/1v1/best \
    --dp-real-cache cache/dp_tables/dp_v1.bin
```

Flags: `--variant {1v1|2v2}`, `--port`, `--device {auto|cpu|cuda}`, `--dp-mode
{real|distilled}`, `--checkpoint <base-path-without-.model>`, `--dp-real-cache
<file>`, `--dp-distilled-artifacts <dir>`. `Ctrl+C` shuts down gracefully.

### 3.2 Local Docker (the deploy image, on your machine)

This is exactly what runs on a VPS — good for verifying before you ship.

```bash
# One-time: stage the baked data (best.model + 41 MB distilled bundle) from the
# sibling pro-yams checkout into deploy/assets/ (gitignored).
deploy/stage-assets.sh                    # or: deploy/stage-assets.sh /path/to/pro-yams

# Build the image.
docker build -f deploy/Dockerfile -t yams-ai:cpu .

# Run both pools (1v1:50051, 2v2:50052).
docker compose -f deploy/docker-compose.yml up --build
```

Single pool without compose:

```bash
docker run --rm -p 50051:50051 -e VARIANT=1v1 yams-ai:cpu
```

Real DP mode (mount the 3.2 GB cache read-only):

```bash
docker run --rm -p 50551:50551 \
    -e VARIANT=1v1 -e PORT=50551 -e DP_MODE=real \
    -v "$PWD/cache/dp_tables/dp_v1.bin:/data/dp_v1.bin:ro" \
    yams-ai:cpu
```

### 3.3 Smoke-testing a running server

No gRPC reflection is registered, so `grpcurl` needs the proto file; or use a
tiny Python client:

```bash
python3 -m venv /tmp/grpcvenv && /tmp/grpcvenv/bin/pip install grpcio grpcio-tools
/tmp/grpcvenv/bin/python -m grpc_tools.protoc -Iproto \
    --python_out=/tmp --grpc_python_out=/tmp proto/ai.proto
# then, in a script that imports the generated ai_pb2 / ai_pb2_grpc from /tmp:
#   stub.GetAction(ActionRequest(variant=ONE_V_ONE, cells=[-1]*156,
#       coefficients=[8,10,12,14,16,18], current_player=0,
#       dice=[1,2,3,4,5], rolls_left=2))
# A healthy 1v1 server returns a Place or Reroll in well under 2 s.
```

(`cells` length is `players × 6 × 13` → 156 for 1v1, 312 for 2v2; coefficients
are 6 values from `{8,10,12,14,16,18}`; dice are 5 sorted values 1–6.)

---

## 4. Deploying on a VPS

The image is self-contained, so the VPS only needs **Docker** — its own OS/glibc
is irrelevant. Below assumes a fresh Ubuntu/Debian VPS; adapt package steps for
other distros.

### 4.1 Sizing

- **CPU:** 2+ vCPUs comfortably serve both pools; inference is CPU-bound and
  serialized per model. `x86-64-v3` (Haswell/2013+) is required by the portable
  build — any modern VPS qualifies; very old/exotic CPUs do not.
- **RAM:** distilled mode ≈ a few hundred MB per pool. **Real mode needs ~4 GB**
  (the 3.2 GB table is mmap'd and pages in on demand).
- **Disk:** ~1.5 GB for the image; **+3.2 GB per** `dp_v1.bin` if using real mode.

### 4.2 Install Docker on the VPS

```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"   # log out/in so the group applies
```

### 4.3 Get the image onto the VPS — pick one

**Option A — transfer a locally-built image (no registry needed):**

```bash
# On your machine (after building yams-ai:cpu):
docker save yams-ai:cpu | gzip | ssh user@VPS 'gunzip | docker load'
```

**Option B — build on the VPS:** copy the repo + run `deploy/stage-assets.sh`
(needs the `pro-yams` model files present) and `docker build` there. Heavier —
the builder stage downloads CPU libtorch and compiles the tree.

**Option C — a container registry (GHCR / Docker Hub):** tag and push from your
machine, `docker pull` on the VPS. Best if you deploy often.

```bash
docker tag yams-ai:cpu ghcr.io/<you>/yams-ai:cpu
docker push ghcr.io/<you>/yams-ai:cpu          # after `docker login ghcr.io`
# on the VPS: docker pull ghcr.io/<you>/yams-ai:cpu
```

### 4.4 Run it (durably)

Copy `deploy/docker-compose.yml` to the VPS and start it. `restart:
unless-stopped` (already set) makes both pools survive reboots once the Docker
service is enabled (`sudo systemctl enable docker`).

```bash
docker compose -f docker-compose.yml up -d       # 1v1:50051, 2v2:50052
docker compose -f docker-compose.yml logs -f     # watch startup / requests
docker compose -f docker-compose.yml ps          # health
```

For **real mode** on the VPS: copy `dp_v1.bin` up (`scp`/`rsync`), then in each
service set `DP_MODE: "real"` and uncomment the volume mount pointing at its
absolute path on the VPS (the commented block is already in the compose file).

### 4.5 Networking & security — important

The server speaks **plaintext gRPC** (`InsecureServerCredentials`) with no
authentication. **Do not expose ports 50051/50052 to the public internet.**
Choose one:

- **Same host / private network (recommended):** run the `pro-yams` backend and
  these pools on the same VPS or the same private VPC network, and bind the pools
  to the private interface only — e.g. change the compose port mapping to
  `"127.0.0.1:50051:50051"` (localhost) or a private IP. The backend then points
  `endpoints1v1` at `127.0.0.1:50051` (or the private address).
- **Firewall allow-list:** if the backend is on another host, restrict the ports
  to that host's IP only:
  ```bash
  sudo ufw default deny incoming && sudo ufw allow OpenSSH
  sudo ufw allow from <BACKEND_IP> to any port 50051 proto tcp
  sudo ufw allow from <BACKEND_IP> to any port 50052 proto tcp
  sudo ufw enable
  ```
- **TLS:** if traffic must cross an untrusted network, terminate TLS in front
  (e.g. an nginx/Envoy gRPC proxy) rather than exposing the plaintext port.

### 4.6 Connecting the backend

There is nothing to configure on the backend side. Each instance **registers
itself**: set `BACKEND_URL` (and `ADVERTISE_ADDR`, if the backend isn't on this
host) and `ai_server` POSTs to `$BACKEND_URL/v1/ai/heartbeat`, which puts it in
the backend's pool. See [`README.md`](README.md)'s "Heartbeat" section for the
interval/staleness pairing — those two numbers must move together.

The backend has no static endpoint list to fall back on, so an instance that
never heartbeats is invisible to it.

> **Running the actual proyams.com deployment?** See
> [`VPS-RUNBOOK.md`](VPS-RUNBOOK.md) for the concrete procedure — what runs
> where, the image update/rollback steps, the verification checklist, and the
> gotchas. This section is the general case.

---

## 5. Operations

- **Logs:** `docker compose logs -f` (or `docker logs <container>`). Startup
  prints the DP mode, the loaded checkpoint + `input_size`, and the listen
  address. Note C++ stdout is block-buffered when not attached to a TTY, so
  startup lines may appear only after the buffer flushes.
- **Update the model / code:** rebuild or re-pull the image, then
  `docker compose up -d` (recreates containers). Checkpoints are baked in, so a
  new `best.model` means re-running `stage-assets.sh` + rebuild (or mount weights
  as a volume if you prefer runtime swaps).
- **Config knobs (env → flag):** `VARIANT`, `PORT`, `DP_MODE`, `DEVICE`,
  `CHECKPOINT`, `DP_DISTILLED_ARTIFACTS`, `DP_REAL_CACHE` — see
  [`README.md`](README.md) for the table and defaults.
- **Graceful shutdown:** `docker stop` / `compose down` sends `SIGTERM`; the
  server drains and exits 0.

## 6. Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| Container exits, log ends at `failed to load checkpoint … No such file` | `CHECKPOINT` must be the base path **without** `.model` (the loader appends it). |
| `Illegal instruction` on start | VPS CPU older than `x86-64-v3`. Rebuild without `-DDEPLOY_PORTABLE=ON` targeting a lower baseline, or use a newer VPS. |
| Startup very slow in `real` mode | Normal — the 3.2 GB table pages in on first use; ensure the box has ~4 GB RAM. |
| Backend can't connect | Check firewall/port binding (§4.5) and that the pool for that variant is listening (`docker compose ps`). |
| `docker build` fails at libtorch download | The pinned CPU libtorch URL changed; override `--build-arg LIBTORCH_URL=<zip>` (see Dockerfile). |

## 7. Not included (deferred)

Per `16_ai_inference_server.md` §4.6: concurrent-load / replica-pool testing, and
CI wiring for the proto-drift check (`tools/check_proto_drift.sh`). These need
real target-QPS and CI context.
