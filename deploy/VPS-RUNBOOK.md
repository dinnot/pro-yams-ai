# proyams.com VPS — AI pool runbook

Concrete operational steps for the **live** deployment. [`DEPLOYMENT.md`](DEPLOYMENT.md)
explains the design and the general options; this file is the copy-pasteable
procedure for this specific fleet, plus the things that cost time to rediscover.

---

## 1. What runs where

| Piece | Where | Detail |
|---|---|---|
| `pro-yams` backend | VPS, pm2 process `proyams` | Listens on **18300**; nginx proxies `proyams.com` → it |
| AI pool 1v1 / 2v2 | VPS, Docker `yams-ai-yams-{1v1,2v2}-1` | Image `yams-ai:cpu`, **distilled** DP, bound to `127.0.0.1:50051` / `:50052` |
| AI pool 1v1 / 2v2 (fast) | **Local GPU box**, `serve-and-register.sh` | **real** DP + CUDA, reached via SSH reverse tunnel on VPS `127.0.0.1:60051` / `:60052` |
| Database | **MongoDB Atlas** | URI in `~/proyams.env` on the VPS — *not* the VPS's local `mongod` |

SSH host alias: `ovhvps` (user `debian`). ~3.7 GB RAM, ~47 GB free disk.

The backend routes by preferring `dpMode: real`, so traffic goes to the GPU box
when it is up and falls back to the VPS's distilled containers when it is not.
Instances are discovered only via heartbeat registration — there is **no static
endpoint config**.

---

## 2. The two deploy paths are independent

**This is the thing to remember.** They share nothing:

| Change | How it ships |
|---|---|
| `pro-yams` backend / web | `git push origin main` → GitHub Actions (self-hosted runner) → `pnpm -r build` + `pm2 restart proyams` |
| `pro_yams_ai` → **AI containers** | **Manual.** §3 below. Nothing automatic touches them. |

Pushing `pro-yams` does **not** rebuild or restart the AI containers. An image
can sit unchanged for weeks while the backend deploys daily — check
`docker images yams-ai` and compare against your `ai_server` commit date before
assuming a change is live.

There is **no source checkout on the VPS** — only
`/home/debian/yams-ai/docker-compose.yml`. The image is built locally and
transferred (`DEPLOYMENT.md` §4.3 option A).

---

## 3. Updating the AI containers

Run everything from the `pro_yams_ai` repo root on the build machine.

### 3.1 Stage assets and check what you're about to ship

The image bakes `best.model` for both variants plus the 41 MB distilled DP
bundle. `stage-assets.sh` copies them from the sibling `pro-yams` checkout.

```bash
deploy/stage-assets.sh          # or: deploy/stage-assets.sh /path/to/pro-yams
```

**Diff the assets before rebuilding.** Re-staging silently picks up whatever
models are currently in `pro-yams`, so a code-only change can accidentally ship
a different model:

```bash
md5sum deploy/assets/weights/*/best.model \
       /home/sorin/pro-yams/models/weights/*/best.model
```

If the model *is* meant to change, say so in the commit — it is a much bigger
behavioural change than anything in `ai_server` itself.

### 3.2 Build and verify locally

```bash
docker build -f deploy/Dockerfile -t yams-ai:cpu .        # ~650 MB

# Confirm the change you care about is actually in the image, e.g.:
docker run --rm --entrypoint sh yams-ai:cpu -c 'grep -n HEARTBEAT /app/entrypoint.sh'
```

### 3.3 Tag the current image as a rollback point — before overwriting

`docker load` overwrites the `yams-ai:cpu` tag and leaves the old image
**dangling**, where any `docker image prune` destroys it. Tag it first:

```bash
ssh ovhvps 'docker tag yams-ai:cpu yams-ai:prev-$(date +%Y%m%d)'
```

### 3.4 Transfer and recreate

```bash
docker save yams-ai:cpu | gzip -1 | ssh ovhvps 'gunzip | docker load'

# Re-verify on the VPS, then recreate both pools.
ssh ovhvps 'docker run --rm --entrypoint sh yams-ai:cpu -c "grep -n HEARTBEAT_INTERVAL_MS= /app/entrypoint.sh"'
ssh ovhvps 'cd /home/debian/yams-ai && docker compose up -d'
```

Running containers keep their existing image until `compose up -d`, so the
transfer itself causes no service impact — safe to do ahead of a restart window.

### 3.4b Switching to the single-process layout (2026-09-28)

`deploy/docker-compose.vps.yml` replaces the two services with one (`VARIANT=both`: 1v1 and 2v2
from one `ai_server` process, same ports/advertise addresses/instance ids). Copy it over the VPS file
(keep a backup) and recreate, removing the old containers:

```bash
ssh ovhvps 'cp /home/debian/yams-ai/docker-compose.yml /home/debian/yams-ai/docker-compose.yml.two-services'
scp deploy/docker-compose.vps.yml ovhvps:/home/debian/yams-ai/docker-compose.yml
ssh ovhvps 'cd /home/debian/yams-ai && docker compose up -d --remove-orphans'
```

Rollback of the layout: restore `docker-compose.yml.two-services` and `up -d --remove-orphans`.

### 3.4c 1v1 V6 (Group P) on the VPS (2026-09-28)

The image is built with `-DPRO_YAMS_POISON_1V1_EXPERIMENT=ON` (1v1 tensor V6,
1424 inputs). `stage-assets.sh` also bakes `1v1/best-v6-dense.model` and the
DP variance artifacts (`t5.dpml`, `t5_patches.bin`, `var.q8`); the entrypoint
serves V6 for 1v1 whenever both are present, else falls back to `1v1/best`.
Older narrower checkpoints still load (prefix slicing). Measured: same decisions
as a native V6 distilled server (0/2,110 differ), 98.5% agreement with real DP,
49.3% H2H vs real DP over 1000 games; container ~140-210 MiB.
Rollback to the pre-V6 image: `yams-ai:prev-20260928-v1`.

### 3.5 Rollback

```bash
ssh ovhvps 'docker tag yams-ai:prev-YYYYMMDD yams-ai:cpu && cd /home/debian/yams-ai && docker compose up -d'
```

Keep the previous tag until the new containers have seen a day of real traffic,
then `docker rmi yams-ai:prev-YYYYMMDD` (~1 GB).

---

## 4. Verifying a deploy

```bash
# 1. Containers up, both ports listening. Do NOT rely on the logs here (§5).
ssh ovhvps 'docker ps --format "{{.Names}}\t{{.Image}}\t{{.Status}}"; ss -tln | grep -E ":5005[12]"'

# 2. All four instances registered (2 VPS distilled + 2 GPU real).
curl -s https://proyams.com/v1/ai/pools | python3 -m json.tool

# 3. Registry persisted (survives the next pm2 restart).
ssh ovhvps 'URI=$(grep -h "^MONGODB_URI=" ~/proyams.env | head -1 | cut -d= -f2-); \
  mongosh --quiet "$URI" --eval "db.aiInstances.find({},{_id:0}).forEach(printjson)"'

# 4. Backend booted cleanly (proves Mongo connectivity).
ssh ovhvps 'pm2 logs proyams --lines 300 --nostream | grep -a "Index setup"'
```

**End-to-end gRPC smoke test.** Ports are VPS-loopback only, so forward them
(use local ports that don't collide with your own running `ai_server`):

```bash
ssh -f -N -L 50151:127.0.0.1:50051 -L 50152:127.0.0.1:50052 ovhvps
```

Then call it with `@proyams/ai-client` from a script placed **inside**
`pro-yams/packages/ai-client/` (a script in `/tmp` cannot resolve the workspace
package). Build a request with `cells` = `[-1] * 156` for 1v1 or `* 312` for
2v2, `coefficients: [8,10,12,14,16,18]`, `dice: [1,2,3,4,5]`, `rollsLeft: 2`.

Expected distilled-mode latency on this VPS: **~4.6 s (1v1)**, **~9.2 s (2v2)** —
slow but inside the backend's 20 s deadline (`AI_CLIENT_TIMEOUT_MS`). Tear the
tunnel down afterwards: `pkill -f "L 50151:127.0.0.1:50051"`.

---

## 5. Gotchas that have already cost time

**A container that looks hung is probably fine.** `ai_server`'s `std::cout` is
block-buffered when stdout isn't a TTY, so `docker logs` shows only the
entrypoint's `echo` line — the listen address and the `Heartbeat: registering
with …` line never appear. Check `ss -tln` and `docker stats` instead of waiting
for a log line. Heartbeat *failures* do show up: those go to `std::cerr`, which
is unbuffered.

**`mongosh proyams` on the VPS is the wrong database.** The backend uses Atlas.
The VPS's local `mongod` belongs to a different app (`kartingdatasrv`) and has no
`proyams` database, so it returns empty results that look like an application
bug. Always read the URI out of `~/proyams.env` (§4 step 3).

**`pm2 logs … | grep` needs `-a`.** pm2's log file trips grep's binary-file
detection and you get `binary file matches` instead of output.

**Heartbeat interval and staleness window are coupled.** `ai_server` renews its
registration lease every `HEARTBEAT_INTERVAL_MS` (5 min); the backend evicts
after `AI_POOL_STALENESS_MS` (default 3× `AI_HEARTBEAT_INTERVAL_MS` = 15 min).
Raising the sender's interval without raising the backend's window empties the
pool entirely — the symptom is every game silently falling back to the greedy
heuristic. Change both together, `ai_server` first.

**Diagnosing an outage from heartbeat logs.** `502` = Cloudflare reached nginx
but the backend was down; `521` = Cloudflare could not open TCP to the origin at
all; `no response` = the client got nothing. That progression, especially
alongside an SSH `ServerAliveInterval` timeout, means the VPS or the network to
it — not rate limiting. Cloudflare rate limiting is `429`, or `403` with error
1015.

---

## 6. The GPU box (`serve-and-register.sh`)

Started from the local machine, not the VPS. It opens one SSH connection
carrying three forwards — two reverse (gRPC: VPS `60051`/`60052` → local
`50051`/`50052`) and one forward (heartbeat: local `18300` → VPS `18300`) — then
starts both `ai_server` processes in real-DP mode.

The heartbeat deliberately rides the tunnel rather than `https://proyams.com`, so
that it shares a fate with the gRPC path it advertises: announcing "I am
reachable" over healthy public HTTPS while the tunnel is down is exactly the
failure the registry exists to prevent. Instances that cannot open a tunnel set
`BACKEND_URL=https://proyams.com` — the public endpoint stays open for that.

`Ctrl+C` tears down all three; if any one dies the others follow.
