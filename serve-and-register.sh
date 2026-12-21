#!/usr/bin/env bash
#
# serve-and-register.sh — start the local (GPU / real-DP) YamsAI servers and
# register them with the production pro-yams backend as the low-latency AI
# instances.
#
# It launches:
#   1. an SSH tunnel to the VPS, carrying three forwards:
#        reverse: VPS 127.0.0.1:60051  ->  this box 127.0.0.1:50051  (gRPC)
#        reverse: VPS 127.0.0.1:60052  ->  this box 127.0.0.1:50052  (gRPC)
#        forward: this box 127.0.0.1:18300  ->  VPS 127.0.0.1:18300  (heartbeat)
#   2. ai_server --variant 1v1  on :50051  (real DP mode, CUDA if available)
#   3. ai_server --variant 2v2  on :50052  (real DP mode, CUDA if available)
#
# Each server registers itself by POSTing to $BACKEND_URL/v1/ai/heartbeat,
# advertising 127.0.0.1:6005x (the VPS-side tunnel port), so the backend's
# AiClient adds them to its live pool. Because they run in *real* DP mode, the
# backend prefers them over the VPS's slow distilled instances and only falls
# back to distilled if this box goes away.
#
# The heartbeat rides the SSH tunnel (127.0.0.1:18300 -> the VPS's backend
# port) rather than the public https://proyams.com. Two reasons: it never
# touches Cloudflare, and -- more importantly -- it then shares a fate with the
# gRPC path it is advertising. Announcing "I am reachable" over a healthy
# public HTTPS path while the tunnel carrying the actual inference traffic is
# down is precisely the failure the registry exists to prevent. Instances that
# cannot open a tunnel should set BACKEND_URL=https://proyams.com explicitly.
#
# The tunnel is opened FIRST so the very first heartbeat (sent immediately at
# ai_server startup) has somewhere to land.
#
# Press Ctrl+C (or otherwise signal the script) to stop ALL THREE cleanly.
# If any one of the three exits on its own, the other two are torn down too.

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
AI_DIR="$HOME/pro_yams_ai"

# Shared secret the proyams.com backend requires on every heartbeat
# (AI_HEARTBEAT_SECRET; ai_server reads it from the environment). Kept outside
# the repo, readable only by you; the same value is in the VPS's ~/proyams.env.
HEARTBEAT_ENV="${HEARTBEAT_ENV:-$HOME/.config/pro-yams-ai/heartbeat.env}"
if [[ -r "$HEARTBEAT_ENV" ]]; then
  set -a; source "$HEARTBEAT_ENV"; set +a
else
  echo "[fleet] warning: $HEARTBEAT_ENV not found -- the backend will reject heartbeats without AI_HEARTBEAT_SECRET." >&2
fi
AI_BIN="$AI_DIR/build/src/ai_server/ai_server"
# Both variants serve Group P models (SS/LS poison-risk inputs): 1v1 tensor V6
# (dense-DP-only V3/V4 features + Group P) and 2v2 tensor V3. They need a server
# built with -DPRO_YAMS_POISON_1V1_EXPERIMENT=ON from the current source
# (build-serve-v6). Only this GPU/real-DP instance runs them; best.model (VPS
# fallback + offline export) stays on the older layouts.
AI_BIN_1V1="$AI_DIR/build-serve-v6/src/ai_server/ai_server"
CHECKPOINT_1V1="$HOME/pro-yams/models/weights/1v1/best-v6-dense"
AI_BIN_2V2="$AI_DIR/build-serve-v6/src/ai_server/ai_server"
CHECKPOINT_2V2="$HOME/pro-yams/models/weights/2v2/best-v3"
SSH_HOST="ovhvps"

# The pro-yams backend's own listen port on the VPS (nginx proxies :443 to it).
BACKEND_PORT=18300
# Local port forwarded to it over SSH. Heartbeats go here, not to the public
# hostname -- see the header. Override BACKEND_URL to bypass the tunnel.
LOCAL_BACKEND_PORT=18300
BACKEND_URL="${BACKEND_URL:-http://127.0.0.1:$LOCAL_BACKEND_PORT}"

# Local gRPC ports the servers bind on this box.
PORT_1V1=50051
PORT_2V2=50052

# VPS-loopback ports the reverse tunnel binds. These become the advertised
# endpoints and MUST NOT collide with the VPS's own local ai_server instances
# (which advertise 127.0.0.1:50051 / :50052).
RPORT_1V1=60051
RPORT_2V2=60052

INSTANCE_1V1="gpu-1v1"
INSTANCE_2V2="gpu-2v2"

# ---------------------------------------------------------------------------
# Teardown: kill everything we started, on any exit path.
# ---------------------------------------------------------------------------
pids=()

cleanup() {
  trap - EXIT INT TERM   # don't re-enter cleanup
  echo
  echo "[fleet] Shutting down..."
  for pid in "${pids[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  # Give them a second to exit gracefully, then hard-kill any stragglers.
  for _ in 1 2 3 4 5; do
    local alive=0
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    [[ "$alive" -eq 0 ]] && break
    sleep 0.4
  done
  for pid in "${pids[@]}"; do
    kill -9 "$pid" 2>/dev/null || true
  done
  echo "[fleet] All processes stopped."
}
trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
for bin in "$AI_BIN_1V1" "$AI_BIN_2V2"; do
  if [[ ! -x "$bin" ]]; then
    echo "[fleet] ai_server binary not found/executable at: $bin" >&2
    echo "[fleet] Build it first (see pro_yams_ai build docs)." >&2
    exit 1
  fi
done
for ckpt in "$CHECKPOINT_1V1" "$CHECKPOINT_2V2"; do
  if [[ ! -f "$ckpt.model" ]]; then
    echo "[fleet] checkpoint not found: $ckpt.model" >&2
    exit 1
  fi
done

for p in "$PORT_1V1" "$PORT_2V2"; do
  if ss -tln 2>/dev/null | grep -q ":$p "; then
    echo "[fleet] Port $p is already in use — an ai_server is likely already running." >&2
    echo "[fleet] Stop it first, e.g.:  pkill -f 'ai_server --variant'" >&2
    exit 1
  fi
done

# Only the tunnelled heartbeat needs this local port; an explicit BACKEND_URL
# override (e.g. the public host) skips the forward entirely.
tunnel_heartbeat=0
if [[ "$BACKEND_URL" == "http://127.0.0.1:$LOCAL_BACKEND_PORT" ]]; then
  tunnel_heartbeat=1
  if ss -tln 2>/dev/null | grep -q ":$LOCAL_BACKEND_PORT "; then
    echo "[fleet] Local port $LOCAL_BACKEND_PORT (heartbeat forward) is already in use." >&2
    echo "[fleet] Free it, or run with BACKEND_URL=https://proyams.com to skip the forward." >&2
    exit 1
  fi
fi

cd "$AI_DIR"

# ---------------------------------------------------------------------------
# SSH tunnel (opened first — the servers heartbeat through it immediately)
# ---------------------------------------------------------------------------
# -N: no remote command. ExitOnForwardFailure: fail loudly if the VPS-side
# ports are still bound from a previous run (rather than silently not
# forwarding). ServerAlive*: drop and exit if the link goes dead so cleanup
# fires. Default bind is the VPS loopback, which is exactly what the backend
# (a host process, not a container) dials.
#
# Binding the reverse forwards before the gRPC servers are listening is safe:
# ssh binds the VPS-side listener regardless, and nothing dials through until a
# heartbeat has advertised the endpoint anyway.
ssh_args=(-N
  -o ExitOnForwardFailure=yes
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
  -R "$RPORT_1V1:127.0.0.1:$PORT_1V1"
  -R "$RPORT_2V2:127.0.0.1:$PORT_2V2")
if [[ "$tunnel_heartbeat" -eq 1 ]]; then
  ssh_args+=(-L "$LOCAL_BACKEND_PORT:127.0.0.1:$BACKEND_PORT")
  echo "[fleet] Opening SSH tunnel to $SSH_HOST ($RPORT_1V1->$PORT_1V1, $RPORT_2V2->$PORT_2V2, heartbeat $LOCAL_BACKEND_PORT->$BACKEND_PORT)..."
else
  echo "[fleet] Opening SSH reverse tunnel to $SSH_HOST ($RPORT_1V1->$PORT_1V1, $RPORT_2V2->$PORT_2V2); heartbeat goes direct to $BACKEND_URL..."
fi
ssh "${ssh_args[@]}" "$SSH_HOST" &
pids+=($!)

# Let the forwards establish before the servers fire their startup heartbeat.
# A miss here is not fatal (the sender retries after ~15s) but costs the
# instance its place in the pool until then.
sleep 2

# ---------------------------------------------------------------------------
# 1v1 server
# ---------------------------------------------------------------------------
echo "[fleet] Starting 1v1 AI server on :$PORT_1V1 (real DP; advertising 127.0.0.1:$RPORT_1V1 as '$INSTANCE_1V1')..."
"$AI_BIN_1V1" --variant 1v1 --port "$PORT_1V1" \
  --checkpoint "$CHECKPOINT_1V1" \
  --backend-url "$BACKEND_URL" \
  --advertise-addr "127.0.0.1:$RPORT_1V1" \
  --instance-id "$INSTANCE_1V1" &
pids+=($!)

# ---------------------------------------------------------------------------
# 2v2 server
# ---------------------------------------------------------------------------
echo "[fleet] Starting 2v2 AI server on :$PORT_2V2 (real DP; advertising 127.0.0.1:$RPORT_2V2 as '$INSTANCE_2V2')..."
"$AI_BIN_2V2" --variant 2v2 --port "$PORT_2V2" \
  --checkpoint "$CHECKPOINT_2V2" \
  --backend-url "$BACKEND_URL" \
  --advertise-addr "127.0.0.1:$RPORT_2V2" \
  --instance-id "$INSTANCE_2V2" &
pids+=($!)

echo "[fleet] Up. Registered with $BACKEND_URL as '$INSTANCE_1V1' / '$INSTANCE_2V2' (dpMode=real)."
echo "[fleet] Verify from anywhere:  curl -s $BACKEND_URL/v1/ai/pools | jq"
echo "[fleet] Press Ctrl+C to stop everything."

# Block until ANY of the three exits, then let the trap tear down the rest.
wait -n || true
echo "[fleet] A process exited on its own — tearing down the rest."
