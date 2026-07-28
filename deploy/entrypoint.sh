#!/usr/bin/env bash
# Entrypoint for the ai_server image: maps env vars -> ai_server flags so one
# image serves either variant / DP mode. All vars have deploy-sensible defaults.
#
#   VARIANT                1v1 | 2v2                      (default 1v1)
#   PORT                   listen port                    (default 50051)
#   DP_MODE                distilled | real               (default distilled)
#   DEVICE                 cpu | cuda | auto              (default cpu)
#   CHECKPOINT             checkpoint base path, NO .model suffix -- the loader
#                          appends .model itself (trainer.cc)
#                                      (default /app/models/weights/$VARIANT/best)
#   DP_DISTILLED_ARTIFACTS distilled bundle dir           (default /app/models/dp-features)
#   DP_REAL_CACHE          real dp_v1.bin path            (default /data/dp_v1.bin)
#   BACKEND_URL            pro-yams backend base URL for T63's heartbeat
#                          receiver, e.g. http://127.0.0.1:3000. Unset/empty
#                          disables the heartbeat thread entirely (default).
#   INSTANCE_ID            heartbeat instance identifier  (default: ADVERTISE_ADDR)
#   ADVERTISE_ADDR         dialable host:port other hosts should use to reach
#                          this instance's gRPC port (default 127.0.0.1:$PORT --
#                          only correct for same-host backend+pool; set
#                          explicitly for any other topology)
#   HEARTBEAT_INTERVAL_MS  heartbeat lease-renewal interval (default 300000 =
#                          5 min). The heartbeat is registration, not liveness
#                          -- the backend circuit-breaks dead instances on the
#                          gRPC path. Must stay under the backend's staleness
#                          window (AI_POOL_STALENESS_MS, default 3x this).
#   HEARTBEAT_RETRY_BASE_MS first retry delay after a failed heartbeat; doubles
#                          per consecutive failure, clamped to the interval
#                                                         (default 15000)
#
# For DP_MODE=real, bind-mount the 3.2 GB dp_v1.bin to DP_REAL_CACHE (e.g.
#   -v /host/dp_v1.bin:/data/dp_v1.bin:ro). distilled mode needs no mount.
set -euo pipefail

VARIANT="${VARIANT:-1v1}"
PORT="${PORT:-50051}"
DP_MODE="${DP_MODE:-distilled}"
DEVICE="${DEVICE:-cpu}"
# NB: base path without the .model suffix -- ModelTrainer's loader appends
# ".model" itself, so the baked file /app/models/weights/$VARIANT/best.model
# is addressed as .../best here.
CHECKPOINT="${CHECKPOINT:-/app/models/weights/${VARIANT}/best}"
DP_DISTILLED_ARTIFACTS="${DP_DISTILLED_ARTIFACTS:-/app/models/dp-features}"
DP_REAL_CACHE="${DP_REAL_CACHE:-/data/dp_v1.bin}"
BACKEND_URL="${BACKEND_URL:-}"
INSTANCE_ID="${INSTANCE_ID:-}"
ADVERTISE_ADDR="${ADVERTISE_ADDR:-}"
HEARTBEAT_INTERVAL_MS="${HEARTBEAT_INTERVAL_MS:-300000}"
HEARTBEAT_RETRY_BASE_MS="${HEARTBEAT_RETRY_BASE_MS:-15000}"

# CPU libtorch .so's shipped alongside the binary.
export LD_LIBRARY_PATH="/app/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

echo "Starting ai_server: variant=${VARIANT} port=${PORT} dp_mode=${DP_MODE} device=${DEVICE}" \
     "backend_url=${BACKEND_URL:-<heartbeat disabled>}"

# exec so SIGINT/SIGTERM reach the process directly (main.cc's graceful-shutdown
# watcher relies on receiving the signal, not a shell wrapper swallowing it).
args=(
    --variant "${VARIANT}"
    --port "${PORT}"
    --dp-mode "${DP_MODE}"
    --device "${DEVICE}"
    --checkpoint "${CHECKPOINT}"
    --dp-distilled-artifacts "${DP_DISTILLED_ARTIFACTS}"
    --dp-real-cache "${DP_REAL_CACHE}"
)
if [[ -n "${BACKEND_URL}" ]]; then
    args+=(--backend-url "${BACKEND_URL}" --heartbeat-interval-ms "${HEARTBEAT_INTERVAL_MS}")
    args+=(--heartbeat-retry-base-ms "${HEARTBEAT_RETRY_BASE_MS}")
    [[ -n "${INSTANCE_ID}" ]] && args+=(--instance-id "${INSTANCE_ID}")
    [[ -n "${ADVERTISE_ADDR}" ]] && args+=(--advertise-addr "${ADVERTISE_ADDR}")
fi

exec /app/ai_server "${args[@]}"
