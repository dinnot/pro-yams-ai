#!/usr/bin/env bash
# Entrypoint for the ai_server image: maps env vars -> ai_server flags so one
# image serves either variant / DP mode. All vars have deploy-sensible defaults.
#
#   VARIANT                1v1 | 2v2 | both               (default 1v1)
#                          both = one process serving both variants (shared
#                          libtorch runtime + DP bundle, ~half the memory of two
#                          containers), each on its own port with its own
#                          checkpoint, advertise address, instance id and
#                          heartbeat. Uses the *_1V1 / *_2V2 variables below;
#                          PORT / CHECKPOINT / INSTANCE_ID / ADVERTISE_ADDR apply
#                          to single-variant mode only.
#   PORT_1V1, PORT_2V2     (both) listen ports            (default 50051, 50052)
#   CHECKPOINT_1V1         (both) default /app/models/weights/1v1/best-v6-dense when
#                          it and the DP variance artifacts are baked, else .../1v1/best
#   CHECKPOINT_2V2         (both) default /app/models/weights/2v2/best-v3 when baked,
#                          else /app/models/weights/2v2/best
#   ADVERTISE_ADDR_1V1/_2V2, INSTANCE_ID_1V1/_2V2  (both) per-variant heartbeat identity
#   DP_CURVE_CACHE         distilled mode: exact upper-MLP curve cache, curves per
#                          table (default 4096, ~5 MB max; 0 disables)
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
DP_CURVE_CACHE="${DP_CURVE_CACHE:-4096}"
PORT_1V1="${PORT_1V1:-50051}"
PORT_2V2="${PORT_2V2:-50052}"
if [[ -z "${CHECKPOINT_1V1:-}" ]]; then
    if [[ -f /app/models/weights/1v1/best-v6-dense.model && -f "${DP_DISTILLED_ARTIFACTS}/t5.dpml" ]]; then
        CHECKPOINT_1V1=/app/models/weights/1v1/best-v6-dense
    else CHECKPOINT_1V1=/app/models/weights/1v1/best; fi
fi
if [[ -z "${CHECKPOINT_2V2:-}" ]]; then
    if [[ -f /app/models/weights/2v2/best-v3.model ]]; then CHECKPOINT_2V2=/app/models/weights/2v2/best-v3
    else CHECKPOINT_2V2=/app/models/weights/2v2/best; fi
fi
ADVERTISE_ADDR_1V1="${ADVERTISE_ADDR_1V1:-}"
ADVERTISE_ADDR_2V2="${ADVERTISE_ADDR_2V2:-}"
INSTANCE_ID_1V1="${INSTANCE_ID_1V1:-}"
INSTANCE_ID_2V2="${INSTANCE_ID_2V2:-}"

# CPU libtorch .so's shipped alongside the binary.
export LD_LIBRARY_PATH="/app/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

echo "Starting ai_server: variant=${VARIANT} port=${PORT} dp_mode=${DP_MODE} device=${DEVICE}" \
     "backend_url=${BACKEND_URL:-<heartbeat disabled>}"

# exec so SIGINT/SIGTERM reach the process directly (main.cc's graceful-shutdown
# watcher relies on receiving the signal, not a shell wrapper swallowing it).
args=(
    --variant "${VARIANT}"
    --dp-mode "${DP_MODE}"
    --device "${DEVICE}"
    --dp-distilled-artifacts "${DP_DISTILLED_ARTIFACTS}"
    --dp-real-cache "${DP_REAL_CACHE}"
    --dp-curve-cache "${DP_CURVE_CACHE}"
)
if [[ "${VARIANT}" == "both" ]]; then
    args+=(--port-1v1 "${PORT_1V1}" --port-2v2 "${PORT_2V2}")
    args+=(--checkpoint-1v1 "${CHECKPOINT_1V1}" --checkpoint-2v2 "${CHECKPOINT_2V2}")
    echo "  both: 1v1 :${PORT_1V1} ${CHECKPOINT_1V1} | 2v2 :${PORT_2V2} ${CHECKPOINT_2V2}"
else
    args+=(--port "${PORT}" --checkpoint "${CHECKPOINT}")
fi
if [[ -n "${BACKEND_URL}" ]]; then
    args+=(--backend-url "${BACKEND_URL}" --heartbeat-interval-ms "${HEARTBEAT_INTERVAL_MS}")
    args+=(--heartbeat-retry-base-ms "${HEARTBEAT_RETRY_BASE_MS}")
    if [[ "${VARIANT}" == "both" ]]; then
        [[ -n "${INSTANCE_ID_1V1}" ]] && args+=(--instance-id-1v1 "${INSTANCE_ID_1V1}")
        [[ -n "${INSTANCE_ID_2V2}" ]] && args+=(--instance-id-2v2 "${INSTANCE_ID_2V2}")
        [[ -n "${ADVERTISE_ADDR_1V1}" ]] && args+=(--advertise-addr-1v1 "${ADVERTISE_ADDR_1V1}")
        [[ -n "${ADVERTISE_ADDR_2V2}" ]] && args+=(--advertise-addr-2v2 "${ADVERTISE_ADDR_2V2}")
    else
        [[ -n "${INSTANCE_ID}" ]] && args+=(--instance-id "${INSTANCE_ID}")
        [[ -n "${ADVERTISE_ADDR}" ]] && args+=(--advertise-addr "${ADVERTISE_ADDR}")
    fi
fi

exec /app/ai_server "${args[@]}"
