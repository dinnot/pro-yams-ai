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

# CPU libtorch .so's shipped alongside the binary.
export LD_LIBRARY_PATH="/app/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

echo "Starting ai_server: variant=${VARIANT} port=${PORT} dp_mode=${DP_MODE} device=${DEVICE}"

# exec so SIGINT/SIGTERM reach the process directly (main.cc's graceful-shutdown
# watcher relies on receiving the signal, not a shell wrapper swallowing it).
exec /app/ai_server \
    --variant "${VARIANT}" \
    --port "${PORT}" \
    --dp-mode "${DP_MODE}" \
    --device "${DEVICE}" \
    --checkpoint "${CHECKPOINT}" \
    --dp-distilled-artifacts "${DP_DISTILLED_ARTIFACTS}" \
    --dp-real-cache "${DP_REAL_CACHE}"
