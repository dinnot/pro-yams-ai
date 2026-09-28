#!/usr/bin/env bash
# Stage the runtime data that gets baked into the ai_server image into
# deploy/assets/ (inside the Docker build context). These files live outside
# this repo -- in the sibling pro-yams checkout -- and Docker can only COPY
# from within the build context, so they must be copied in first.
#
# Run this once before `docker build` (or `docker compose build`):
#     deploy/stage-assets.sh [PRO_YAMS_DIR]
#
# What gets staged (small enough to bake; see 16_ai_inference_server.md step 8):
#   - best.model for each variant           (1.5 MB each)
#   - the 5-file distilled DP bundle         (41 MB total)
# The 3.2 GB real dp_v1.bin is NOT staged -- real mode bind-mounts it at runtime.
set -euo pipefail

PRO_YAMS_DIR="${1:-/home/sorin/pro-yams}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSETS_DIR="${SCRIPT_DIR}/assets"

SRC_WEIGHTS="${PRO_YAMS_DIR}/models/weights"
SRC_DPFEAT="${PRO_YAMS_DIR}/models/dp-features"

if [[ ! -d "${SRC_WEIGHTS}" || ! -d "${SRC_DPFEAT}" ]]; then
    echo "ERROR: expected model dirs not found under '${PRO_YAMS_DIR}'." >&2
    echo "       Pass the pro-yams checkout path: deploy/stage-assets.sh /path/to/pro-yams" >&2
    exit 1
fi

echo "Staging assets from ${PRO_YAMS_DIR} -> ${ASSETS_DIR}"
rm -rf "${ASSETS_DIR}"
mkdir -p "${ASSETS_DIR}/weights/1v1" "${ASSETS_DIR}/weights/2v2" "${ASSETS_DIR}/dp-features"

# best.model only -- alt1..alt3 are unused by this server (§4.3).
cp "${SRC_WEIGHTS}/1v1/best.model" "${ASSETS_DIR}/weights/1v1/best.model"
cp "${SRC_WEIGHTS}/2v2/best.model" "${ASSETS_DIR}/weights/2v2/best.model"
# Group P 2v2 model (tensor V3; needs only the small probability tables, so it
# runs in distilled mode). The entrypoint serves it for 2v2 when present.
if [[ -f "${SRC_WEIGHTS}/2v2/best-v3.model" ]]; then
    cp "${SRC_WEIGHTS}/2v2/best-v3.model" "${ASSETS_DIR}/weights/2v2/best-v3.model"
fi

# Group P 1v1 model (tensor V6 = 1424 inputs; the image is built with
# PRO_YAMS_POISON_1V1_EXPERIMENT). Its V3/V4 inputs need the section variances
# below, so it is only served when those are staged too (entrypoint).
if [[ -f "${SRC_WEIGHTS}/1v1/best-v6-dense.model" ]]; then
    cp "${SRC_WEIGHTS}/1v1/best-v6-dense.model" "${ASSETS_DIR}/weights/1v1/best-v6-dense.model"
fi

# Exactly the 5 files DistilledDpBackend opens (src/solver/dp_tables_distilled.cc);
# fixtures/logs/report are not needed at runtime.
for f in t1.dpml t4.dpml mid.q8 low.q8 patches.bin; do
    cp "${SRC_DPFEAT}/${f}" "${ASSETS_DIR}/dp-features/${f}"
done
# Optional variance artifacts (all three or none; DistilledDpBackend loads
# them when t5.dpml is present) for the 1v1 V6 model's risk/duel inputs.
if [[ -f "${SRC_DPFEAT}/t5.dpml" ]]; then
    for f in t5.dpml t5_patches.bin var.q8; do
        cp "${SRC_DPFEAT}/${f}" "${ASSETS_DIR}/dp-features/${f}"
    done
fi

echo "Staged:"
find "${ASSETS_DIR}" -type f -printf '  %p (%s bytes)\n'
echo "Done. Now run: docker build -f deploy/Dockerfile -t yams-ai:cpu ."
