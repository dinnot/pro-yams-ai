#!/usr/bin/env bash
# check_proto_drift.sh -- verify proto/ai.proto (vendored verbatim from
# pro-yams/proto/ai.proto, per 16_ai_inference_server.md §3) hasn't drifted
# from its upstream source. No shared build/CI between the two repos, so
# this is a manual sync point with nothing else detecting drift automatically.
#
# Usage:
#   tools/check_proto_drift.sh [path-to-pro-yams-repo]
#
# Defaults to ../pro-yams if no path is given (this repo and pro-yams are
# expected to be sibling checkouts, matching this machine's layout).
#
# Exits non-zero (and prints a diff) if the two files differ.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENDORED="${REPO_ROOT}/proto/ai.proto"

PRO_YAMS_DIR="${1:-${REPO_ROOT}/../pro-yams}"
UPSTREAM="${PRO_YAMS_DIR}/proto/ai.proto"

if [[ ! -f "${VENDORED}" ]]; then
    echo "error: vendored copy not found: ${VENDORED}" >&2
    exit 2
fi
if [[ ! -f "${UPSTREAM}" ]]; then
    echo "error: upstream file not found: ${UPSTREAM}" >&2
    echo "       pass the pro-yams repo path explicitly if it isn't a sibling checkout" >&2
    exit 2
fi

if diff -u "${UPSTREAM}" "${VENDORED}" >/tmp/ai_proto_drift.diff 2>&1; then
    echo "OK: proto/ai.proto matches ${UPSTREAM}"
    exit 0
else
    echo "DRIFT DETECTED: proto/ai.proto differs from ${UPSTREAM}" >&2
    cat /tmp/ai_proto_drift.diff >&2
    exit 1
fi
