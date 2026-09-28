# ============================================================================
# ai_server (YamsAI gRPC inference server) -- CPU-only deploy image.
# See 16_ai_inference_server.md step 8 and the deploy plan.
#
# CPU-only by design: §2.2 measured real-CPU at 888 us/turn (p99 2.3-8.4 ms),
# ~40-90x under the 2 s per-call budget, and InferenceEngine serializes
# inference behind a mutex -- so GPU buys nothing here while costing ~5.5 GB of
# CUDA libs and a driver dependency. The repo's local CUDA build is untouched.
#
# Base MUST be ubuntu:26.04: the binary links the exact SONAMEs that release
# ships -- absl 20260107, grpc 1.51, protobuf 3.21. A different base drifts them.
#
# Build (from repo root, after staging assets):
#     deploy/stage-assets.sh
#     docker build -f deploy/Dockerfile -t yams-ai:cpu .
# ============================================================================

# ---------------------------------------------------------------------------
# Stage 1: builder
# ---------------------------------------------------------------------------
FROM ubuntu:26.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        curl \
        ca-certificates \
        unzip \
        libgrpc++-dev \
        libgrpc-dev \
        protobuf-compiler-grpc \
        libprotobuf-dev \
        libabsl-dev \
    && rm -rf /var/lib/apt/lists/*

# CPU libtorch (cxx11 ABI, shared-with-deps -- bundles its own MKL/OpenMP .so's).
# Default: 2.7.1 stable CPU. The local build used 2.8.0 *nightly* (dev20250320),
# which is long pruned from the download index and has no stable-release zip;
# 2.7.1 is the newest stable libtorch published and is one minor behind, so its
# C++ API and the checkpoint archive format both stay compatible with our
# 2.8-nightly-saved .model files (verified by the image smoke test loading
# best.model). Override for a different version:
#     docker build --build-arg LIBTORCH_URL=... .
#
# ARCHITECTURE SPLIT. PyTorch publishes a standalone libtorch zip for Linux
# x86_64 only -- the sole ARM zips on download.pytorch.org are macOS
# (libtorch-macos-arm64-*). For linux/arm64 the same libtorch is instead carried
# inside the manylinux_2_28_aarch64 *wheel*, which we unpack into the identical
# {lib,include,share} layout that TorchConfig.cmake / CMAKE_PREFIX_PATH expect.
# Verified for 2.7.1+cpu aarch64:
#   - TorchConfig.cmake sets -D_GLIBCXX_USE_CXX11_ABI=1, matching the apt-built
#     gRPC/protobuf/absl above (an ABI=0 wheel would fail to link against them).
#   - libtorch_cpu.so carries DT_RPATH [$ORIGIN:$ORIGIN/../../torch.libs] and
#     NEEDs the auditwheel-vendored, hash-suffixed libopenblasp/libarm_compute/
#     libgomp from the sibling `torch.libs/` dir. Flattening those into lib/
#     satisfies them via $ORIGIN -- which matters because DT_RPATH is searched
#     *before* LD_LIBRARY_PATH, so the runtime stage's flat /app/lib copy (and
#     the entrypoint's LD_LIBRARY_PATH) keeps working unchanged on both arches.
ARG TARGETARCH
ARG LIBTORCH_VERSION=2.7.1
ARG LIBTORCH_URL=https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcpu.zip
ARG LIBTORCH_WHEEL_URL=https://download.pytorch.org/whl/cpu/torch-2.7.1%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl
RUN set -eux; \
    if [ "${TARGETARCH}" = "arm64" ]; then \
        curl -fSL "${LIBTORCH_WHEEL_URL}" -o /tmp/torch.whl; \
        unzip -q /tmp/torch.whl -d /tmp/wheel; \
        mkdir -p /opt/libtorch-cpu; \
        mv /tmp/wheel/torch/lib     /opt/libtorch-cpu/lib; \
        mv /tmp/wheel/torch/include /opt/libtorch-cpu/include; \
        mv /tmp/wheel/torch/share   /opt/libtorch-cpu/share; \
        cp -a /tmp/wheel/torch.libs/. /opt/libtorch-cpu/lib/; \
        rm -rf /tmp/torch.whl /tmp/wheel; \
    else \
        curl -fSL "${LIBTORCH_URL}" -o /tmp/libtorch.zip; \
        unzip -q /tmp/libtorch.zip -d /opt; \
        mv /opt/libtorch /opt/libtorch-cpu; \
        rm /tmp/libtorch.zip; \
    fi; \
    test -f /opt/libtorch-cpu/share/cmake/Torch/TorchConfig.cmake

WORKDIR /src
COPY . /src

# CPU-only, portable ISA, no CUDA toolchain, no tests. Build only ai_server.
# CMAKE_POLICY_VERSION_MINIMUM=3.5: Ubuntu 26.04 ships CMake 4.2, which dropped
# compatibility with cmake_minimum_required(<3.5); a FetchContent dep (yaml-cpp,
# pulled transitively when the top-level lists configure every subdir) still
# declares an ancient minimum. This is CMake's own suggested escape hatch.
RUN cmake -B build-cpu -S . \
        -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_CUDA_LANG=OFF \
        -DDEPLOY_PORTABLE=ON \
        -DPRO_YAMS_POISON_1V1_EXPERIMENT=ON \
        -DBUILD_TESTS=OFF \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
        -DCMAKE_PREFIX_PATH=/opt/libtorch-cpu \
    && cmake --build build-cpu --target ai_server -j"$(nproc)"

# ---------------------------------------------------------------------------
# Stage 2: runtime
# ---------------------------------------------------------------------------
FROM ubuntu:26.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

# Runtime-only shared libs the binary links (apt resolves their transitive deps,
# e.g. libgrpc29t64/libupb/libaddress_sorting come in with libgrpc++). Names
# carry Ubuntu's t64 suffix; pinned to the 26.04 versions the binary was built
# against. If a name drifts, apt fails loudly here -- adjust to match the base.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgrpc++1.51t64 \
        libprotobuf32t64 \
        libabsl20260107 \
        libgomp1 \
        libstdc++6 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Binary + CPU libtorch shared libs (resolved via LD_LIBRARY_PATH in entrypoint).
COPY --from=builder /src/build-cpu/src/ai_server/ai_server /app/ai_server
COPY --from=builder /opt/libtorch-cpu/lib/*.so* /app/lib/

# Baked runtime data (staged by deploy/stage-assets.sh into deploy/assets/).
# best.model per variant (1.5 MB) + the 41 MB distilled DP bundle. The 3.2 GB
# real dp_v1.bin is NOT baked -- real mode bind-mounts it at /data (see compose).
COPY deploy/assets/weights/    /app/models/weights/
COPY deploy/assets/dp-features/ /app/models/dp-features/

COPY deploy/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# 1v1 pool default; override PORT/VARIANT per container (see entrypoint/compose).
EXPOSE 50051
ENTRYPOINT ["/app/entrypoint.sh"]
