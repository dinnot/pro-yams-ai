cmake_minimum_required(VERSION 3.24)

# CUDA is declared as a project language for the default (local/GPU) build, but
# there are no .cu/.cuh device sources in this tree -- libtorch's CUDA support
# is entirely in its prebuilt .so's. So a CPU-only deploy build can drop the
# CUDA language and avoid needing the nvcc toolchain at build time entirely
# (see 16_ai_inference_server.md step 8 / deploy/Dockerfile). Default ON keeps
# the local build byte-for-byte unchanged.
option(ENABLE_CUDA_LANG "Enable the CUDA language toolchain (nvcc). OFF for CPU-only deploy builds." ON)
if(ENABLE_CUDA_LANG)
  project(pro_yams_ai LANGUAGES CXX CUDA)
else()
  project(pro_yams_ai LANGUAGES CXX)
endif()

# CPU libtorch ships the c10/cuda/*.h headers but not the CUDA toolkit headers
# they #include, so any TU that pulls in c10/cuda/CUDAStream.h won't compile
# against it. The only such code reachable from the ai_server build is
# trainer.{h,cc}'s high-priority-training-stream optimization (guarded by this
# macro). Defined only in the CUDA build, so that path is unchanged locally;
# absent in the CPU deploy build, where the server never trains anyway.
# (self_play/coordinator.cc also uses CUDA streams but is not an ai_server
# dependency, so the CPU deploy build -- which builds only the ai_server target
# -- never compiles it.)
if(ENABLE_CUDA_LANG)
  add_compile_definitions(PRO_YAMS_CUDA_STREAMS)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Build type configuration
# ---------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -march=native bakes the build host's ISA into the binary, which SIGILLs on a
# different (older) deploy CPU. DEPLOY_PORTABLE swaps in a portable baseline for
# images/artifacts that must run off the build machine. Default OFF preserves
# local -march=native.
#
# The baseline is per-architecture -- -march=x86-64-v3 is not a flag aarch64 gcc
# accepts, so an ARM deploy build (e.g. the OCI Ampere A1 pool) fails at the
# first TU without this split:
#   x86_64  -> x86-64-v3   (Haswell/2013+, safe on any modern x86 server)
#   aarch64 -> armv8.2-a   (Neoverse N1/N2, Graviton2+, Ampere Altra -- i.e.
#                           every ARM server shape we might deploy on)
# There are no x86 intrinsics anywhere in the tree, so the sources themselves
# are architecture-neutral; only this flag needed to know the difference.
option(DEPLOY_PORTABLE "Use a portable ISA baseline instead of -march=native." OFF)
if(DEPLOY_PORTABLE)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(PRO_YAMS_ARCH_FLAG "-march=armv8.2-a")
  else()
    set(PRO_YAMS_ARCH_FLAG "-march=x86-64-v3")
  endif()
else()
  set(PRO_YAMS_ARCH_FLAG "-march=native")
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${PRO_YAMS_ARCH_FLAG} -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -fsanitize=address,undefined")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O2 -g ${PRO_YAMS_ARCH_FLAG} -DNDEBUG")

# ---------------------------------------------------------------------------
# libtorch integration
# ---------------------------------------------------------------------------
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(BUILD_TESTS "Build unit tests and benchmarks" ON)
option(PRO_YAMS_AUX_DUEL_EXPERIMENT "Store auxiliary terminal column targets in standard self-play replay" OFF)
if(PRO_YAMS_AUX_DUEL_EXPERIMENT)
  add_compile_definitions(PRO_YAMS_AUX_DUEL_EXPERIMENT)
endif()
option(PRO_YAMS_DP_RISK_EXPERIMENT "Enable experimental 1v1 V3 dense-DP risk inputs in the standard pipeline" OFF)
option(PRO_YAMS_POISON_1V1_EXPERIMENT "Append 1v1 V6 Group P poison risk after V4" OFF)
if(PRO_YAMS_POISON_1V1_EXPERIMENT)
  set(PRO_YAMS_DP_DUEL_EXPERIMENT ON CACHE BOOL "V6 requires V4" FORCE)
  add_compile_definitions(PRO_YAMS_POISON_1V1_EXPERIMENT)
endif()
option(PRO_YAMS_RACE_EXPERIMENT "Append Group R race/fine-threshold inputs (1v1 V7, 2v2 V4)" OFF)
if(PRO_YAMS_RACE_EXPERIMENT)
  if(NOT PRO_YAMS_POISON_1V1_EXPERIMENT)
    message(FATAL_ERROR "PRO_YAMS_RACE_EXPERIMENT requires PRO_YAMS_POISON_1V1_EXPERIMENT")
  endif()
  add_compile_definitions(PRO_YAMS_RACE_EXPERIMENT)
endif()
option(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT "Append V5 exact one-turn scoring flexibility" OFF)
if(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
  set(PRO_YAMS_DP_DUEL_EXPERIMENT ON CACHE BOOL "V5 requires V4" FORCE)
  add_compile_definitions(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
endif()
option(PRO_YAMS_DP_DUEL_EXPERIMENT "Append experimental 1v1 V4 integrated DP duel moments" OFF)
if(PRO_YAMS_DP_DUEL_EXPERIMENT)
  set(PRO_YAMS_DP_RISK_EXPERIMENT ON)
  add_compile_definitions(PRO_YAMS_DP_DUEL_EXPERIMENT)
endif()
if(PRO_YAMS_DP_RISK_EXPERIMENT)
  add_compile_definitions(PRO_YAMS_DP_RISK_EXPERIMENT)
endif()

# ---------------------------------------------------------------------------
# Subdirectories (libraries)
# ---------------------------------------------------------------------------
add_subdirectory(proto)
add_subdirectory(src/engine)
add_subdirectory(src/solver)
add_subdirectory(src/endgame)
add_subdirectory(src/model)
add_subdirectory(src/heuristic)
add_subdirectory(src/self_play)
add_subdirectory(src/training)
add_subdirectory(src/distil)
add_subdirectory(src/eval)
add_subdirectory(src/ui)
add_subdirectory(src/config)
add_subdirectory(src/tools)
add_subdirectory(src/ai_server)

# ---------------------------------------------------------------------------
# Main executable
# ---------------------------------------------------------------------------
add_executable(pro_yams_ai src/main.cpp)
target_link_libraries(pro_yams_ai
    PRIVATE engine solver model heuristic self_play training eval config
    PRIVATE ${TORCH_LIBRARIES}
)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
