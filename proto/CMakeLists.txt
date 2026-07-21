# Vendored copy of pro-yams/proto/ai.proto (see 16_ai_inference_server.md §3).
# This is a manual sync point, not a submodule -- nothing detects drift
# automatically; see tools/check_proto_drift.sh.
#
# Ubuntu's libgrpc++-dev ships a proper gRPCConfig.cmake/gRPCTargets.cmake
# (confirmed present at /usr/lib/x86_64-linux-gnu/cmake/grpc/), so gRPC::grpc++
# is a trustworthy imported target. libprotobuf-dev does NOT ship its own
# CMake config, so find_package(Protobuf) falls back to CMake's bundled
# FindProtobuf module -- that gives ${Protobuf_LIBRARIES}/${Protobuf_INCLUDE_DIRS}
# variables reliably, but not necessarily a protobuf::protoc imported
# executable target, so protoc/grpc_cpp_plugin are located via find_program
# instead of assuming such targets exist.
#
# libtorch's own CMake (Caffe2Config.cmake, pulled in by the top-level
# find_package(Torch REQUIRED)) runs find_package(Protobuf) internally first
# and caches ITS bundled static libprotobuf 3.13.0 -- version-mismatched
# against the system protoc (3.21.12) that generates our .pb.cc files, which
# would silently link against an ABI-incompatible protobuf runtime. Force the
# cache to the system package (matching protoc's version) before searching.
#
# Second, related problem: libtorch also ships its OWN bundled protobuf
# HEADERS under its single big -isystem include tree
# (<libtorch>/include/google/protobuf/*, still the old 3.13.0 API -- no
# GetOwningArena/ClassData/etc). Any translation unit that includes both
# <torch/torch.h> and our generated ai.pb.h (unavoidable -- the service needs
# both protobuf messages and libtorch inference) resolves
# `#include <google/protobuf/...>` against whichever -I/-isystem entry comes
# first; libtorch's entry wins over a literal "/usr/include" because CMake
# recognizes "/usr/include" as an implicit default system directory and
# silently drops it from the explicit flag list entirely (so "order it
# first" isn't actionable -- it never appears as a flag to order). Symlink
# the real system headers into the build tree under a non-default-looking
# path so CMake treats it as a normal explicit include dir instead of
# stripping it, and target_include_directories(... BEFORE ...) can then
# genuinely put it ahead of libtorch's copy for any consumer.
set(SYSTEM_PROTOBUF_INCLUDE_SHIM ${CMAKE_BINARY_DIR}/system_protobuf_include)
file(MAKE_DIRECTORY ${SYSTEM_PROTOBUF_INCLUDE_SHIM})
if(NOT EXISTS ${SYSTEM_PROTOBUF_INCLUDE_SHIM}/google)
    file(CREATE_LINK /usr/include/google ${SYSTEM_PROTOBUF_INCLUDE_SHIM}/google SYMBOLIC)
endif()

set(Protobuf_INCLUDE_DIR /usr/include CACHE PATH "" FORCE)
set(Protobuf_LIBRARY /usr/lib/x86_64-linux-gnu/libprotobuf.so CACHE FILEPATH "" FORCE)
set(Protobuf_LIBRARY_DEBUG /usr/lib/x86_64-linux-gnu/libprotobuf.so CACHE FILEPATH "" FORCE)
set(Protobuf_LIBRARY_RELEASE /usr/lib/x86_64-linux-gnu/libprotobuf.so CACHE FILEPATH "" FORCE)
set(Protobuf_PROTOC_EXECUTABLE /usr/bin/protoc CACHE FILEPATH "" FORCE)
unset(Protobuf_PROTOC_LIBRARY_DEBUG CACHE)
unset(Protobuf_PROTOC_LIBRARY_RELEASE CACHE)
unset(Protobuf_LITE_LIBRARY_DEBUG CACHE)
unset(Protobuf_LITE_LIBRARY_RELEASE CACHE)
find_package(Protobuf REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_program(PROTOC_EXE protoc REQUIRED)
find_program(GRPC_CPP_PLUGIN_EXE grpc_cpp_plugin REQUIRED)

set(AI_PROTO_FILE ${CMAKE_CURRENT_SOURCE_DIR}/ai.proto)
set(AI_PROTO_GENDIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${AI_PROTO_GENDIR})

set(AI_PROTO_PB_CC ${AI_PROTO_GENDIR}/ai.pb.cc)
set(AI_PROTO_PB_H ${AI_PROTO_GENDIR}/ai.pb.h)
set(AI_PROTO_GRPC_CC ${AI_PROTO_GENDIR}/ai.grpc.pb.cc)
set(AI_PROTO_GRPC_H ${AI_PROTO_GENDIR}/ai.grpc.pb.h)

add_custom_command(
    OUTPUT ${AI_PROTO_PB_CC} ${AI_PROTO_PB_H} ${AI_PROTO_GRPC_CC} ${AI_PROTO_GRPC_H}
    COMMAND ${PROTOC_EXE}
            --cpp_out=${AI_PROTO_GENDIR}
            --grpc_out=${AI_PROTO_GENDIR}
            --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN_EXE}
            -I ${CMAKE_CURRENT_SOURCE_DIR}
            ${AI_PROTO_FILE}
    DEPENDS ${AI_PROTO_FILE}
    COMMENT "Generating gRPC/Protobuf C++ stubs from ai.proto"
    VERBATIM
)

add_library(ai_proto STATIC ${AI_PROTO_PB_CC} ${AI_PROTO_GRPC_CC})
# This machine has GCC 13 installed alongside a newer default GCC; GCC 13's
# own bundled libstdc++.so (older, missing CXXABI_1.3.15 -- confirmed via
# readelf) shadows the system libstdc++.so.6.0.35 in `-lstdc++`'s -L search
# order, since there's no /usr/lib/x86_64-linux-gnu/libstdc++.so dev-symlink
# to short-circuit that search first. libprotobuf.so needs symbols only the
# newer one has, causing an "undefined reference" from INSIDE libprotobuf.so
# at link time. Link the runtime .so.6 by explicit full path to bypass the
# search entirely, rather than fight -lstdc++ resolution order.
target_link_libraries(ai_proto PUBLIC gRPC::grpc++ ${Protobuf_LIBRARIES}
                                       /usr/lib/x86_64-linux-gnu/libstdc++.so.6)
# BEFORE so this wins the header-search race against libtorch's bundled,
# older protobuf headers for any consumer that also links torch (see the
# shim comment above) -- PUBLIC so it propagates to every consumer.
target_include_directories(ai_proto BEFORE PUBLIC ${AI_PROTO_GENDIR} ${SYSTEM_PROTOBUF_INCLUDE_SHIM})
