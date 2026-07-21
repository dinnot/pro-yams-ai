# ai_server_lib — request/decision/service glue for the YamsAI gRPC service
# (16_ai_inference_server.md). Kept as a library separate from the
# executable (main.cc) so tests/ai_server can link the request/decision
# logic without needing a real gRPC server or DistilledDpBackend/libtorch
# device setup.
add_library(ai_server_lib STATIC
    request_builder.cc
    decision_adapter.cc
    ai_service.cc
)
target_include_directories(ai_server_lib PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(ai_server_lib PUBLIC engine solver model ai_proto ${TORCH_LIBRARIES})

# ai_server — the actual gRPC server binary (main.cc: flag parsing, dual
# DP-table-mode setup mirroring dp_latency_bench.cc, checkpoint loading,
# grpc::ServerBuilder startup with graceful SIGINT/SIGTERM shutdown).
add_executable(ai_server main.cc)
# engine/tensor.cc calls solver/dp_eval.cc functions, and (unlike simpler
# targets) the exact position engine.a gets re-scanned from here depends on
# which OTHER static lib member first pulls in tensor.cc.o -- a single fixed
# ordering isn't reliably robust across CMake's transitive link-list
# flattening for this many static libs. --start-group/--end-group makes ld
# re-scan the whole set until nothing new resolves, which is robust
# regardless of member-pull order (the standard fix for circular static-lib
# dependencies).
target_link_libraries(ai_server PRIVATE
    -Wl,--start-group
    engine solver ai_server_lib dp_tables_distilled ai_proto
    -Wl,--end-group
    httplib::httplib
    nlohmann_json::nlohmann_json
)
