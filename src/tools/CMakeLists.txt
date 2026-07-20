# Golden test corpus generator.
#
# Deliberately depends on ONLY the engine + heuristic (+ its solver) libraries,
# never libtorch. This keeps the generator a small, fast, standalone binary that
# can regenerate the entire corpus with a single command. The heuristic bot
# supplies the "strong/realistic" action policy without dragging in the NN stack.
#
# nlohmann_json::nlohmann_json is made available by src/ui (added before this
# subdirectory in the top-level CMakeLists.txt).
add_executable(golden_gen golden_gen.cc)
target_link_libraries(golden_gen PRIVATE engine heuristic solver nlohmann_json::nlohmann_json)
target_include_directories(golden_gen PRIVATE ${CMAKE_SOURCE_DIR}/src)

# dp_distill_duel — one-off experiment tool: same NN checkpoint plays itself
# with real vs. distilled DP tables to measure the resulting game-strength gap.
add_executable(dp_distill_duel dp_distill_duel.cc)
target_link_libraries(dp_distill_duel PRIVATE eval model solver engine ${TORCH_LIBRARIES})
target_include_directories(dp_distill_duel PRIVATE ${CMAKE_SOURCE_DIR}/src)

# dp_latency_bench — one-off experiment tool: per-turn wall-clock latency of
# real dense DP tables vs. the distilled backend evaluated live, CPU vs GPU.
add_executable(dp_latency_bench dp_latency_bench.cc)
# Order matters here: engine/tensor.cc calls solver/dp_eval.cc functions, so
# engine must be scanned before solver on the link line (see the top-level
# pro_yams_ai executable's "engine solver ..." order, which this mirrors) —
# ld resolves static-archive cross-references in a single left-to-right pass.
target_link_libraries(dp_latency_bench PRIVATE dp_tables_distilled engine solver model ${TORCH_LIBRARIES})
target_include_directories(dp_latency_bench PRIVATE ${CMAKE_SOURCE_DIR}/src)
