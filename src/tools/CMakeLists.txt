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

# Function-preserving MLP expansion for an isolated capacity experiment.
add_executable(expand_mlp_1v1 expand_mlp_1v1.cc)
add_executable(add_column_residual_1v1 add_column_residual_1v1.cc)
target_link_libraries(add_column_residual_1v1 PRIVATE model engine nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(add_column_residual_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(expand_mlp_1v1 PRIVATE model nlohmann_json::nlohmann_json)
target_include_directories(expand_mlp_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

# tensor_fixture_gen — T58 (pro-yams TS tensor port) validation fixture
# generator. Same dependency shape as golden_gen (no libtorch): plays games
# with a heuristic/random policy mix and records generate_tensor() output at
# each afterstate, using the real DP table cache as ground truth.
add_executable(tensor_fixture_gen tensor_fixture_gen.cc)
target_link_libraries(tensor_fixture_gen PRIVATE engine heuristic solver nlohmann_json::nlohmann_json)
# Same generator, but able to use the distilled DP bundle (--dp-distilled DIR),
# for exact parity checks of the TS port's DP groups.
add_executable(tensor_fixture_gen_distilled tensor_fixture_gen.cc)
target_compile_definitions(tensor_fixture_gen_distilled PRIVATE FIXTURE_DISTILLED)
target_link_libraries(tensor_fixture_gen_distilled PRIVATE dp_tables_distilled engine heuristic solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(tensor_fixture_gen_distilled PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_include_directories(tensor_fixture_gen PRIVATE ${CMAKE_SOURCE_DIR}/src)

# onnx_export_dump — T59 (pro-yams on-device offline AI) export bridge, C++
# side. LibTorch has no C++ torch.onnx.export equivalent, so this dumps a
# loaded checkpoint's named parameters + a validation set of (input, output)
# forward-pass pairs; a Python script reconstructs the equivalent nn.Module,
# verifies parity against the dump, then calls torch.onnx.export.
add_executable(onnx_export_dump onnx_export_dump.cc)
target_link_libraries(onnx_export_dump PRIVATE model nlohmann_json::nlohmann_json)
target_include_directories(onnx_export_dump PRIVATE ${CMAKE_SOURCE_DIR}/src)

# prob_tables_dump — T58 support data: dumps the fixed T=1 slice of
# ProbabilityTables' compound arrays that tensor.cc's Group C feature reads,
# as a small static lookup table for the TS port (avoids re-deriving the
# underlying dice-roll combinatorics in TypeScript).
add_executable(prob_tables_dump prob_tables_dump.cc)
target_link_libraries(prob_tables_dump PRIVATE engine solver nlohmann_json::nlohmann_json)
target_include_directories(prob_tables_dump PRIVATE ${CMAKE_SOURCE_DIR}/src)

# dp_distill_duel — one-off experiment tool: same NN checkpoint plays itself
# with real vs. distilled DP tables to measure the resulting game-strength gap.
add_executable(dp_distill_duel dp_distill_duel.cc)
target_link_libraries(dp_distill_duel PRIVATE eval model solver engine ${TORCH_LIBRARIES})
target_include_directories(dp_distill_duel PRIVATE ${CMAKE_SOURCE_DIR}/src)

# capacity_probe — one-off experiment tool: freezes a replay-buffer snapshot
# into a stationary supervised dataset and trains several hidden widths on it
# with an identical batch sequence, to separate "the net is capacity-bound"
# from "self-play loss is flat because the target keeps moving". Needs only the
# model library — it never runs self-play and never writes a checkpoint, so it
# cannot perturb a training run in progress.
add_executable(capacity_probe capacity_probe.cc)
target_link_libraries(capacity_probe PRIVATE model ${TORCH_LIBRARIES})
target_include_directories(capacity_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)

# selfplay_buffer_gen — companion to capacity_probe: replays an older checkpoint
# (prefix-sliced input, via versioned_nn_play_turn) while recording afterstate
# tensors at the CURRENT layout, so a newly-added feature group can be priced on
# on-distribution states. Same engine-before-solver link order as
# dp_latency_bench — engine/tensor.cc calls into solver/dp_eval.cc.
add_executable(selfplay_buffer_gen selfplay_buffer_gen.cc)
target_link_libraries(selfplay_buffer_gen PRIVATE eval engine solver model ${TORCH_LIBRARIES})
target_include_directories(selfplay_buffer_gen PRIVATE ${CMAKE_SOURCE_DIR}/src)

# dp_latency_bench — one-off experiment tool: per-turn wall-clock latency of
# real dense DP tables vs. the distilled backend evaluated live, CPU vs GPU.
add_executable(dp_latency_bench dp_latency_bench.cc)
# Order matters here: engine/tensor.cc calls solver/dp_eval.cc functions, so
# engine must be scanned before solver on the link line (see the top-level
# pro_yams_ai executable's "engine solver ..." order, which this mirrors) —
# ld resolves static-archive cross-references in a single left-to-right pass.
target_link_libraries(dp_latency_bench PRIVATE dp_tables_distilled engine solver model ${TORCH_LIBRARIES})
target_include_directories(dp_latency_bench PRIVATE ${CMAKE_SOURCE_DIR}/src)

# dp_cache_profile — distilled-DP decision profile (calls, repeats, time share)
# and exact-memoisation check/speed-up via solver/dp_tables_caching.h.
add_executable(dp_cache_profile dp_cache_profile.cc)
target_link_libraries(dp_cache_profile PRIVATE dp_tables_distilled engine solver model ${TORCH_LIBRARIES})
target_include_directories(dp_cache_profile PRIVATE ${CMAKE_SOURCE_DIR}/src)

# mem_probe — resident memory per startup stage of a distilled-mode process.
add_executable(mem_probe mem_probe.cc)
target_link_libraries(mem_probe PRIVATE dp_tables_distilled engine solver model ${TORCH_LIBRARIES})
target_include_directories(mem_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)

# dp_t5_probe — one-off experiment tool: samples the dense upper-variance table
# (dp_t5) so its compressibility can be assessed offline, before committing to a
# distillation pipeline + DPDistilledBackend interface change for it.
add_executable(dp_t5_probe dp_t5_probe.cc)
target_link_libraries(dp_t5_probe PRIVATE engine heuristic solver)
target_include_directories(dp_t5_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)

# feature_ablation — one-off experiment tool: is a tensor feature group actually
# being used? Reports learned weight magnitude for the group's input columns and
# the shift in predicted win probability when the group is zeroed on real
# afterstates. Meaningful because an append-only warm start begins with those
# columns weighted exactly zero.
add_executable(feature_ablation feature_ablation.cc)
target_link_libraries(feature_ablation PRIVATE model engine ${TORCH_LIBRARIES})
target_include_directories(feature_ablation PRIVATE ${CMAKE_SOURCE_DIR}/src)

# rollout_calibration — one-off experiment tool: measures how far the value
# head's predictions sit from Monte Carlo ground truth, with the binomial
# sampling noise debiased out, and decomposes the training loss into
# irreducible outcome entropy vs remaining model error. Answers whether a loss
# plateau is a saturated predictor or unrealised headroom -- something neither
# self-play loss nor a calibration check can distinguish.
add_executable(rollout_calibration rollout_calibration.cc)
target_link_libraries(rollout_calibration PRIVATE eval engine solver model ${TORCH_LIBRARIES})
target_include_directories(rollout_calibration PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Exact-tail pilot tools are isolated executables. They do not add a mode to
# the production/self-play binaries and cannot overwrite the baseline unless
# explicitly pointed at a new output directory.
add_executable(endgame_exact_bench endgame_exact_bench.cc)
target_link_libraries(endgame_exact_bench PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_exact_bench PRIVATE ${CMAKE_SOURCE_DIR}/src)

# Same source, 2v2 instantiation. The endgame solver is templated; the tools
# pick their variant at build time rather than dispatching at runtime.
add_executable(endgame_exact_bench_2v2 endgame_exact_bench.cc)
target_compile_definitions(endgame_exact_bench_2v2 PRIVATE PRO_YAMS_ENDGAME_2V2)
target_link_libraries(endgame_exact_bench_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_exact_bench_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_exact_gen endgame_exact_gen.cc)
target_link_libraries(endgame_exact_gen PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_exact_gen PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_midgame_calibration endgame_midgame_calibration.cc)
target_link_libraries(endgame_midgame_calibration PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_midgame_calibration PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_sweep endgame_sweep.cc)
target_link_libraries(endgame_sweep PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_sweep PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_shell_eval endgame_shell_eval.cc)
target_link_libraries(endgame_shell_eval PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_shell_eval PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_propagate endgame_propagate.cc)
target_link_libraries(endgame_propagate PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_propagate PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_backup_gen endgame_backup_gen.cc)
target_link_libraries(endgame_backup_gen PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_backup_gen PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_backup_probe endgame_backup_probe.cc)
target_link_libraries(endgame_backup_probe PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_backup_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_identifiability endgame_identifiability.cc)
target_link_libraries(endgame_identifiability PRIVATE
    endgame engine solver nlohmann_json::nlohmann_json
)
target_include_directories(endgame_identifiability PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_corpus_prep endgame_corpus_prep.cc)
target_link_libraries(endgame_corpus_prep PRIVATE
    endgame engine solver nlohmann_json::nlohmann_json
)
target_include_directories(endgame_corpus_prep PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_exact_train endgame_exact_train.cc)
target_link_libraries(endgame_exact_train PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_exact_train PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_decided_probe endgame_decided_probe.cc)
target_link_libraries(endgame_decided_probe PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_decided_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)

# 2v2 endgame experiment: generator writes a POD position file consumed by the
# 2v2 sweep. Both are built for Yams2v2 so the board layout is shared.
add_executable(endgame_gen_2v2 endgame_gen_2v2.cc)
target_link_libraries(endgame_gen_2v2 PRIVATE
    endgame eval model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_gen_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_sweep_2v2 endgame_sweep_2v2.cc)
target_link_libraries(endgame_sweep_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_sweep_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(backup_quality_2v2 backup_quality_2v2.cc)
target_link_libraries(backup_quality_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(backup_quality_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_verify_2v2 endgame_verify_2v2.cc)
target_link_libraries(endgame_verify_2v2 PRIVATE
    model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json ${TORCH_LIBRARIES}
)
target_include_directories(endgame_verify_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(tensor_equiv_2v2 tensor_equiv_2v2.cc)
target_link_libraries(tensor_equiv_2v2 PRIVATE endgame engine solver)
target_include_directories(tensor_equiv_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(vstar_consistency_2v2 vstar_consistency_2v2.cc)
target_link_libraries(vstar_consistency_2v2 PRIVATE endgame engine solver)
target_include_directories(vstar_consistency_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(backup_identity_2v2 backup_identity_2v2.cc)
target_link_libraries(backup_identity_2v2 PRIVATE endgame engine solver)
target_include_directories(backup_identity_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(batchfp_probe batchfp_probe.cc)
target_link_libraries(batchfp_probe PRIVATE model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(batchfp_probe PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(search_headroom_2v2 search_headroom_2v2.cc)
target_link_libraries(search_headroom_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(search_headroom_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_policy_regret_2v2 endgame_policy_regret_2v2.cc)
target_include_directories(endgame_policy_regret_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(endgame_policy_regret_1v1 endgame_policy_regret_1v1.cc)
target_link_libraries(endgame_policy_regret_1v1 PRIVATE endgame engine solver nlohmann_json::nlohmann_json)
target_include_directories(endgame_policy_regret_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(error_decomposition_2v2 error_decomposition_2v2.cc)
target_link_libraries(error_decomposition_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(error_decomposition_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(search_vs_exact_2v2 search_vs_exact_2v2.cc)
target_link_libraries(search_vs_exact_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(search_vs_exact_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(ensemble_regret_2v2 ensemble_regret_2v2.cc)
target_link_libraries(ensemble_regret_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(ensemble_regret_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(model_soup_2v2 model_soup_2v2.cc)
target_link_libraries(model_soup_2v2 PRIVATE
    endgame model engine solver yaml-cpp::yaml-cpp nlohmann_json::nlohmann_json
    ${TORCH_LIBRARIES}
)
target_include_directories(model_soup_2v2 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(model_soup_1v1 model_soup_2v2.cc)
target_compile_definitions(model_soup_1v1 PRIVATE MODEL_SOUP_1V1)
target_link_libraries(model_soup_1v1 PRIVATE model engine solver yaml-cpp::yaml-cpp ${TORCH_LIBRARIES})
target_include_directories(model_soup_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(policy_match_1v1 policy_match_1v1.cc)
target_link_libraries(policy_match_1v1 PRIVATE eval model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(policy_match_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(target_ab_1v1 target_ab_1v1.cc)
target_link_libraries(target_ab_1v1 PRIVATE self_play model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(target_ab_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(model_logit_scale_1v1 model_logit_scale_1v1.cc)
target_link_libraries(model_logit_scale_1v1 PRIVATE model engine solver ${TORCH_LIBRARIES})
target_include_directories(model_logit_scale_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(final_placement_match_1v1 policy_match_1v1.cc)
target_compile_definitions(final_placement_match_1v1 PRIVATE FINAL_PLACEMENT_SEARCH)
target_link_libraries(final_placement_match_1v1 PRIVATE eval model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(final_placement_match_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(branch_rollout_1v1 branch_rollout_1v1.cc)
target_link_libraries(branch_rollout_1v1 PRIVATE model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(branch_rollout_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(branch_rollout_turn_coupled_1v1 branch_rollout_1v1.cc)
target_compile_definitions(branch_rollout_turn_coupled_1v1 PRIVATE TURN_COUPLED_ROLLOUT)
target_link_libraries(branch_rollout_turn_coupled_1v1 PRIVATE model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(branch_rollout_turn_coupled_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(train_midgame_branches_1v1 train_midgame_branches_1v1.cc)
target_link_libraries(train_midgame_branches_1v1 PRIVATE model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(train_midgame_branches_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(export_dp_risk_1v1 export_dp_risk_1v1.cc)
target_link_libraries(export_dp_risk_1v1 PRIVATE engine solver nlohmann_json::nlohmann_json)
target_include_directories(export_dp_risk_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(export_dp_risk_states_1v1 export_dp_risk_states_1v1.cc)
target_link_libraries(export_dp_risk_states_1v1 PRIVATE engine solver nlohmann_json::nlohmann_json)
target_include_directories(export_dp_risk_states_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

if(PRO_YAMS_DP_RISK_EXPERIMENT AND NOT PRO_YAMS_DP_DUEL_EXPERIMENT)
  add_executable(verify_dp_risk_v3 verify_dp_risk_v3.cc)
  target_link_libraries(verify_dp_risk_v3 PRIVATE engine solver)
  target_include_directories(verify_dp_risk_v3 PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()

# Reads the V4 1v1 layout only, so it cannot be built with wider inputs.
if(PRO_YAMS_DP_DUEL_EXPERIMENT AND NOT PRO_YAMS_POISON_1V1_EXPERIMENT)
  add_executable(export_dp_duel_1v1 export_dp_duel_1v1.cc)
  target_link_libraries(export_dp_duel_1v1 PRIVATE engine solver nlohmann_json::nlohmann_json)
  target_include_directories(export_dp_duel_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()

add_executable(add_margin_distribution_1v1 add_margin_distribution_1v1.cc)
target_link_libraries(add_margin_distribution_1v1 PRIVATE model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
target_include_directories(add_margin_distribution_1v1 PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(capture_midgame_roots_1v1 capture_midgame_roots_1v1.cc)
target_compile_definitions(capture_midgame_roots_1v1 PRIVATE FINAL_PLACEMENT_SEARCH)
target_link_libraries(capture_midgame_roots_1v1 PRIVATE model eval solver heuristic engine nlohmann_json::nlohmann_json)
add_executable(branch_rollout_broad_1v1 branch_rollout_broad_1v1.cc)
target_compile_definitions(branch_rollout_broad_1v1 PRIVATE TURN_COUPLED_ROLLOUT)
target_link_libraries(branch_rollout_broad_1v1 PRIVATE model eval solver heuristic engine nlohmann_json::nlohmann_json)
add_executable(train_midgame_pairs_1v1 train_midgame_pairs_1v1.cc)
target_link_libraries(train_midgame_pairs_1v1 PRIVATE model solver engine nlohmann_json::nlohmann_json)

# Duplicate-seed paired matches (tools/policy_match_paired.cc), both variants.
foreach(variant 1v1 2v2)
    add_executable(policy_match_paired_${variant} ${CMAKE_SOURCE_DIR}/tools/policy_match_paired.cc)
    target_link_libraries(policy_match_paired_${variant} PRIVATE eval model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
    target_include_directories(policy_match_paired_${variant} PRIVATE ${CMAKE_SOURCE_DIR}/src)
endforeach()
target_compile_definitions(policy_match_paired_2v2 PRIVATE PAIRED_MATCH_2V2)

# Round-robin tournaments on the paired engine (tools/tournament_paired.cc), both variants.
foreach(variant 1v1 2v2)
    add_executable(tournament_paired_${variant} ${CMAKE_SOURCE_DIR}/tools/tournament_paired.cc)
    target_link_libraries(tournament_paired_${variant} PRIVATE eval heuristic model engine solver nlohmann_json::nlohmann_json ${TORCH_LIBRARIES})
    target_include_directories(tournament_paired_${variant} PRIVATE ${CMAKE_SOURCE_DIR}/src)
endforeach()
target_compile_definitions(tournament_paired_2v2 PRIVATE PAIRED_MATCH_2V2)

# batch_tensor_check — generate_tensor_batch vs apply_placement + generate_tensor
# at real mid-game positions (every afterstate request, every turn).
add_executable(batch_tensor_check batch_tensor_check.cc)
target_link_libraries(batch_tensor_check PRIVATE engine heuristic solver)
target_include_directories(batch_tensor_check PRIVATE ${CMAKE_SOURCE_DIR}/src)

if(PRO_YAMS_RACE_EXPERIMENT)
  add_executable(race_dump race_dump.cc)
  target_link_libraries(race_dump PRIVATE engine heuristic solver)
  target_include_directories(race_dump PRIVATE ${CMAKE_SOURCE_DIR}/src)
endif()
