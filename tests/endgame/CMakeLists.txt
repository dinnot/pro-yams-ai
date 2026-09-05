add_executable(endgame_tests
    corpus_test.cc
    decided_bound_test.cc
    exact_solver_test.cc
    pooled_inference_test.cc
    chosen_path_equivalence_test.cc
    exact_solver_2v2_oracle_test.cc
    endgame_sampling_test.cc
    position_file_2v2_test.cc
    policy_attribution_test.cc
)
# engine's tensor implementation uses solver DP helpers, while solver also
# depends on engine. Rescan the two static archives for this tensor test.
target_link_libraries(endgame_tests PRIVATE
    endgame
    model
    "$<LINK_GROUP:RESCAN,solver,engine>"
    gtest_main
    ${TORCH_LIBRARIES}
)
target_include_directories(endgame_tests PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME endgame_tests COMMAND endgame_tests)
set_tests_properties(endgame_tests PROPERTIES
    ENVIRONMENT "PRO_YAMS_NO_DP=1;OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=1"
)

# PRO_YAMS_NO_DP=1 above keeps the suite fast and self-contained, but it also
# zeroes every DP-derived tensor feature — which would make the stored-vs-request
# tensor equivalence check pass vacuously over exactly the features most likely
# to disagree. Re-run that one test with the DP tables live. Gated on the cache
# existing, since computing it from scratch takes far longer than a unit test
# should, and mmap-loading the cache costs ~0.4s.
set(ENDGAME_DP_CACHE ${CMAKE_SOURCE_DIR}/cache/dp_tables/dp_v1.bin)
if(EXISTS "${ENDGAME_DP_CACHE}")
    add_test(NAME endgame_tensor_equivalence_with_dp
             COMMAND endgame_tests
                     --gtest_filter=*CanonicalStoredTensorMatchesRequestTensor*)
    set_tests_properties(endgame_tensor_equivalence_with_dp PROPERTIES
        ENVIRONMENT "PRO_YAMS_NO_DP=;DP_TABLES_CACHE=${ENDGAME_DP_CACHE};OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=1"
    )
endif()

# Real 2v2 trajectory/file gate. Conditional for the same reason as the 1v1
# integration fixture below: trained checkpoints and the 3.2-GiB DP cache are
# local artifacts, not source-controlled test inputs. When present, this checks
# pooled-vs-ordinary gameplay, canonical chosen afterstates, provenance,
# payload/header digests, origin marking and whole sibling-group structure.
set(ENDGAME_2V2_FIXTURE_CHECKPOINT
    ${CMAKE_SOURCE_DIR}/checkpoints/2v2/mlp-512/selfplay3/checkpoint_step_450000)
set(ENDGAME_2V2_FIXTURE_CONFIG
    ${CMAKE_SOURCE_DIR}/checkpoints/2v2/mlp-512/selfplay3/config.yaml)
if(EXISTS "${ENDGAME_2V2_FIXTURE_CHECKPOINT}.model" AND
   EXISTS "${ENDGAME_2V2_FIXTURE_CONFIG}" AND
   EXISTS "${ENDGAME_DP_CACHE}")
    add_test(
        NAME endgame_2v2_small_gate
        COMMAND ${CMAKE_COMMAND}
            -DGEN=$<TARGET_FILE:endgame_gen_2v2>
            -DVERIFY=$<TARGET_FILE:endgame_verify_2v2>
            -DCHECKPOINT=${ENDGAME_2V2_FIXTURE_CHECKPOINT}
            -DCONFIG=${ENDGAME_2V2_FIXTURE_CONFIG}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/generator_2v2_gate_artifacts
            -P ${CMAKE_CURRENT_SOURCE_DIR}/generator_2v2_gate_test.cmake
    )
    set_tests_properties(endgame_2v2_small_gate PROPERTIES
        RUN_SERIAL TRUE
        LABELS "integration"
        ENVIRONMENT "PRO_YAMS_NO_DP=;DP_TABLES_CACHE=${ENDGAME_DP_CACHE};OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=1"
    )
endif()

# Small end-to-end fixture for the standalone pilot binaries. The real SP10
# checkpoint is intentionally not tracked, so clean clones retain the
# self-contained unit suite and register this local integration check only when
# both provenance files are present.
set(ENDGAME_FIXTURE_CHECKPOINT
    ${CMAKE_SOURCE_DIR}/checkpoints/mlp-256/selfplay10/checkpoint_step_500000)
set(ENDGAME_FIXTURE_CONFIG
    ${CMAKE_SOURCE_DIR}/checkpoints/mlp-256/selfplay10/config.yaml)
if(EXISTS "${ENDGAME_FIXTURE_CHECKPOINT}.model" AND
   EXISTS "${ENDGAME_FIXTURE_CONFIG}")
    add_test(
        NAME endgame_generator_integration
        COMMAND ${CMAKE_COMMAND}
            -DBENCH=$<TARGET_FILE:endgame_exact_bench>
            -DGEN=$<TARGET_FILE:endgame_exact_gen>
            -DTRAIN=$<TARGET_FILE:endgame_exact_train>
            -DPREP=$<TARGET_FILE:endgame_corpus_prep>
            -DCHECKPOINT=${ENDGAME_FIXTURE_CHECKPOINT}
            -DCONFIG=${ENDGAME_FIXTURE_CONFIG}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/generator_integration_artifacts
            -P ${CMAKE_CURRENT_SOURCE_DIR}/generator_integration_test.cmake
    )
    set_tests_properties(endgame_generator_integration PROPERTIES
        RUN_SERIAL TRUE
        LABELS "integration"
        ENVIRONMENT "PRO_YAMS_NO_DP=;OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=1"
    )
endif()
