if(NOT DEFINED BENCH OR NOT DEFINED GEN OR NOT DEFINED TRAIN OR
   NOT DEFINED CHECKPOINT OR
   NOT DEFINED CONFIG OR NOT DEFINED WORK)
    message(FATAL_ERROR "generator integration test is missing paths")
endif()

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
set(BENCHMARK_REPORT "${WORK}/benchmark.json")
set(EXPERIMENT_SPEC "${WORK}/experiment_spec.json")
file(WRITE "${EXPERIMENT_SPEC}" [=[
{
  "schema_version": 1,
  "experiment_id": "endgame-integration-k1",
  "training": {
    "min_horizon": 1,
    "max_horizon": 1,
    "steps_per_stage": 1,
    "batch_size": 32,
    "learning_rate": 0.0001,
    "eval_every": 1,
    "eval_chunk": 64,
    "eval_cap_per_pool": 64,
    "tensor_threads": 2,
    "max_preservation_p95": 0.20,
    "max_record_repeat": 100,
    "seed": 1701
  }
}
]=])

execute_process(
    COMMAND "${BENCH}"
        --checkpoint "${CHECKPOINT}"
        --baseline-config "${CONFIG}"
        --lucky-yams
        --max-live-depth 1
        --roots-per-depth 1
        --depth-time-budget 60
        --seed 20260805
        --json-out "${BENCHMARK_REPORT}"
    RESULT_VARIABLE BENCH_RESULT
)
if(NOT BENCH_RESULT EQUAL 0)
    message(FATAL_ERROR "endgame benchmark fixture failed: ${BENCH_RESULT}")
endif()

foreach(RUN IN ITEMS first second)
    execute_process(
        COMMAND "${GEN}"
            --checkpoint "${CHECKPOINT}"
            --baseline-config "${CONFIG}"
            --benchmark-report "${BENCHMARK_REPORT}"
            --experiment-spec "${EXPERIMENT_SPEC}"
            --lucky-yams
            --games 32
            --min-horizon 1
            --max-horizon 1
            --undecided-fraction 0
            --preservation-per-game 2
            --batch-games 16
            --inference-batch 64
            --solver-threads 2
            --tensor-check-roots 8
            --seed 20260805
            --split-seed 1701
            --out "${WORK}/${RUN}"
        RESULT_VARIABLE GEN_RESULT
    )
    if(NOT GEN_RESULT EQUAL 0)
        message(FATAL_ERROR "endgame generator ${RUN} run failed: ${GEN_RESULT}")
    endif()
endforeach()

file(SHA256 "${CHECKPOINT}.model" BASELINE_BEFORE)
execute_process(
    COMMAND "${TRAIN}"
        --checkpoint "${CHECKPOINT}"
        --baseline-config "${CONFIG}"
        --corpus "${WORK}/first/manifest.json"
        --min-horizon 1
        --max-horizon 1
        --steps-per-stage 1
        --batch-size 32
        --learning-rate 0.0001
        --eval-every 1
        --eval-chunk 64
        --eval-cap-per-pool 64
        --tensor-threads 2
        --max-record-repeat 100
        --seed 1701
        --out "${WORK}/trained"
    RESULT_VARIABLE TRAIN_RESULT
)
if(NOT TRAIN_RESULT EQUAL 0)
    message(FATAL_ERROR "endgame trainer fixture failed: ${TRAIN_RESULT}")
endif()
file(SHA256 "${CHECKPOINT}.model" BASELINE_AFTER)
if(NOT BASELINE_BEFORE STREQUAL BASELINE_AFTER)
    message(FATAL_ERROR "baseline checkpoint changed during isolated training")
endif()
file(READ "${WORK}/trained/manifest.json" TRAINED_MANIFEST)
foreach(FIELD IN ITEMS baseline corpus rules model training)
    string(JSON FIELD_TYPE TYPE "${TRAINED_MANIFEST}" "${FIELD}")
    if(NOT FIELD_TYPE STREQUAL "OBJECT")
        message(FATAL_ERROR "trained artifact manifest lacks object: ${FIELD}")
    endif()
endforeach()

foreach(SHARD IN ITEMS train_000.exactdb valid_000.exactdb)
    file(SHA256 "${WORK}/first/${SHARD}" FIRST_HASH)
    file(SHA256 "${WORK}/second/${SHARD}" SECOND_HASH)
    if(NOT FIRST_HASH STREQUAL SECOND_HASH)
        message(FATAL_ERROR "seeded corpus shard is not deterministic: ${SHARD}")
    endif()
endforeach()

file(READ "${WORK}/first/manifest.json" FIRST_MANIFEST)
file(READ "${WORK}/second/manifest.json" SECOND_MANIFEST)
foreach(FIELD IN ITEMS train_record_hash validation_record_hash)
    string(JSON FIRST_VALUE GET "${FIRST_MANIFEST}" corpus "${FIELD}")
    string(JSON SECOND_VALUE GET "${SECOND_MANIFEST}" corpus "${FIELD}")
    if(NOT FIRST_VALUE STREQUAL SECOND_VALUE)
        message(FATAL_ERROR "seeded manifest field differs: ${FIELD}")
    endif()
endforeach()
