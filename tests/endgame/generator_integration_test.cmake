if(NOT DEFINED BENCH OR NOT DEFINED GEN OR NOT DEFINED TRAIN OR
   NOT DEFINED PREP OR NOT DEFINED CHECKPOINT OR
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

# ---------------------------------------------------------------------------
# Raw pools: generate once, shape many times.
#
# Both batches use the SAME --seed, so they are also the regression test for
# the game-id collision: under the old `seed + local_index` derivation they
# would have replayed identical games.
# ---------------------------------------------------------------------------
foreach(BATCH IN ITEMS 0 1)
    execute_process(
        COMMAND "${GEN}"
            --checkpoint "${CHECKPOINT}"
            --baseline-config "${CONFIG}"
            --benchmark-report "${BENCHMARK_REPORT}"
            --lucky-yams
            --games 32
            --max-horizon 1
            --preservation-per-game 2
            --batch-games 16
            --inference-batch 64
            --solver-threads 2
            --tensor-check-roots 8
            --seed 20260805
            --batch-id "${BATCH}"
            --pool-out "${WORK}/pool_${BATCH}"
        RESULT_VARIABLE POOL_RESULT
    )
    if(NOT POOL_RESULT EQUAL 0)
        message(FATAL_ERROR "endgame pool batch ${BATCH} failed: ${POOL_RESULT}")
    endif()
endforeach()

# Thread count must not reach the output: a game's dice come from an RNG seeded
# off its global game_id, and cohorts are written by index rather than appended.
execute_process(
    COMMAND "${GEN}"
        --checkpoint "${CHECKPOINT}"
        --baseline-config "${CONFIG}"
        --benchmark-report "${BENCHMARK_REPORT}"
        --lucky-yams
        --games 32
        --max-horizon 1
        --preservation-per-game 2
        --batch-games 16
        --inference-batch 64
        --solver-threads 2
        --game-threads 1
        --tensor-check-roots 8
        --seed 20260805
        --batch-id 0
        --pool-out "${WORK}/pool_0_serial"
    RESULT_VARIABLE SERIAL_RESULT
)
if(NOT SERIAL_RESULT EQUAL 0)
    message(FATAL_ERROR "serial pool batch failed: ${SERIAL_RESULT}")
endif()
file(SHA256 "${WORK}/pool_0/pool_000.exactdb" POOL_PARALLEL_HASH)
file(SHA256 "${WORK}/pool_0_serial/pool_000.exactdb" POOL_SERIAL_HASH)
if(NOT POOL_PARALLEL_HASH STREQUAL POOL_SERIAL_HASH)
    message(FATAL_ERROR "pool contents depend on --game-threads")
endif()

file(READ "${WORK}/pool_0/pool_manifest.json" POOL0_MANIFEST)
file(READ "${WORK}/pool_1/pool_manifest.json" POOL1_MANIFEST)
string(JSON POOL0_HASH GET "${POOL0_MANIFEST}" pool record_hash)
string(JSON POOL1_HASH GET "${POOL1_MANIFEST}" pool record_hash)
if(POOL0_HASH STREQUAL POOL1_HASH)
    message(FATAL_ERROR
        "pool batches sharing a --seed produced identical games: batch ids are "
        "not reaching the per-game RNG")
endif()

# A corpus prepped from one pool must equal what the one-shot path produced
# from the same games. This is what makes the split safe to adopt.
execute_process(
    COMMAND "${PREP}"
        --pool "${WORK}/pool_0"
        --experiment-spec "${EXPERIMENT_SPEC}"
        --min-horizon 1
        --max-horizon 1
        --undecided-fraction 0
        --preservation-per-game 2
        --out "${WORK}/prep_single"
    RESULT_VARIABLE PREP_RESULT
)
if(NOT PREP_RESULT EQUAL 0)
    message(FATAL_ERROR "endgame corpus prep failed: ${PREP_RESULT}")
endif()
foreach(SHARD IN ITEMS train_000.exactdb valid_000.exactdb)
    file(SHA256 "${WORK}/first/${SHARD}" LEGACY_HASH)
    file(SHA256 "${WORK}/prep_single/${SHARD}" PREP_HASH)
    if(NOT LEGACY_HASH STREQUAL PREP_HASH)
        message(FATAL_ERROR
            "prep from a pool differs from the one-shot generator: ${SHARD}")
    endif()
endforeach()

# Merging is order-independent: --pool sequence must not reach the output.
foreach(ORDER IN ITEMS forward reverse)
    if(ORDER STREQUAL forward)
        set(FIRST_POOL "${WORK}/pool_0")
        set(SECOND_POOL "${WORK}/pool_1")
    else()
        set(FIRST_POOL "${WORK}/pool_1")
        set(SECOND_POOL "${WORK}/pool_0")
    endif()
    execute_process(
        COMMAND "${PREP}"
            --pool "${FIRST_POOL}"
            --pool "${SECOND_POOL}"
            --experiment-spec "${EXPERIMENT_SPEC}"
            --min-horizon 1
            --max-horizon 1
            --undecided-fraction 0
            --preservation-per-game 2
            --out "${WORK}/prep_${ORDER}"
        RESULT_VARIABLE MERGE_RESULT
    )
    if(NOT MERGE_RESULT EQUAL 0)
        message(FATAL_ERROR "endgame pool merge (${ORDER}) failed: ${MERGE_RESULT}")
    endif()
endforeach()
foreach(SHARD IN ITEMS train_000.exactdb valid_000.exactdb)
    file(SHA256 "${WORK}/prep_forward/${SHARD}" FORWARD_HASH)
    file(SHA256 "${WORK}/prep_reverse/${SHARD}" REVERSE_HASH)
    if(NOT FORWARD_HASH STREQUAL REVERSE_HASH)
        message(FATAL_ERROR "pool merge depends on --pool order: ${SHARD}")
    endif()
endforeach()

# Merging a batch with itself would double every game id.
execute_process(
    COMMAND "${PREP}"
        --pool "${WORK}/pool_0"
        --pool "${WORK}/pool_0"
        --experiment-spec "${EXPERIMENT_SPEC}"
        --min-horizon 1
        --max-horizon 1
        --undecided-fraction 0
        --out "${WORK}/prep_duplicate"
    RESULT_VARIABLE DUPLICATE_RESULT
    OUTPUT_QUIET
    ERROR_QUIET
)
if(DUPLICATE_RESULT EQUAL 0)
    message(FATAL_ERROR "prep accepted two pools sharing a batch id")
endif()

# And the merged corpus must train.
execute_process(
    COMMAND "${TRAIN}"
        --checkpoint "${CHECKPOINT}"
        --baseline-config "${CONFIG}"
        --corpus "${WORK}/prep_forward/manifest.json"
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
        --out "${WORK}/trained_from_pools"
    RESULT_VARIABLE POOL_TRAIN_RESULT
)
if(NOT POOL_TRAIN_RESULT EQUAL 0)
    message(FATAL_ERROR "training from merged pools failed: ${POOL_TRAIN_RESULT}")
endif()
