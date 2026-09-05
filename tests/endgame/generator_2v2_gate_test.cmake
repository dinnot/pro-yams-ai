file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

execute_process(
    COMMAND "${GEN}"
        --checkpoint "${CHECKPOINT}"
        --baseline-config "${CONFIG}"
        --out "${WORK}/positions.bin"
        --games 1
        --exact-through 1
        --sibling-through 1
        --cohort 1
        --threads 1
        --verify-games 1
        --verify-policy-attribution
        --lucky-yams
    RESULT_VARIABLE gen_result
    OUTPUT_VARIABLE gen_output
    ERROR_VARIABLE gen_error
)
if(NOT gen_result EQUAL 0)
    message(FATAL_ERROR
        "2v2 generator gate failed (${gen_result})\n${gen_output}\n${gen_error}")
endif()

execute_process(
    COMMAND "${VERIFY}"
        --checkpoint "${CHECKPOINT}"
        --baseline-config "${CONFIG}"
        --positions "${WORK}/positions.bin"
        --out "${WORK}/verify.json"
        --require-cohort 1
        --min-inference-verified-games 1
        --min-exact-trajectory-games 1
        --require-policy-attribution
        --lucky-yams
    RESULT_VARIABLE verify_result
    OUTPUT_VARIABLE verify_output
    ERROR_VARIABLE verify_error
)
if(NOT verify_result EQUAL 0)
    message(FATAL_ERROR
        "2v2 corpus verifier failed (${verify_result})\n${verify_output}\n${verify_error}")
endif()

file(READ "${WORK}/verify.json" report)
string(JSON passed GET "${report}" passed)
string(JSON chosen GET "${report}" origin_counts chosen)
string(JSON roots GET "${report}" root_count)
string(JSON inference_verified GET "${report}" inference_verified_games)
string(JSON trajectory_verified GET "${report}" exact_trajectory_verified_games)
if(NOT passed OR NOT chosen EQUAL 312 OR NOT roots EQUAL 1 OR
   NOT inference_verified EQUAL 1 OR NOT trajectory_verified EQUAL 1)
    message(FATAL_ERROR
        "unexpected gate composition: passed=${passed}, chosen=${chosen}, "
        "roots=${roots}, inference_verified=${inference_verified}, "
        "trajectory_verified=${trajectory_verified}")
endif()
