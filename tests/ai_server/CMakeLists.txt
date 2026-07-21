add_executable(ai_server_tests
    request_builder_test.cc
    decision_adapter_test.cc
)
target_link_libraries(ai_server_tests PRIVATE ai_server_lib solver heuristic engine model gtest_main ${TORCH_LIBRARIES})
add_test(NAME ai_server_tests COMMAND ai_server_tests)
set_tests_properties(ai_server_tests PROPERTIES
    ENVIRONMENT "OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=1"
)
