add_executable(ai_server_tests
    ai_service_test.cc
    request_builder_test.cc
    decision_adapter_test.cc
    heartbeat_sender_test.cc
)
# httplib/nlohmann come from src/ui's FetchContent (added before this dir by the
# root CMakeLists) -- same arrangement ai_server itself relies on.
target_link_libraries(ai_server_tests PRIVATE ai_server_lib solver heuristic engine model gtest_main ${TORCH_LIBRARIES} httplib::httplib nlohmann_json::nlohmann_json)
add_test(NAME ai_server_tests COMMAND ai_server_tests)
set_tests_properties(ai_server_tests PROPERTIES
    ENVIRONMENT "OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=1"
)
