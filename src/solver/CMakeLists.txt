# Solver library — depends on engine only (no ML).
add_library(solver STATIC
    precomputed_tables.cc
    race_tables.cc
    solver.cc
    dp_tables.cc
    dp_tables_compute.cc
    dp_eval.cc
)
target_include_directories(solver PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(solver PUBLIC engine)

# OpenMP for the DP table compute kernels.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(solver PUBLIC OpenMP::OpenMP_CXX)
endif()

# MC rollout bot — depends on solver + model + eval (has ML dependency).
add_library(mc_solver STATIC
    mc_bot.cc
)
target_include_directories(mc_solver PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(mc_solver PUBLIC solver model eval heuristic ${TORCH_LIBRARIES})

# Distilled DP-table backend (evaluates pro-yams's on-device MLP/quantized
# artifacts live via libtorch) — kept out of `solver` itself so golden_gen
# and other libtorch-free consumers of dp_tables.h are unaffected. Link this
# only from tools that need the DPDistilledBackend implementation.
add_library(dp_tables_distilled STATIC
    dp_tables_distilled.cc
)
target_include_directories(dp_tables_distilled PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(dp_tables_distilled PUBLIC solver ${TORCH_LIBRARIES})

# tensor.cc (engine) calls the race tables and DP queries (solver): declare the
# static-library cycle so CMake repeats both archives on the link line.
if(PRO_YAMS_RACE_EXPERIMENT)
    target_link_libraries(engine PUBLIC solver)
endif()
