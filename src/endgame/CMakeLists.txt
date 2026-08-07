# Exact endgame search is deliberately ML-independent.  Corpus/training tools
# link their own higher-level dependencies.
add_library(endgame STATIC
    corpus.cc
    decided_bound.cc
    exact_solver.cc
)
target_include_directories(endgame PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(endgame PUBLIC engine solver)
