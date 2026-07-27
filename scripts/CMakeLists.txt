

# normal swarm search, single graph 
# add_executable(swarm_main main-swarm.cpp)
# target_link_libraries(swarm_main PRIVATE swarm)
# target_compile_options(swarm_main PRIVATE -march=native -O3 -fopenmp)

# two-stage swarm search, also on a single graph
# add_executable(swarm_two_stage main-swarm-two-stage.cpp)
# target_link_libraries(swarm_two_stage PRIVATE swarm)
# target_compile_options(swarm_two_stage PRIVATE -march=native -O3 -fopenmp)




#### INCLUDE SWITCH FOR COMPILING TEST SCRIPTS
# add_executable(test_ex_starts test-exhaustive-starts.cpp helper.hpp)
# target_link_libraries(test_ex_starts PRIVATE swarm)
# target_compile_options(test_ex_starts PRIVATE -march=native -O3 -fopenmp)

#### INCLUDE SWITCH FOR COMPILING TEST SCRIPTS
add_executable(run_swarm main-run-swarm.cpp helper.hpp)
target_link_libraries(run_swarm PRIVATE swarm)
target_compile_options(run_swarm PRIVATE -march=native -O3 -fopenmp)

add_executable(run_profiling main-profiling.cpp)
target_link_libraries(run_profiling PRIVATE swarm)
target_compile_options(run_profiling PRIVATE -march=native -O3 -fopenmp)

add_executable(test_term test-term.cpp helper.hpp)
target_link_libraries(test_term PRIVATE swarm)
target_compile_options(test_term PRIVATE -march=native -O3 -fopenmp)

add_executable(test_starts test-starts.cpp helper.hpp)
target_link_libraries(test_starts PRIVATE swarm)
target_compile_options(test_starts PRIVATE -march=native -O3 -fopenmp)


# # Beam Search
# add_executable(beam_search main-beam-search.cpp)
# target_link_libraries(beam_search PRIVATE swarm)

# # Swarm Search
# add_executable(swarm_search main-swarm-search.cpp)
# target_link_libraries(swarm_search PRIVATE swarm)

# # tuning (finding best beam width)
# add_executable(tune_swarm tune-swarm.cpp)
# target_link_libraries(tune_swarm PRIVATE swarm)
# target_compile_options(tune_swarm PRIVATE -march=native -O3)

# # oracle start nodes 
# add_executable(swarm_oracle main-starts-oracle.cpp)
# target_link_libraries(swarm_oracle PRIVATE swarm)
# target_compile_options(swarm_oracle PRIVATE -march=native -O3 -fopenmp)

# # general swarm starts 
# add_executable(swarm_main main-swarm.cpp)
# target_link_libraries(swarm_main PRIVATE swarm)
# target_compile_options(swarm_main PRIVATE -march=native -O3 -fopenmp)

# # swarm starts 
# add_executable(swarm_starts_swarm main-swarm-starts.cpp)
# target_link_libraries(swarm_starts_swarm PRIVATE swarm)
# target_compile_options(swarm_starts_swarm PRIVATE -march=native -O3 -fopenmp)

# # recording metrics
# add_executable(swarm_metrics main-swarm-metrics.cpp)
# target_link_libraries(swarm_metrics PRIVATE swarm)
# target_compile_options(swarm_metrics PRIVATE -march=native -O3)

# # start node tests
# add_executable(swarm_starts main-starts.cpp)
# target_link_libraries(swarm_starts PRIVATE swarm)
# target_compile_options(swarm_starts PRIVATE -march=native -O3 -fopenmp)

# # hierarchy start nodes
# add_executable(swarm_hierarchy main-hierarchy.cpp)
# target_link_libraries(swarm_hierarchy PRIVATE swarm)
# target_compile_options(swarm_hierarchy PRIVATE -march=native -O3 -fopenmp)

# # termination
# add_executable(swarm_term main-termination.cpp)
# target_link_libraries(swarm_term PRIVATE swarm)
# target_compile_options(swarm_term PRIVATE -march=native -O3 -fopenmp)

# # testing pivots for start nodes
# add_executable(swarm_pivots main-pivots.cpp)
# target_link_libraries(swarm_pivots PRIVATE swarm)
# target_compile_options(swarm_pivots PRIVATE -march=native -O3 -fopenmp)
