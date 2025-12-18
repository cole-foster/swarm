

# Beam Search
add_executable(beam_search main-beam-search.cpp)
target_link_libraries(beam_search PRIVATE swarm)

# Swarm Search
add_executable(swarm_search main-swarm-search.cpp)
target_link_libraries(swarm_search PRIVATE swarm)

add_executable(tune_swarm tune-swarm.cpp)
target_link_libraries(tune_swarm PRIVATE swarm)
target_compile_options(tune_swarm PRIVATE -march=native -O3)

# recording metrics (redundancy, requires _RECORD_REDUNDANCY set in common.hpp
add_executable(swarm_metrics main-swarm-metrics.cpp)
target_link_libraries(swarm_metrics PRIVATE swarm)
target_compile_options(swarm_metrics PRIVATE -march=native -O3)

# Start Nodes
# add_executable(start_nodes main-start-nodes.cpp)
# target_link_libraries(start_nodes PRIVATE swarm)
# target_link_libraries(start_nodes PRIVATE OpenMP::OpenMP_CXX)
# target_compile_options(start_nodes PRIVATE -fopenmp -march=native -O3)

# add_executable(start_hierarchy main-start-hierarchy.cpp)
# target_link_libraries(start_hierarchy PRIVATE swarm)
# target_link_libraries(start_hierarchy PRIVATE OpenMP::OpenMP_CXX)
# target_compile_options(start_hierarchy PRIVATE -fopenmp -march=native -O3)

# add_executable(start_hierarchy_old main-start-hierarchy-old.cpp)
# target_link_libraries(start_hierarchy_old PRIVATE swarm)
# target_link_libraries(start_hierarchy_old PRIVATE OpenMP::OpenMP_CXX)
# target_compile_options(start_hierarchy_old PRIVATE -fopenmp -march=native -O3)

# add_executable(start_hierarchy_multi main-start-hierarchy-multi.cpp)
# target_link_libraries(start_hierarchy_multi PRIVATE swarm)
# target_link_libraries(start_hierarchy_multi PRIVATE OpenMP::OpenMP_CXX)
# target_compile_options(start_hierarchy_multi PRIVATE -fopenmp -march=native -O3)