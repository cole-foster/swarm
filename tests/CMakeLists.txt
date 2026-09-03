##### Unit Testing

# Dataset
add_executable(test_dataset test_dataset.cpp)
target_link_libraries(test_dataset PRIVATE swarm)
add_test(NAME test_dataset COMMAND test_dataset)

# Distances
add_executable(test_distances test_distances.cpp)
target_link_libraries(test_distances PRIVATE swarm)
add_test(NAME test_distances COMMAND test_distances)

# Graph
add_executable(test_graph test_graph.cpp)
target_link_libraries(test_graph PRIVATE swarm)
add_test(NAME test_graph COMMAND test_graph)

# List
add_executable(test_list test_list.cpp)
target_link_libraries(test_list PRIVATE swarm)
add_test(NAME test_list COMMAND test_list)

# Beam Search
add_executable(test_beam_search test_beam-search.cpp)
target_link_libraries(test_beam_search PRIVATE swarm)
add_test(NAME test_beam_search COMMAND test_beam_search)

# Swarm Search
add_executable(test_swarm_search test_swarm-search.cpp)
target_link_libraries(test_swarm_search PRIVATE swarm)
add_test(NAME test_swarm_search COMMAND test_swarm_search)

# Queue
add_executable(test_queue test_queue.cpp)
target_link_libraries(test_queue PRIVATE swarm)
add_test(NAME test_queue COMMAND test_queue)

# Beam
add_executable(test_beam test_beam.cpp)
target_link_libraries(test_beam PRIVATE swarm)
add_test(NAME test_beam COMMAND test_beam)

# Merge
add_executable(test_merge test_merge.cpp)
target_link_libraries(test_merge PRIVATE swarm)
add_test(NAME test_merge COMMAND test_merge)
