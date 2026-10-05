##### Unit Testing

# Dataset
add_executable(test_dataset test_dataset.cpp)
target_link_libraries(test_dataset PRIVATE swarm)
add_test(NAME test_dataset COMMAND test_dataset)

# Generic dataset/query/ground-truth storage
add_executable(test_datasets test_datasets.cpp)
target_link_libraries(test_datasets PRIVATE swarm)
add_test(NAME test_datasets COMMAND test_datasets)

# Distances
add_executable(test_distances test_distances.cpp)
target_link_libraries(test_distances PRIVATE swarm)
add_test(NAME test_distances COMMAND test_distances)

# Graph
add_executable(test_graph test_graph.cpp)
target_link_libraries(test_graph PRIVATE swarm)
add_test(NAME test_graph COMMAND test_graph)

# Owning graph loaders and NUMA first-touch
add_executable(test_graphs test_graphs.cpp)
target_link_libraries(test_graphs PRIVATE swarm)
add_test(NAME test_graphs COMMAND test_graphs)

# List
add_executable(test_list test_list.cpp)
target_link_libraries(test_list PRIVATE swarm)
add_test(NAME test_list COMMAND test_list)

# Swarm Search
add_executable(test_swarm_search test_swarm-search.cpp)
target_link_libraries(test_swarm_search PRIVATE swarm)
add_test(NAME test_swarm_search COMMAND test_swarm_search)

# Search Beam
add_executable(test_beam test_beam.cpp)
target_link_libraries(test_beam PRIVATE swarm)
add_test(NAME test_beam COMMAND test_beam)

# Merge
add_executable(test_merge test_merge.cpp)
target_link_libraries(test_merge PRIVATE swarm)
add_test(NAME test_merge COMMAND test_merge)

# Adaptive team threshold
add_executable(test_team_threshold test_team-threshold.cpp)
target_link_libraries(test_team_threshold PRIVATE swarm)
add_test(NAME test_team_threshold COMMAND test_team_threshold)

# Evaluation helpers
add_executable(test_helper test_helper.cpp)
target_link_libraries(test_helper PRIVATE swarm)
add_test(NAME test_helper COMMAND test_helper)
