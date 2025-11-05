

# Beam Search
add_executable(beam_search main-beam-search.cpp)
target_link_libraries(beam_search PRIVATE swarm)

# Swarm Search
add_executable(swarm_search main-swarm-search.cpp)
target_link_libraries(swarm_search PRIVATE swarm)

# Swarm Search
add_executable(start_nodes main-start-nodes.cpp)
target_link_libraries(start_nodes PRIVATE swarm)