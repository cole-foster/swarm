# Tests CMake
add_executable(test_dataset
    test_dataset.cpp
    ${CMAKE_SOURCE_DIR}/src/dataset.cpp
    ${CMAKE_SOURCE_DIR}/src/utils.cpp
)
target_include_directories(test_dataset PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}/tests # for doctest header
)
add_test(NAME test_dataset COMMAND test_dataset)

add_executable(test_distances
    test_distances.cpp
)
target_include_directories(test_distances PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}/tests # for doctest header
)
add_test(NAME test_distances COMMAND test_distances)

add_executable(test_graph
    test_graph.cpp
    ${CMAKE_SOURCE_DIR}/src/graph.cpp
    ${CMAKE_SOURCE_DIR}/src/dataset.cpp
    ${CMAKE_SOURCE_DIR}/src/utils.cpp
)
target_include_directories(test_graph PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME test_graph COMMAND test_graph)

add_executable(test_list
    test_list.cpp
)
target_include_directories(test_list PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME test_list COMMAND test_list)

add_executable(test_beam_search
    test_beam-search.cpp
    ${CMAKE_SOURCE_DIR}/src/beam-search/beam-search.cpp
    ${CMAKE_SOURCE_DIR}/src/beam-search/beam-search-pool.cpp
    ${CMAKE_SOURCE_DIR}/src/dataset.cpp
    ${CMAKE_SOURCE_DIR}/src/graph.cpp
    ${CMAKE_SOURCE_DIR}/src/utils.cpp
)
target_include_directories(test_beam_search PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME test_beam_search COMMAND test_beam_search)

add_executable(test_swarm_search
    test_swarm-search.cpp
    ${CMAKE_SOURCE_DIR}/src/swarm-search/swarm-search.cpp
    ${CMAKE_SOURCE_DIR}/src/swarm-search/swarm-search-pool.cpp
    ${CMAKE_SOURCE_DIR}/src/swarm-search/swarm-search-independent.cpp
    ${CMAKE_SOURCE_DIR}/src/swarm-search/swarm-search-explored.cpp
    ${CMAKE_SOURCE_DIR}/src/swarm-search/swarm-search-beam.cpp
    ${CMAKE_SOURCE_DIR}/src/swarm-search/swarm-search-visited.cpp
    ${CMAKE_SOURCE_DIR}/src/dataset.cpp
    ${CMAKE_SOURCE_DIR}/src/graph.cpp
    ${CMAKE_SOURCE_DIR}/src/utils.cpp
)
target_include_directories(test_swarm_search PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME test_swarm_search COMMAND test_swarm_search)

add_executable(test_queue
    test_queue.cpp
)
target_include_directories(test_queue PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME test_queue COMMAND test_queue)

add_executable(test_beam
    test_beam.cpp
)
target_include_directories(test_beam PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}
)
add_test(NAME test_beam COMMAND test_beam)
