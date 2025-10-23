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
