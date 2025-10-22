# Tests CMake
add_executable(test_dataset
    test_dataset.cpp
    ${CMAKE_SOURCE_DIR}/src/dataset.cpp
    ${CMAKE_SOURCE_DIR}/src/utils.cpp
)

target_include_directories(test_dataset PRIVATE
    ${CMAKE_SOURCE_DIR}/include/swarm
    ${CMAKE_CURRENT_SOURCE_DIR}/tests # for doctest header if placed here
)

add_test(NAME test_dataset COMMAND test_dataset)
