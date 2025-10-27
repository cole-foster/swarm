cmake_minimum_required(VERSION 3.15)

project(swarm_icde LANGUAGES CXX)

# Use at least C++17 (C++14 is sufficient for digit separators, but 17 is a good default)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimize Release builds aggressively
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
	add_compile_options(-O3 -march=native -fno-omit-frame-pointer -Wall)
elseif(MSVC)
	# /O2 is MSVC's optimization; no direct -march=native equivalent
	add_compile_options(-O3)
endif()

# Put runtime binaries under bin/
# set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin)


# Single executable including your sources directly (minimal and easy to follow)
add_executable(swarm_example
	scripts/main.cpp
	src/dataset.cpp
	src/utils.cpp
	src/BeamSearch/beam-search-core.cpp
	src/BeamSearch/beam-search-pool.cpp
	src/graph.cpp
)

# Make headers in include/swarm/ available as "#include \"dataset.hpp\""
target_include_directories(swarm_example PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/include/swarm
)

# Optionally enable tests (requires doctest header in tests/)
option(SWARM_ENABLE_TESTS "Build and run unit tests" OFF)

if(SWARM_ENABLE_TESTS)
	include(CTest)
	enable_testing()
	add_subdirectory(tests)
endif()