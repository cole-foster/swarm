cmake_minimum_required(VERSION 3.15)

project(Swarm LANGUAGES CXX)

# Use at least C++17 (C++14 is sufficient for digit separators, but 17 is a good default)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optimize release builds aggressively
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
	add_compile_options(-O3 -march=native -fno-omit-frame-pointer -Wall)
elseif(MSVC)
	# /O2 is MSVC's optimization; no direct -march=native equivalent
	add_compile_options(-O3)
endif()

# find openmp
# Enable OpenMP for this target
find_package(OpenMP REQUIRED)
if(NOT OpenMP_CXX_FOUND)
    message(FATAL_ERROR "OpenMP not found")
endif()

# Create the static library for swarm
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS src/*.cpp)
add_library(swarm STATIC ${SOURCES})
target_include_directories(swarm PUBLIC include)
target_link_libraries(swarm PUBLIC OpenMP::OpenMP_CXX)

option(RECORD_WORKER_METRICS
       "Record per-query, per-worker Swarm search metrics" OFF)
if(RECORD_WORKER_METRICS)
	target_compile_definitions(swarm PUBLIC RECORD_WORKER_METRICS)
endif()

# add the scripts
add_subdirectory(scripts)

# Optionally enable tests (requires doctest header in tests/)
option(SWARM_ENABLE_TESTS "Build and run unit tests" ON)
if(SWARM_ENABLE_TESTS)
	include(CTest)
	enable_testing()
	add_subdirectory(tests)
endif()
