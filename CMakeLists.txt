cmake_minimum_required(VERSION 3.20)
project(SWARMLIB LANGUAGES CXX)

# Find OpenMP
find_package(OpenMP REQUIRED)

# Header-only library target so both C++ and Python modules can include it
add_library(swarmlib_headers INTERFACE)
target_include_directories(swarmlib_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(swarmlib_headers INTERFACE cxx_std_17)
target_link_libraries(swarmlib_headers INTERFACE OpenMP::OpenMP_CXX)

# pybind11 (provided by pip-installed pybind11)
find_package(pybind11 CONFIG REQUIRED)

# CPU module
pybind11_add_module(swarm MODULE bindings/bindings.cpp)
target_link_libraries(swarm PRIVATE swarmlib_headers)


# Optional: faster compile, smaller symbols
if(MSVC)
  target_compile_options(swarm PRIVATE /O2 /EHsc)
else()
  target_compile_options(swarm PRIVATE -O3 -fvisibility=hidden)
endif()

# ensure it is packaged/installed
install(TARGETS swarm
  LIBRARY DESTINATION .      # Unix-like (the .so/.dylib)
  RUNTIME DESTINATION .      # Windows (the .pyd)
)