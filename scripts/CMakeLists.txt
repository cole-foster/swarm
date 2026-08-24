#### INCLUDE SWITCH FOR COMPILING TEST SCRIPTS
add_executable(run_swarm main-run-swarm.cpp helper.hpp)
target_link_libraries(run_swarm PRIVATE swarm)
target_compile_options(run_swarm PRIVATE -march=native -O3 -fopenmp)

add_executable(run_beam main-run-beam.cpp helper.hpp)
target_link_libraries(run_beam PRIVATE swarm)
target_compile_options(run_beam PRIVATE -march=native -O3)
