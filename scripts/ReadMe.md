

For compiling with hdf5
- need to load `module load hdf5`
- need to compile with HighFive library "-I ../include/HighFive/include/ -lhdf5"

Environmental variables
export CXXFLAGS="-fopenmp -O3 -march=native -lhdf5"
export LDFLAGS="-I ../include/HighFive/include/"

ex: `g++ test-dataset.cpp -o tdata $CXXFLAGS $LDFLAGS`

