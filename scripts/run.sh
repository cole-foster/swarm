#!/bin/bash

cd /users/cfoste18/data/cfoste18/swarm/swarm/build/scripts


# run with just 32 thread
echo "running with 32 thread"
OUTFILE="test-32.out"
echo "========== Running with 32 thread =============" >> "$OUTFILE" 2>&1
echo " * 32 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-32-hnsw-M-48-e-800-id-0.graph -p 32 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 100 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100-hnsw-M-48-e-800-id-0.graph -p 32 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 1000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-1000-hnsw-M-48-e-800-id-0.graph -p 32 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 10000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-0.graph -p 32 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 100000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100000-hnsw-M-48-e-800-id-0.graph -p 32 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1

# run with just 16 thread
echo "running with 16 thread"
OUTFILE="test-16.out"
echo "========== Running with 16 thread =============" >> "$OUTFILE" 2>&1
echo " * 32 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-32-hnsw-M-48-e-800-id-0.graph -p 16 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 100 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100-hnsw-M-48-e-800-id-0.graph -p 16 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 1000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-1000-hnsw-M-48-e-800-id-0.graph -p 16 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 10000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-0.graph -p 16 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1
echo " * 100000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100000-hnsw-M-48-e-800-id-0.graph -p 16 -B 1 1 2 4 8 16 -b 1 -k 1 >> "$OUTFILE" 2>&1

# run with just 8 thread
echo "running with 8 thread"
OUTFILE="test-8.out"
echo "========== Running with 8 thread =============" >> "$OUTFILE" 2>&1
echo " * 32 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-32-hnsw-M-48-e-800-id-0.graph -p 8 -B 1 1 2 4 8 16 -b 10 -k 1 >> "$OUTFILE" 2>&1
echo " * 100 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100-hnsw-M-48-e-800-id-0.graph -p 8 -B 1 1 2 4 8 16 -b 10 -k 1 >> "$OUTFILE" 2>&1
echo " * 1000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-1000-hnsw-M-48-e-800-id-0.graph -p 8 -B 1 1 2 4 8 16 -b 10 -k 1 >> "$OUTFILE" 2>&1
echo " * 10000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-0.graph -p 8 -B 1 1 2 4 8 16 -b 10 -k 1 >> "$OUTFILE" 2>&1
echo " * 100000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100000-hnsw-M-48-e-800-id-0.graph -p 8 -B 1 1 2 4 8 16 -b 10 -k 1 >> "$OUTFILE" 2>&1

# run with just 4 thread
echo "running with 4 thread"
OUTFILE="test-4.out"
echo "========== Running with 4 thread =============" >> "$OUTFILE" 2>&1
echo " * 32 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-32-hnsw-M-48-e-800-id-0.graph -p 4 -B 1 1 2 4 8 16 -b 20 -k 1 >> "$OUTFILE" 2>&1
echo " * 100 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100-hnsw-M-48-e-800-id-0.graph -p 4 -B 1 1 2 4 8 16 -b 20 -k 1 >> "$OUTFILE" 2>&1
echo " * 1000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-1000-hnsw-M-48-e-800-id-0.graph -p 4 -B 1 1 2 4 8 16 -b 20 -k 1 >> "$OUTFILE" 2>&1
echo " * 10000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-0.graph -p 4 -B 1 1 2 4 8 16 -b 20 -k 1 >> "$OUTFILE" 2>&1
echo " * 100000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100000-hnsw-M-48-e-800-id-0.graph -p 4 -B 1 1 2 4 8 16 -b 20 -k 1 >> "$OUTFILE" 2>&1

# run with just 2 thread
echo "running with 2 thread"
OUTFILE="test-2.out"
echo "========== Running with 2 thread =============" >> "$OUTFILE" 2>&1
echo " * 32 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-32-hnsw-M-48-e-800-id-0.graph -p 2 -B 1 1 2 4 8 16 -b 40 -k 1 >> "$OUTFILE" 2>&1
echo " * 100 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100-hnsw-M-48-e-800-id-0.graph -p 2 -B 1 1 2 4 8 16 -b 40 -k 1 >> "$OUTFILE" 2>&1
echo " * 1000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-1000-hnsw-M-48-e-800-id-0.graph -p 2 -B 1 1 2 4 8 16 -b 40 -k 1 >> "$OUTFILE" 2>&1
echo " * 10000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-0.graph -p 2 -B 1 1 2 4 8 16 -b 40 -k 1 >> "$OUTFILE" 2>&1
echo " * 100000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100000-hnsw-M-48-e-800-id-0.graph -p 2 -B 1 1 2 4 8 16 -b 40 -k 1 >> "$OUTFILE" 2>&1

# run with just 1 thread
echo "running with 1 thread"
OUTFILE="test-1.out"
echo "========== Running with 1 thread =============" >> "$OUTFILE" 2>&1
echo " * 32 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-32-hnsw-M-48-e-800-id-0.graph -p 1 -B 1 1 2 4 8 16 -b 100 -k 1 >> "$OUTFILE" 2>&1
echo " * 100 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100-hnsw-M-48-e-800-id-0.graph -p 1 -B 1 1 2 4 8 16 -b 100 -k 1 >> "$OUTFILE" 2>&1
echo " * 1000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-1000-hnsw-M-48-e-800-id-0.graph -p 1 -B 1 1 2 4 8 16 -b 100 -k 1 >> "$OUTFILE" 2>&1
echo " * 10000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-10000-hnsw-M-48-e-800-id-0.graph -p 1 -B 1 1 2 4 8 16 -b 100 -k 1 >> "$OUTFILE" 2>&1
echo " * 100000 pivots"
./start_hierarchy -G /users/cfoste18/scratch/swarm/graphs/MSSPACEV1M-pivots-100000-hnsw-M-48-e-800-id-0.graph -p 1 -B 1 1 2 4 8 16 -b 100 -k 1 >> "$OUTFILE" 2>&1


cd /users/cfoste18/data/cfoste18/swarm/swarm/scripts