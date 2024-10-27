#!/bin/bash
#SBATCH -J hnsws
#SBATCH -o slurm-%j.out
#SBATCH -p batch
#SBATCH --account=carney-bkimia-condo
#SBATCH -N 1
#SBATCH -n 32
#SBATCH --mem=128G
#SBATCH -t 48:00:00

module load gcc
cd /users/cfoste18/data/cfoste18/parallel-search/SWARM

./hnsw -d sift -M 16 -E 400 -k 1 
./hnsw -d sift -M 16 -E 400 -k 10 
./hnsw -d sift -M 16 -E 400 -k 100 

./hnsw -d deep -M 16 -E 400 -k 1 
./hnsw -d deep -M 16 -E 400 -k 10 
./hnsw -d deep -M 16 -E 400 -k 100 