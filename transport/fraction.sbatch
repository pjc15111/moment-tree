#!/bin/bash
#SBATCH --job-name=mt-fraction
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:15:00
#SBATCH --array=0-511
set -eo pipefail
cd "$1"
source smol-env.sh
set -u
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
task=$((SLURM_ARRAY_TASK_ID + $2))
# Spread Python imports and input reads across the first 90 seconds.
sleep "$(( (task * 37) % 90 ))"
exec "$py" -u fraction.py "$task" "$out" "$root/transport-data-v1"
