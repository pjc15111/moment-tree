#!/bin/bash
#SBATCH --job-name=mt-night
#SBATCH --partition=general-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:40:00
set -eo pipefail
cd "$1"
source smol-env.sh
set -u
threads=3
if [[ ${SLURM_CPUS_PER_TASK:-4} == 1 ]]; then threads=1; fi
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
task=$2
# Submit only from a running allocation. Training can overlap across GPUs.
if (( task+1 < $3 )); then
    next=$((task+1))
    if ! bash night_submit.sh "$next"; then
        echo "Chain stopped before task $next. Check queue and submission-$next before recovery." | tee -a "$out/chain-errors.txt" >&2
    fi
fi
exec "$py" -u night.py "$task" "$root/transport-data-v1" "$out/$task"
