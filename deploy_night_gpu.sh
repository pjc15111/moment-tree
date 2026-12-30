#!/usr/bin/env bash
# Operator only. Reuse the prepared AlgoPerf-inspired round-one input cache.
set -euo pipefail
cd "$(dirname "$0")"
root=/scratch/joc02012/pjc15111/moment-tree/smol-v1
case "${1:-}" in
    "") mode=night; plan=night-placement ;;
    --attenuation-only) mode=atten; plan=night-atten ;;
    --rank32) mode=rank32; plan=night-rank32 ;;
    *) echo "Usage: bash deploy_night_gpu.sh [--attenuation-only|--rank32]" >&2; exit 2 ;;
esac
python3 -S transport/night_plan.py "smol-$mode-" | cmp - "report/data/$plan-plan.csv"
release=$(ssh hpc "umask 077 && mktemp -d $root/releases/smol-$mode-XXXXXXXX")
run=${release##*/}
[[ $release == "$root/releases/$run" && $run =~ ^smol-$mode-[a-zA-Z0-9]{8}$ ]]
echo "Release $release"
echo "Results in ~/moment-tree/results/$run on HPC"
source hpc_git.sh
mt_git_release "$release" smol-env.sh transport/{night,night_plan,night_rank,batches,net,optim,train,plan}.py \
    transport/{night_submit.sh,night.sbatch,input.sha256}
echo "Chain job name mt-${run#smol-}. Each running job submits the next."
echo "After a disconnect check ~/moment-tree/results/$run/run.txt on HPC before retrying task 0 with bash -l $release/night_submit.sh"
ssh hpc "bash -l $release/night_submit.sh"
