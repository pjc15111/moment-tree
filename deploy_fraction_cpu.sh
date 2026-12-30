#!/usr/bin/env bash
# Operator runs from the workstation. --check only exercises a local staged copy.
set -euo pipefail
cd "$(dirname "$0")"
root=/scratch/joc02012/pjc15111/moment-tree/smol-v1
stage=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -S transport/fraction_plan.py | cmp - report/data/fraction-plan.csv
python3 transport/fixed_bytes.py "$stage/mini-bytes.pt" 72 8 2000000
files=(smol-env.sh cifar/credit_filter.py transport/{fraction_plan,fraction,fixed_plan,fixed_nano_plan,fixed_nano,optim,net,batches,train,plan}.py \
    nano/{pair_probe.py,pair_moves.py,leaders.py,leader_credit.py,leader_five.py,leader_tau.py,leader46.txt,leaders.json,LICENSE} \
    transport/{fraction_fit.json,fraction_submit.sh,fraction.sbatch})
if [[ ${1:-} == --check ]]; then
    cp "${files[@]}" transport/fraction_smoke.py "$stage/"
    cache=$PWD/data/transport
    cd "$stage"
    exec python3 -u fraction_smoke.py "$cache"
fi
[[ $# == 0 ]] || exit 2
release=$(ssh hpc "umask 077 && mktemp -d $root/releases/smol-fraction-XXXXXXXX")
run=${release##*/}
[[ $release == "$root/releases/$run" && $run =~ ^smol-fraction-[a-zA-Z0-9]{8}$ ]]
echo "Results on HPC in ~/moment-tree/results/$run"
source hpc_git.sh
mt_git_release "$release" "${files[@]}"
rsync -rt "$stage/mini-bytes.pt" "hpc:$release/"
echo "On disconnect check run.txt before retrying on HPC with bash -l $release/fraction_submit.sh"
ssh hpc "bash -l $release/fraction_submit.sh"
