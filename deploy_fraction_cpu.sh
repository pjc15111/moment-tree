#!/usr/bin/env bash
# Operator runs from the workstation. --check only exercises a local staged copy.
set -euo pipefail
cd "$(dirname "$0")"
root=/scratch/joc02012/pjc15111/moment-tree/smol-v1
stage=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -S transport/fraction_plan.py | cmp - report/data/fraction-plan.csv
python3 transport/fixed_bytes.py "$stage/mini-bytes.pt" 72 8 2000000
files=(smol-env.sh cifar/credit_filter.py transport/{fraction_plan,fraction_lord,fraction,fixed_plan,fixed_nano_plan,fixed_nano,optim,net,batches,train,plan}.py \
    nano/{pair_probe.py,pair_moves.py,leaders.py,leader_credit.py,leader_five.py,leader_tau.py,leader46.txt,leaders.json,LICENSE} \
    transport/{fraction_fit.json,fraction_trial.sh,fraction_submit.sh})
if [[ ${1:-} == --check ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]] || exit 2
    cp "${files[@]}" "$stage/"
    cache=$PWD/data/transport
    python=$PWD/.venv/bin/python
    mkdir "$stage/results"
    cd "$stage"
    check=("$python" -m lord invoke fraction_lord.py fraction --local -- "$python" "$stage/results" "$cache" --smoke)
    "${check[@]}"
    test "$(grep -l '"event": "smoke"' results/*.jsonl | wc -l)" == 8
    "${check[@]}" | grep 'Trials to run: 0'
    echo "Verified eight five-step trials across four workloads and a clean restart."
    exit 0
fi
[[ $# == 0 || ( $# == 1 && $1 == --wheel ) ]] || exit 2
# Build once on Linux. The pinned builder verifies the public archive digest.
pin=$(sed -n 's/^slurmlord @ .*@\([0-9a-f]\{40\}\)$/\1/p' requirements-hpc.txt)
[[ $pin =~ ^[0-9a-f]{40}$ ]]
wheel_dir="$PWD/.deps/workqueue-$pin"
wheel="$wheel_dir/ndcctools_workqueue-7.17.8-cp314-cp314-linux_x86_64.whl"
if [[ ! -s $wheel ]]; then
    git -C .deps/slurmlord show "$pin:tools/workqueue_wheel.py" > "$stage/build_wheel.py"
    (cd "$stage" && "$OLDPWD/.venv/bin/python" build_wheel.py)
    mkdir -p "$wheel_dir"
    mv "$stage/dist/${wheel##*/}" "$wheel"
fi
if [[ ${1:-} == --wheel ]]; then echo "$wheel"; exit 0; fi
release=$(ssh hpc "umask 077 && mktemp -d $root/releases/smol-fraction-XXXXXXXX")
run=${release##*/}
[[ $release == "$root/releases/$run" && $run =~ ^smol-fraction-[a-zA-Z0-9]{8}$ ]]
echo "Results on HPC in ~/moment-tree/results/$run"
source hpc_git.sh
rsync -rt "$wheel" "hpc:$release/"
mt_git_release "$release" "${files[@]}"
rsync -rt "$stage/mini-bytes.pt" "hpc:$release/"
echo "On disconnect check run.txt before retrying on HPC with bash -l $release/fraction_submit.sh"
ssh hpc "bash -l $release/fraction_submit.sh"
