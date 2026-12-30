#!/usr/bin/env bash
# Operator runs from the workstation. --check only exercises a local staged copy.
set -euo pipefail
cd "$(dirname "$0")"
case ${1:-} in
    --check|--wheel) ;;
    ""|--prepare-only)
        [[ $# -le 1 ]] || exit 2
        branch=$(git symbolic-ref --short HEAD)
        rev=$(git rev-parse HEAD)
        [[ $branch =~ ^[a-zA-Z0-9_./-]+$ ]]
        git diff --quiet HEAD -- || { echo "Commit tracked changes first." >&2; exit 1; }
        echo "[1/6] Connecting to hpc and fetching $branch at $rev"
        # One SSH connection. All project code comes from the pushed Git commit.
        exec ssh hpc "bash -s -- $branch $rev ${1:---launch}" <<'REMOTE'
set -euo pipefail
umask 077
cd "$HOME"
mkdir -p moment-tree/tmp
cd moment-tree
if [[ ! -d experiments.git ]]; then git init -q --bare experiments.git; fi
git --git-dir=experiments.git fetch --progress --depth=1 git@github.com:pjc15111/moment-tree.git "refs/heads/$1"
[[ $(git --git-dir=experiments.git rev-parse FETCH_HEAD) == "$2" ]] || {
    echo "Remote branch differs from $2. Push the workstation commit first." >&2
    exit 1
}
src=$(mktemp -d "$PWD/tmp/fraction-src-XXXXXXXX")
git --git-dir=experiments.git archive "$2" | tar -x -C "$src"
exec bash -l "$src/transport/fraction_setup.sh" "$2" "$3"
REMOTE
        ;;
    *) echo "Usage: bash deploy_fraction_cpu.sh [--prepare-only|--check|--wheel]" >&2; exit 2 ;;
esac
stage=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -S transport/fraction_plan.py | cmp - report/data/fraction-plan.csv
source transport/fraction_files.sh
if [[ ${1:-} == --check ]]; then
    [[ -z ${SLURM_JOB_ID:-} ]] || exit 2
    python3 transport/fixed_bytes.py "$stage/mini-bytes.pt" 72 8 2000000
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
