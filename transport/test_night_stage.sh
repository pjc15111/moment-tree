#!/bin/bash
# Fully local, with a temporary input tree and stub scheduler.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-night}
count=86
if [[ $mode != night ]]; then count=43; fi
tmp=$(mktemp -d)
export root=$tmp out=$tmp/result py=python3 run=smol-$mode-TEST0001
mkdir "$tmp/transport-data-v1" "$out"
cp night.sbatch night_submit.sh night_plan.py input.sha256 "$tmp"
cd "$tmp"
touch smol-env.sh
while read -r digest name; do echo 1 > "transport-data-v1/$name"; done < input.sha256
for i in {2..12}; do
    printf -v name "finewebedu_train_%06d.bin" "$i"
    echo 1 > "transport-data-v1/$name"
done
function sbatch() { echo "$*" >> "$out/calls"; echo "100$(wc -l < "$out/calls")"; }
export -f sbatch
cat > night.py <<'PY'
import sys
import os
if os.environ["run"].startswith(("smol-atten-","smol-rank32-")):
    assert all(os.environ[k]=="1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"))
from pathlib import Path
task, data, dest=sys.argv[1:]
assert Path(dest).name==task
Path(dest).mkdir()
if task=='12':sys.exit(7)
PY
bash night_submit.sh >/dev/null
bash night_submit.sh >/dev/null
for ((i=0; i<count; i++)); do
    test "$(wc -l < "$out/calls")" == "$((i+1))"
    line=$(tail -1 "$out/calls")
    gpu='a30|a100|l40'
    if (( i < 32 )); then gpu='a100|l40'; fi
    [[ $line == *"night.sbatch $PWD $i $count" ]]
    if [[ $mode != night ]]; then
        [[ $line == *"--cpus-per-task=1 "* ]]
        export SLURM_CPUS_PER_TASK=1
        [[ $line != *--constraint* && $line != *--prefer* ]]
    else
        [[ $line == *"--constraint=$gpu --prefer=a100 "* ]]
    fi
    [[ $line != *--array* && $line != *--dependency* ]]
    rc=0
    bash night.sbatch "$PWD" "$i" "$count" >/dev/null || rc=$?
    if (( i == 12 )); then test "$rc" == 7; else test "$rc" == 0; fi
    test -d "$out/$i"
    bash night_submit.sh "$i" >/dev/null
done
test "$(wc -l < "$out/calls")" == "$count"
test ! -e "$out/chain-errors.txt"
echo "Mock scheduler passed $count $mode tasks, one outstanding submission at each start, no duplicates on retry, continued after simulated training failure at task 12."
