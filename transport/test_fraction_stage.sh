#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
export root=$tmp out=$tmp/results py=python3 run=smol-fraction-TEST0001
mkdir "$out" "$tmp/transport-data-v1"
cp fraction_plan.py fraction.sbatch fraction_submit.sh "$tmp"
cd "$tmp"
touch smol-env.sh
echo test > mini-bytes.pt
for name in wmt0.bin valid.bin finewebedu_train_000001.bin finewebedu_val_000000.bin ogbg.npz; do
    echo test > "transport-data-v1/$name"
done
function sbatch() { echo "$*" >> "$out/calls"; wc -l < "$out/calls"; }
export -f sbatch
for i in 1 2; do bash fraction_submit.sh >/dev/null; done
test "$(wc -l < "$out/calls")" == 4
grep -Fxq '#SBATCH --array=0-511' fraction.sbatch
grep -Fxq '#SBATCH --cpus-per-task=1' fraction.sbatch
if grep -E -- '--dependency|--array=.*%' "$out/calls" fraction.sbatch; then exit 1; fi
for offset in 0 512 1024 1536; do grep -q " $offset$" "$out/calls"; done
cat > fraction.py <<'PY'
import sys
print(sys.argv[1])
PY
function sleep() { true; }
export -f sleep
for offset in 0 512 1024 1536; do
    for i in 0 511; do
        test "$(SLURM_CPUS_PER_TASK=1 SLURM_ARRAY_TASK_ID=$i bash fraction.sbatch "$PWD" "$offset")" = "$((offset+i))"
    done
done
echo 'Local scheduler stub verified four uncapped arrays, eight boundary IDs and repeat submission guards.'
