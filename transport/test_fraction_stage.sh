#!/bin/bash
# Offline launch and restart check. Never contact a Slurm controller.
set -euo pipefail
cd "$(dirname "$0")"
[[ -z ${SLURM_JOB_ID:-} ]]
python=$PWD/../.venv/bin/python
tmp=$(mktemp -d)
export root=$tmp out=$tmp/results py="$python" run=smol-fraction-TEST0001
mkdir "$out" "$tmp/transport-data-v1"
cp fraction_lord.py fraction_plan.py fraction_submit.sh "$tmp"
cd "$tmp"
ln -s "$(dirname "$(dirname "$python")")" lord-env
echo 'function module() { true; }' > smol-env.sh
echo test > mini-bytes.pt
for name in wmt0.bin valid.bin finewebedu_train_000001.bin finewebedu_val_000000.bin ogbg.npz; do
    echo test > "transport-data-v1/$name"
done
mkdir bin
cat > bin/sbatch <<'STUB'
#!/bin/bash
echo "$*" >> "$out/calls"
cat > "$out/manager"
echo 123
STUB
chmod +x bin/sbatch
export PATH="$tmp/bin:$PATH"
bash fraction_submit.sh >/dev/null
if bash fraction_submit.sh 2>/dev/null; then exit 1; fi
test "$(wc -l < "$out/calls")" == 1
grep -q -- '--partition=lo-core' "$out/calls"
grep -q 'fraction_lord.py' "$out/manager"
"$python" - <<'PY'
from fraction_lord import POOL, REQUEST, trial
from fraction_plan import GRID
from lord.submission.executor import workers_needed
assert POOL.executor == 'workqueue'
assert len(GRID) == 2048 and trial.__lord_slurm__[2]['cores'] == 1
assert workers_needed(POOL.capacity(), [REQUEST]*len(GRID)) == POOL.provider['max_blocks'] == 64

PY
cat > fraction.py <<'PY'
import json, os, sys
from pathlib import Path
task = int(sys.argv[1])
assert os.environ["OMP_NUM_THREADS"] == "1"
log = Path(sys.argv[2]) / f"{task:04d}.jsonl"
with log.open("x") as f:
    if task == 1 and not Path("retry").exists():
        f.write("truncated")
        sys.exit(1)
    print(json.dumps(dict(task=task,event="smoke")), file=f)
PY
check=("$python" -m lord invoke fraction_lord.py fraction --local -- "$python" "$out" "$tmp/transport-data-v1" --smoke)
if "${check[@]}" >failure.log 2>&1; then exit 1; fi
grep -q 'Failed trials.*0001' failure.log
touch retry
"${check[@]}"
grep -q truncated "$out"/0001.*.partial
test "$(grep -l smoke "$out"/*.jsonl | wc -l)" == 8
test "$(find "$out" -name '*.partial' | wc -l)" == 1
echo 'Verified one manager launch, Work Queue sizing for 2,048 trials and recovery of a failed trial.'
