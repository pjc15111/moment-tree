#!/bin/bash
# Human-operated login-node setup from the exact Git archive.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
revision=$1
action=$2
[[ $revision =~ ^[0-9a-f]{40}$ && ( $action == --launch || $action == --prepare-only ) ]]
base="$HOME/moment-tree"
legacy=/scratch/joc02012/pjc15111/moment-tree/smol-v1
mkdir -p "$base"/{envs,results,releases,transport-data-v1,tmp,cache}
export TMPDIR="$base/tmp" PIP_CACHE_DIR="$base/cache/pip" PYTHONNOUSERSITE=1
unset PYTHONPATH
export PIP_DISABLE_PIP_VERSION_CHECK=1
exec 9>"$base/tmp/fraction-setup.lock"
flock -n 9 || { echo "Another fractional deployment is in progress." >&2; exit 1; }
trap 'echo "Setup failed on line $LINENO after ${SECONDS}s." >&2' ERR
source transport/fraction_files.sh
echo "[2/6] Checking Python modules and cached training packages"
module avail python/3.12.14 python/3.14.6 2>&1
module load python/3.12.14
python3 -S transport/fraction_plan.py | cmp - report/data/fraction-plan.csv
training_ready() {
    [[ -f $1/bin/python ]] && "$1/bin/python" - <<'PY'
from importlib.metadata import version
import sys
assert sys.version_info[:2] == (3, 12)
assert version("torch").split("+")[0] == "2.9.1"
print("Found torch", version("torch"), "and numpy", version("numpy"))
PY
}
cpu="$base/envs/fraction-py312-torch291-cpu"
shared="$base/envs/python_3.12.14-torch291-cu126-v1"
train=$cpu
if training_ready "$cpu"; then
    echo "Using $cpu"
elif training_ready "$shared"; then
    train=$shared
    echo "Using $shared"
else
    echo "No compatible training environment found. Will prepare $cpu after input checks."
fi
module swap python/3.12.14 python/3.14.6
python3 -c 'import sys; assert sys.version_info[:2] == (3,14)'
module swap python/3.14.6 python/3.12.14
echo "[3/6] Checking inputs and importing missing files from the previous deployment"
data="$base/transport-data-v1"
wheel=ndcctools_workqueue-7.17.8-cp314-cp314-linux_x86_64.whl
# Only import legacy artifacts with the expected content. Never change scratch.
cache_input() {
    local name=$1 digest=$2 src dest="$data/$1"
    shift 2
    if [[ -s $dest && -f $dest.$digest.ok && $dest.$digest.ok -nt $dest ]]; then
        echo "Cached $name"
        return
    fi
    for src in "$dest" "$@"; do
        [[ -s $src ]] || continue
        echo "Verifying $src"
        if [[ $src != "$dest" ]]; then
            cp "$src" "$dest.part"
            src="$dest.part"
        fi
        if echo "$digest  $src" | sha256sum -c -; then
            if [[ $src != "$dest" ]]; then mv "$src" "$dest"; fi
            touch "$dest.$digest.ok"
            return
        fi
        if [[ $src == "$dest" ]]; then break; fi
    done
    echo "Missing or mismatched $dest. No manager submitted." >&2
    exit 1
}
cache_input mini-bytes.pt 2b12ad216cf061bc5033da4149e1aa7e6ad8e276ea1d2dc55e2c50b6f210abfd "$legacy"/releases/smol-fraction-*/mini-bytes.pt
cache_input "$wheel" a3ecbb3e7d0009ba4c77032b21aea91db3dd228e32542ae5eded08dc97f850e8 "$legacy"/releases/smol-fraction-*/"$wheel"
while read -r digest name; do
    case "$name" in wmt[123].bin) continue ;; esac
    cache_input "$name" "$digest" "$legacy/transport-data-v1/$name"
done < transport/input.sha256
echo "[4/6] Preparing training Python (+${SECONDS}s)"
if ! training_ready "$train"; then
    python3 -m venv --symlinks "$cpu"
    "$cpu/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
    "$cpu/bin/python" -m pip install numpy
    "$cpu/bin/python" -m pip check
    training_ready "$cpu"
fi
echo "[5/6] Checking Slurmlord and Work Queue (+${SECONDS}s)"
module swap python/3.12.14 python/3.14.6
key=$(sha256sum requirements-hpc.txt | cut -c1-16)
lord="$base/envs/fraction-py314-wq7178-$key"
if [[ ! -f $lord/.ready || ! -f $lord/bin/work_queue_worker || ! -f $lord/bin/python ]]; then
    echo "Installing into $lord"
    python3 -m venv --symlinks "$lord"
    "$lord/bin/python" -m pip install -r requirements-hpc.txt "$data/$wheel"
    "$lord/bin/python" -m pip check
    "$lord/bin/python" -m lord --help >/dev/null
    touch "$lord/.ready"
else
    echo "Reusing $lord"
fi
module unload python/3.14.6
release=$(mktemp -d "$base/releases/smol-fraction-XXXXXXXX")
cp "${files[@]}" "$release/"
ln -s "$data/mini-bytes.pt" "$release/mini-bytes.pt"
ln -s "$train" "$release/training-env"
ln -s "$lord" "$release/lord-env"
echo "$revision" > "$release/revision"
echo "[6/6] Release $release (+${SECONDS}s)"
echo "Results $base/results/${release##*/}"
echo "Launch from HPC with bash -l $release/fraction_submit.sh"
if [[ $action == --prepare-only ]]; then exit 0; fi
echo "Submitting one Slurmlord manager. Check run.txt before retrying if disconnected."
exec bash -l "$release/fraction_submit.sh" 9>&-
