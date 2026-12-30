#!/bin/bash
# Operator bootstrap for a fresh release. Invoked by hpc_git.sh.
set -eo pipefail
umask 077
cd "$1"
branch=$2
rev=$3
shift 3
repo=git@github.com:pjc15111/moment-tree.git
python=python3
local_root=
module_name=python/3.12.14
if [[ ${1:-} == --check ]]; then
    local_root=$2
    shift 2
    repo="file://$local_root"
    python=${LORD_PYTHON:-$local_root/.venv/bin/python}
else
    module avail "$module_name" 2>&1
    module load "$module_name"
fi
set -u
git clone --quiet --depth 1 --single-branch --branch "$branch" "$repo" checkout
if [[ $(git -C checkout rev-parse HEAD) != "$rev" ]]; then
    echo "Branch $branch differs from workstation commit $rev. Push the intended commit first." >&2
    exit 1
fi
printf '%s\n' "$rev" > revision
printf '%s\n' "$branch" > branch
for file in "$@"; do
    [[ -f checkout/$file && ! -e ${file##*/} ]]
    cp "checkout/$file" .
done
args=(-r checkout/requirements-hpc.txt)
if [[ -n $local_root ]]; then
    pin=$(sed -n 's/^slurmlord @ .*@\([0-9a-f]\{40\}\)$/\1/p' checkout/requirements-hpc.txt)
    [[ $pin =~ ^[0-9a-f]{40}$ ]]
    "$python" - "$pin" <<'VERIFY'
from importlib.metadata import distribution
import json,sys
info=json.loads(distribution('slurmlord').read_text('direct_url.json'))
assert info['vcs_info']['commit_id']==sys.argv[1], "Install the pinned Slurmlord revision"
from lord import Pool, parallel, replay
from ndcctools import work_queue
VERIFY
else
    python3 -m venv --symlinks lord-env
    python="$PWD/lord-env/bin/python"
    "$python" -m pip install --disable-pip-version-check "${args[@]}"
    "$python" -m pip check
fi
"$python" -m lord --help >/dev/null
