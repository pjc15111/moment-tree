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
wheel=ndcctools_workqueue-7.17.8-cp314-cp314-linux_x86_64.whl
module_name=python/3.12.14
if [[ " $* " == *" transport/fraction_lord.py "* ]]; then
    module_name=python/3.14.6
fi
if [[ ${1:-} == --check ]]; then
    local_root=$2
    shift 2
    repo="file://$local_root"
    if [[ -x $local_root/.venv/bin/python ]]; then python=$local_root/.venv/bin/python; fi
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
    args=(--no-index --no-build-isolation --no-deps "slurmlord @ git+file://$local_root/.deps/slurmlord@$pin")
    args+=(--target "$PWD/lord-deps")
    export PYTHONPATH="$PWD/lord-deps"
else
    if [[ $module_name == python/3.14.6 ]]; then
        [[ -s $wheel ]]
        args+=("$PWD/$wheel")
    fi
    python3 -m venv --symlinks lord-env
    python="$PWD/lord-env/bin/python"
fi
"$python" -m pip install --disable-pip-version-check --no-cache-dir "${args[@]}"
"$python" -m lord --help >/dev/null
if [[ -n $local_root ]]; then
    "$python" -c 'from lord import Pool, parallel, replay; import parsl'
else
    "$python" -m pip check
fi
