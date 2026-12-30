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
if [[ ${1:-} == --check ]]; then
    local_root=$2
    shift 2
    repo="file://$local_root"
    if [[ -x $local_root/.venv/bin/python ]]; then python=$local_root/.venv/bin/python; fi
else
    module avail python/3.12.14 2>&1
    module load python/3.12.14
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
fi
"$python" -m pip install --disable-pip-version-check --no-cache-dir --target "$PWD/lord-deps" "${args[@]}"
PYTHONPATH="$PWD/lord-deps" "$python" -m lord --help >/dev/null
