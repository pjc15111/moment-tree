#!/usr/bin/env bash
# Operator workstation. Sourcing this file only defines the release helper.
# The bundle contains committed branch history. No SSH key is needed on HPC.
mt_git_release() (
    set -euo pipefail
    local release=$1 branch rev pin checkout source stage
    shift
    branch=$(git symbolic-ref --short HEAD)
    git check-ref-format --branch "$branch" >/dev/null
    rev=$(git rev-parse HEAD)
    git diff --quiet HEAD -- || { echo "Commit tracked experiment changes before deploying." >&2; exit 1; }
    stage=$(mktemp -d)
    printf '%s\n' "$rev" > "$stage/revision"
    printf '%s\n' "$branch" > "$stage/branch"
    git bundle create "$stage/code.bundle" "refs/heads/$branch"
    git bundle verify "$stage/code.bundle" >/dev/null
    pin=$(sed -n 's/^slurmlord @ .*@\([0-9a-f]\{40\}\)$/\1/p' requirements-hpc.txt)
    [[ $pin =~ ^[0-9a-f]{40}$ ]]
    checkout=$PWD/.deps/slurmlord
    if [[ -d $checkout/.git ]] && git -C "$checkout" cat-file -e "$pin^{commit}" 2>/dev/null; then
        source="slurmlord @ git+file://$checkout@$pin"
    else
        source=$(cat requirements-hpc.txt)
    fi
    local python=.venv/bin/python
    [[ -x $python ]] || python=python3
    "$python" -m pip wheel --no-deps --no-build-isolation --no-cache-dir --disable-pip-version-check \
        -w "$stage" "$source"
    for file in "$@"; do
        [[ $file =~ ^[a-zA-Z0-9_./-]+$ && $file != /* && $file != *..* ]]
        git cat-file -e "$rev:$file"
        printf '%s\n' "$file" >> "$stage/files"
    done
    if [[ $release == --check ]]; then
        bash hpc_unpack.sh "$stage" --check
        echo "Verified local Git release $stage at $rev"
    else
        [[ $release =~ ^/scratch/joc02012/pjc15111/moment-tree/smol-v1/releases/smol-[a-z0-9]+-[a-zA-Z0-9]{8}$ ]]
        rsync -rt "$stage/" "hpc:$release/"
        ssh hpc "bash -l -s -- $release" < hpc_unpack.sh
        echo "Staged $branch at $rev in $release"
    fi
)
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    set -euo pipefail
    cd "$(dirname "$0")"
    if [[ ${1:-} == --check ]]; then
        mt_git_release --check
    else
        [[ $# == 0 ]] || exit 2
        root=/scratch/joc02012/pjc15111/moment-tree/smol-v1
        release=$(ssh hpc "umask 077 && mkdir -p $root/releases && mktemp -d $root/releases/smol-git-XXXXXXXX")
        mt_git_release "$release"
    fi
fi
