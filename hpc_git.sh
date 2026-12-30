#!/usr/bin/env bash
# Operator workstation. Sourcing this file only defines the release helper.
# The operator pushes the experiment branch before deploying.
mt_git_release() (
    set -euo pipefail
    local release=$1 branch rev file stage
    shift
    branch=$(git symbolic-ref --short HEAD)
    git check-ref-format --branch "$branch" >/dev/null
    rev=$(git rev-parse HEAD)
    git diff --quiet HEAD -- || { echo "Commit tracked experiment changes before deploying." >&2; exit 1; }
    [[ $branch =~ ^[a-zA-Z0-9_./-]+$ ]] || { echo "Use a simple branch name for SSH transfer." >&2; exit 2; }
    for file in "$@"; do
        [[ $file =~ ^[a-zA-Z0-9_./-]+$ && $file != /* && $file != *..* ]]
        git cat-file -e "$rev:$file"
    done
    if [[ $release == --check ]]; then
        stage=$(mktemp -d)
        bash hpc_unpack.sh "$stage" "$branch" "$rev" --check "$PWD" "$@"
        echo "Verified local Git release $stage at $rev"
    else
        [[ $release =~ ^/scratch/joc02012/pjc15111/moment-tree/smol-v1/releases/smol-[a-z0-9]+-[a-zA-Z0-9]{8}$ ]]
        ssh hpc "bash -l -s -- $release $branch $rev $*" < hpc_unpack.sh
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
