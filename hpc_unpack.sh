#!/bin/bash
# Run in a new, private release directory with a trusted Git bundle.
set -eo pipefail
umask 077
cd "$1"
if [[ ${2:-} != --check ]]; then
    module avail python/3.12.14 2>&1
    module load python/3.12.14
fi
set -u
git clone -q --branch "$(cat branch)" "$PWD/code.bundle" checkout
test "$(git -C checkout rev-parse HEAD)" = "$(cat revision)"
if [[ -f files ]]; then
    while IFS= read -r file; do
        [[ -f checkout/$file && ! -e ${file##*/} ]]
        cp "checkout/$file" .
    done < files
fi
# Install into this release only. Shared training environments stay immutable.
python3 -m pip install --no-index --no-deps --no-cache-dir --target "$PWD/lord-deps" ./slurmlord-*.whl
PYTHONPATH="$PWD/lord-deps" python3 -m lord --help >/dev/null
