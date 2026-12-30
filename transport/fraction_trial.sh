#!/bin/bash
# The Work Queue runner stays on 3.14. Only the training child changes module.
set -eo pipefail
unset VIRTUAL_ENV PYTHONPATH
if ! type module >/dev/null 2>&1; then
    source "${MODULESHOME:?}/init/bash"
fi
module unload python/3.14.6
source smol-env.sh
set -u
exec "$py" -u fraction.py "$1" "$out" "$root/transport-data-v1"
