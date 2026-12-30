# Sourced from a staged release on the login or compute node.
umask 077
root=/scratch/joc02012/pjc15111/moment-tree/smol-v1
run=${PWD##*/}
if [[ $run == smol-fraction-* && -L training-env ]]; then
    root="$HOME/moment-tree"
fi
# Slurm may expose a physical GPFS path for the same scratch directory.
if [[ $run != smol-* || ! . -ef "$root/releases/$run" ]]; then
    printf 'Invalid release directory %s (expected %s)\n' "$PWD" "$root/releases/$run" >&2
    exit 2
fi
out="$HOME/moment-tree/results/$run"
venv="$HOME/moment-tree/envs/python_3.12.14-torch291-cu126-v1"
deps="$root/deps-v1"
work="$root/tmp/$run/${SLURM_JOB_ID:-setup}"
export PYTORCH_KERNEL_CACHE_PATH="$work/torch/kernels"
mkdir -p "$work" "$out" "$PYTORCH_KERNEL_CACHE_PATH" "$work/cache/torch/kernels"
export TMPDIR="$work" TMP="$work" TEMP="$work"
export TRITON_HOME="$work" TRITON_CACHE_DIR="$work/triton" CUDA_CACHE_PATH="$work/cuda"
export TORCH_HOME="$work/torch" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export HF_HOME="$work/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache" PIP_CACHE_DIR="$work/pip"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
# Batch Bash inherits the submission environment without running login hooks.
if ! type module >/dev/null 2>&1; then
    if [[ -n ${MODULESHOME:-} && -r $MODULESHOME/init/bash ]]; then
        source "$MODULESHOME/init/bash"
    elif [[ -n ${LMOD_DIR:-} && -r $LMOD_DIR/../init/bash ]]; then
        source "$LMOD_DIR/../init/bash"
    fi
fi
if type module >/dev/null 2>&1; then
    module load python/3.12.14
elif [[ :${LOADEDMODULES:-}: != *:python/3.12.14:* ]]; then
    echo "Cannot initialize modules and Python 3.12.14 was not inherited" >&2
    exit 1
fi
py="$venv/bin/python"
if [[ $run == smol-fraction-* && -L training-env ]]; then
    py="$PWD/training-env/bin/python"
    [[ -f $py ]] || { echo "Missing training interpreter $py" >&2; exit 1; }
elif [[ ! -f $venv/.ready ]]; then
    echo "Missing PyTorch readiness marker $venv/.ready" >&2
    exit 1
fi
# Current Git releases include an isolated Slurmlord installation.
if [[ -d "$PWD/lord-deps/lord" ]]; then
    export PYTHONPATH="$PWD/lord-deps"
fi
