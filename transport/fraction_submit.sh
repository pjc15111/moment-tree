#!/bin/bash
# Human operator only. Launch one manager per release.
set -eo pipefail
cd "$(dirname "$0")"
source smol-env.sh
set -u
[[ $run =~ ^smol-fraction-[a-zA-Z0-9]{8}$ ]]
[[ -s mini-bytes.pt ]]
for name in wmt0.bin valid.bin finewebedu_train_000001.bin finewebedu_val_000000.bin ogbg.npz; do
    [[ -s "$root/transport-data-v1/$name" ]] || { echo "Missing $name" >&2; exit 1; }
done
for file in *.py; do "$py" -S -c 'import sys; compile(open(sys.argv[1]).read(),sys.argv[1],"exec")' "$file"; done
"$py" -S fraction_plan.py > "$out/tasks.csv"
[[ $(wc -l < "$out/tasks.csv") == 2049 ]]
set +u
module swap python/3.12.14 python/3.14.6
set -u
guard="$out/submission"
if [[ ${1:-} == --resume ]]; then
    [[ -d $guard ]]
    mv -T "$guard" "$out/submission-$(date +%s)"
elif [[ $# != 0 ]]; then
    exit 2
fi
if ! mkdir "$guard"; then
    echo "Existing launch attempt. Check $out/run.txt and the queue before restarting." >&2
    exit 1
fi
"$PWD/lord-env/bin/python" -m lord launch fraction_lord.py fraction \
    --venv "$PWD/lord-env" --python-module python/3.14.6 -- \
    "$py" "$out" "$root/transport-data-v1" | tee -a "$out/run.txt"
