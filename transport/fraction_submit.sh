#!/bin/bash
# Human operator only. Re-running the same staged script skips recorded arrays.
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
for offset in 0 512 1024 1536; do
    guard="$out/submission-$offset"
    if [[ -s "$guard/job" ]]; then
        cat "$guard/job"
        continue
    fi
    if ! mkdir "$guard"; then
        echo "Unknown submission status at offset $offset. Check the queue before retrying." >&2
        exit 1
    fi
    if ! job=$(sbatch --parsable --output="$out/%A_%a.out" fraction.sbatch "$PWD" "$offset"); then
        echo "Submission failed at offset $offset. Check the queue and $guard before retrying." >&2
        exit 1
    fi
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]]
    echo "CPU array $job, tasks $offset-$((offset+511)), release $run" | tee "$guard/job" | tee -a "$out/run.txt"
done
