#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source smol-env.sh
set -u
[[ $run =~ ^smol-(night|atten|rank32)-[a-zA-Z0-9]{8}$ ]]
count=86
if [[ $run != smol-night-* ]]; then count=43; fi
task=${1:-0}
[[ $task =~ ^(0|[1-9][0-9]?)$ ]] && (( task < count )) || exit 2
if (( task == 0 )); then
    data="$root/transport-data-v1"
    while read -r digest name; do
        [[ -s "$data/$name" ]] || { echo "Missing $name" >&2; exit 1; }
    done < input.sha256
    for i in {2..12}; do
        printf -v name "finewebedu_train_%06d.bin" "$i"
        [[ -s "$data/$name" ]] || { echo "Missing $name" >&2; exit 1; }
    done
    "$py" -S night_plan.py "$run" > "$out/tasks.csv"
    [[ $(wc -l < "$out/tasks.csv") == $((count+1)) ]]
else
    [[ -d "$out/submission-$((task-1))" ]] || exit 1
fi
opts=(--cpus-per-task=1)
if [[ $run == smol-night-* ]]; then
    gpu='a30|a100|l40'
    if (( task < 32 )); then gpu='a100|l40'; fi
    opts=(--constraint="$gpu" --prefer=a100)
fi
guard="$out/submission-$task"
if [[ -s "$guard/job" ]]; then cat "$guard/job"; exit 0; fi
if ! mkdir "$guard"; then
    echo "Unknown submission for task $task. Check the queue before retrying." >&2
    exit 1
fi
job=$(sbatch --parsable --job-name="mt-${run#smol-}" "${opts[@]}" \
    --output="$out/%j_$task.out" night.sbatch "$PWD" "$task" "$count")
job=${job%%;*}
[[ $job =~ ^[0-9]+$ ]]
echo "GPU job $job task $task release $run" | tee "$guard/job" | tee -a "$out/run.txt"
