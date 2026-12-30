#!/bin/bash
# Exercise both cold and warm setup using local files and stub package metadata.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
export HOME="$tmp/home"
mkdir -p "$HOME" "$tmp/src/transport" "$tmp/src/report/data" "$tmp/bin" "$tmp/legacy/transport-data-v1"
source transport/fraction_files.sh
cp --parents "${files[@]}" requirements-hpc.txt report/data/fraction-plan.csv transport/fraction_files.sh "$tmp/src"
cd "$tmp/src"
printf 'test\n' > "$tmp/sample"
digest=$(sha256sum "$tmp/sample" | cut -d' ' -f1)
sed -E "s|^legacy=.*|legacy=$tmp/legacy|; s/[a-f0-9]{64}/$digest/g" "$OLDPWD/transport/fraction_setup.sh" > transport/fraction_setup.sh
sed -E "s/^[a-f0-9]{64}/$digest/" "$OLDPWD/transport/input.sha256" > transport/input.sha256
while read -r hash name; do cp "$tmp/sample" "$tmp/legacy/transport-data-v1/$name"; done <transport/input.sha256
mkdir -p "$tmp/legacy/releases/smol-fraction-TEST0001"
for file in ndcctools_workqueue-7.17.8-cp314-cp314-linux_x86_64.whl mini-bytes.pt; do
    cp "$tmp/sample" "$tmp/legacy/releases/smol-fraction-TEST0001/$file"
done
function module() { true; }
export -f module
cat > "$tmp/bin/python3" <<'STUB'
#!/bin/bash
case "$1" in
    -S) exec "$REAL_PYTHON" "$@" ;;
    -c) exit 0 ;;
    -m)
        [[ $2 == venv ]] || exit 1
        mkdir -p "$4/bin"
        cp "$HOME/../bin/mock" "$4/bin/python"
        touch "$4/bin/work_queue_worker" ;;
    *) exit 1 ;;
esac
STUB
cat > "$tmp/bin/mock" <<'STUB'
#!/bin/bash
if [[ $1 == - ]]; then cat >/dev/null; else echo "$*" >>"$HOME/calls"; fi
STUB
chmod +x "$tmp/bin/"*
export REAL_PYTHON="$(command -v python3)" PATH="$tmp/bin:$PATH"
run_setup=(bash transport/fraction_setup.sh 1111111111111111111111111111111111111111 --prepare-only)
"${run_setup[@]}" > "$tmp/cold"
grep -q 'torch==2.9.1' "$HOME/calls"
cp "$HOME/calls" "$tmp/expected"
mv "$tmp/legacy" "$tmp/old"
"${run_setup[@]}" > "$tmp/warm"
grep -q 'Reusing' "$tmp/warm"
cmp "$HOME/calls" "$tmp/expected"
for dir in "$HOME"/moment-tree/releases/*; do
    (cd "$dir"; source smol-env.sh; [[ -f $py && -f lord-env/bin/python && -s mini-bytes.pt && $root == "$HOME/moment-tree" ]])
done
echo "Cold setup and cached retry passed without Slurm or network access."
