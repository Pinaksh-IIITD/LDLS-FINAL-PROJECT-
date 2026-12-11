#!/bin/bash
# Bonus stage 3: held-out evaluation of dpo-r3 with the settings of every main evaluation (40 held-out tasks, 16
# completions each, three shards, 4 threads, the locked GGUF), then score, the bonus summary and validation.
# A load check on held-out shard 1/40 runs first. Every step must succeed; the script stops at the first failure.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
PY=.venv/bin/python
m=dpo-r3
d=data/eval/$m/parts
mkdir -p "$d" results/bonus/eval
echo "start $(date -Is) on $(hostname), commit $(git rev-parse HEAD)"
sha256sum -c --ignore-missing models/models.lock
grep -q "  adapters/$m.gguf$" models/models.lock
build/bin/sampler --split heldout --shard 1/40 --n 16 --threads 4 --lora adapters/$m.gguf --adapter $m \
    --out results/bonus/eval/loadcheck-$m.jsonl 2> results/bonus/eval/loadcheck-$m.log
$PY tools/validate.py results/bonus/eval/loadcheck-$m.jsonl --kind rollouts --policy $m --lock models/models.lock --split heldout --shard 1/40
echo "load check passed at $(date -Is)"
for k in 1 2 3; do
    f=$d/shard-$k
    resume=()
    if [ -s "$f.jsonl" ]; then resume=(--resume); fi
    date "+%Y-%m-%dT%H:%M:%S" >> "$f.times"
    /usr/bin/time -v -o "$f.time" build/bin/sampler --split heldout --shard "$k/3" --n 16 --threads 4 \
        --lora adapters/$m.gguf --adapter $m --out "$f.jsonl" "${resume[@]}" 2>> "$f.log"
    echo "sampler exit 0" > "$f.status"
    date "+%Y-%m-%dT%H:%M:%S" >> "$f.times"
    if ! $PY tools/validate.py "$f.jsonl" --policy $m --lock models/models.lock --split heldout --shard "$k/3" > "$f.validate" 2>&1; then
        cat "$f.validate"
        exit 1
    fi
    echo "validate exit 0" >> "$f.status"
    echo "shard $k/3 done at $(date -Is): $(grep -E 'Maximum resident|Elapsed' "$f.time" | tr -s ' ' | tr '\n' ' ')"
done
$PY exp/score.py $d/shard-1.jsonl $d/shard-2.jsonl $d/shard-3.jsonl --split heldout --out data/eval/$m/rollouts.jsonl \
    | tee results/bonus/eval/score-$m.log
$PY tools/validate.py data/eval/$m/rollouts.jsonl --policy $m --lock models/models.lock --split heldout
$PY exp/eval.py --bonus | tee results/bonus/eval/eval-$m.log
$PY tools/validate.py results/eval/$m.jsonl results/eval/bonus.csv
sha256sum $d/shard-1.jsonl $d/shard-2.jsonl $d/shard-3.jsonl data/eval/$m/rollouts.jsonl results/eval/$m.jsonl \
    results/eval/bonus.csv | tee results/bonus/eval/$m-sha256.txt
echo "done $(date -Is)"
