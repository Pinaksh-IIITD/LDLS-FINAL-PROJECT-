#!/bin/bash
# Held-out evaluation of one QLoRA round-1 model in the isolated shadow copy, with the project's protocol
# (final-project-scripts/eval-r2.sh and bonus-eval-r3.sh): load check on shard 1/40, then 3 shards of 16 samples at
# 4 threads, validation of every shard, scoring and validation of the scored file, and hashes. Run from shadow/.
set -euo pipefail
m=$1
PY=.venv/bin/python
d=data/eval/$m/parts
e=results/qlora/eval
mkdir -p "$d" "$e"
echo "start $(date -Is) on $(hostname)"
sha256sum -c --ignore-missing models/models.lock
grep -q "  adapters/$m.gguf$" models/models.lock
build/bin/sampler --split heldout --shard 1/40 --n 16 --threads 4 --lora adapters/$m.gguf --adapter $m \
    --out $e/loadcheck-$m.jsonl 2> $e/loadcheck-$m.log
$PY tools/validate.py $e/loadcheck-$m.jsonl --kind rollouts --policy $m --lock models/models.lock --split heldout --shard 1/40
echo "load check passed at $(date -Is)"
for k in 1 2 3; do
    f=$d/shard-$k
    resume=()
    if [ -s "$f.jsonl" ]; then resume=(--resume); fi
    date "+%Y-%m-%dT%H:%M:%S" >> "$f.times"
    /usr/bin/time -v -o "$f.time" build/bin/sampler --split heldout --shard "$k/3" --n 16 --threads 4 \
        --lora adapters/$m.gguf --adapter $m --out "$f.jsonl" "${resume[@]}" 2>> "$f.log"
    date "+%Y-%m-%dT%H:%M:%S" >> "$f.times"
    if ! $PY tools/validate.py "$f.jsonl" --policy $m --lock models/models.lock --split heldout --shard "$k/3" > "$f.validate" 2>&1; then
        cat "$f.validate"
        exit 1
    fi
    echo "shard $k/3 done at $(date -Is): $(grep -E 'Maximum resident|Elapsed' "$f.time" | tr -s ' ' | tr '\n' ' ')"
done
$PY exp/score.py $d/shard-1.jsonl $d/shard-2.jsonl $d/shard-3.jsonl --split heldout --out data/eval/$m/rollouts.jsonl \
    | tee $e/score-$m.log
$PY tools/validate.py data/eval/$m/rollouts.jsonl --policy $m --lock models/models.lock --split heldout
sha256sum adapters/$m/adapter_model.safetensors adapters/$m.gguf $d/shard-1.jsonl $d/shard-2.jsonl $d/shard-3.jsonl \
    data/eval/$m/rollouts.jsonl | tee $e/$m-sha256.txt
echo "done $(date -Is)"
