#!/bin/bash
# Bonus stage 1: round-2 training rollouts from the locked dpo-r2 adapter (212 train tasks x 8, three shards on this
# laptop, same settings as round 1), C1 on shard 1, then score, calibrate, mine pairs, validate and audit.
# Every step must succeed; the script stops at the first failure.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
PY=.venv/bin/python
mkdir -p data/r2/parts results/bonus/gate
echo "start $(date -Is) on $(hostname), commit $(git rev-parse HEAD)"
sha256sum -c --ignore-missing models/models.lock
grep -q "^8d35ce494dff46da0865914e88e28a31351e6d4843b7f85f94d0a84285e36d92  adapters/dpo-r2.gguf$" models/models.lock
for k in 1 2 3; do
    f=data/r2/parts/shard-$k
    resume=()
    if [ -s "$f.jsonl" ]; then resume=(--resume); fi
    date "+%Y-%m-%dT%H:%M:%S" >> "$f.times"
    set +e
    /usr/bin/time -v -o "$f.time" build/bin/sampler --split train --shard "$k/3" --n 8 --round 2 --threads 4 \
        --lora adapters/dpo-r2.gguf --adapter dpo-r2 --out "$f.jsonl" "${resume[@]}" 2>> "$f.log"
    e=$?
    set -e
    echo "sampler exit $e" > "$f.status"
    date "+%Y-%m-%dT%H:%M:%S" >> "$f.times"
    [ "$e" -eq 0 ] || { echo "shard $k: sampler failed ($e)"; exit 1; }
    set +e
    $PY tools/validate.py "$f.jsonl" --policy dpo-r2 --lock models/models.lock --split train --shard "$k/3" > "$f.validate" 2>&1
    v=$?
    set -e
    echo "validate exit $v" >> "$f.status"
    [ "$v" -eq 0 ] || { echo "shard $k: validation failed"; cat "$f.validate"; exit 1; }
    echo "shard $k/3 done at $(date -Is): $(grep -E 'Maximum resident|Elapsed' "$f.time" | tr -s ' ' | tr '\n' ' ')"
    if [ "$k" = 1 ]; then
        checks/c1_rescore/run_c1.sh "$f.jsonl" r2-shard-1 --lora adapters/dpo-r2.gguf > results/bonus/gate/c1-r2-shard-1.log 2>&1
        echo "C1 on shard 1 passed at $(date -Is)"
    fi
done
$PY exp/score.py data/r2/parts/shard-1.jsonl data/r2/parts/shard-2.jsonl data/r2/parts/shard-3.jsonl --split train \
    --out data/r2/rollouts.jsonl | tee results/bonus/score-r2.log
$PY tools/validate.py data/r2/rollouts.jsonl --policy dpo-r2 --lock models/models.lock --split train
PYTHON=$PY sh exp/calibrate.sh data/r2/rollouts.jsonl data/r2/calibration | tee results/bonus/calibrate-r2.log
$PY exp/mine_pairs.py data/r2/rollouts.jsonl --out data/r2/pairs.jsonl | tee results/bonus/pairs-r2.log
$PY tools/validate.py data/r2/pairs.jsonl --rollouts data/r2/rollouts.jsonl
$PY -I scripts/bonus/bonus_audit.py --root . --round 2 --policy dpo-r2 --rollouts data/r2/rollouts.jsonl \
    --pairs data/r2/pairs.jsonl --prev data/r0/rollouts.jsonl data/r1/rollouts.jsonl --out results/bonus/gate/audit-r2.json
sha256sum data/r2/parts/shard-1.jsonl data/r2/parts/shard-2.jsonl data/r2/parts/shard-3.jsonl data/r2/rollouts.jsonl \
    data/r2/pairs.jsonl | tee results/bonus/r2-sha256.txt
echo "done $(date -Is)"
