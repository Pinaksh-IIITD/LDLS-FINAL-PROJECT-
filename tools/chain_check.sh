#!/usr/bin/env bash
# M1 gate (team/MERGE.md): fixture rollouts -> score -> pairs -> prepass dry run -> training dry runs, validated after every step.
# Writes only into $TMPDIR/chain/ and stops at the first failure. SAMPLE=1 samples the 3 tasks again instead of using the fixture.
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
set -euo pipefail
cd "$(dirname "$0")/.."

py=${PY:-python}
C=${TMPDIR:-/tmp}/chain
k=$(grep -o -- '--shard [0-9]*/71' fixtures/README.md | head -1 | sed 's#--shard \([0-9]*\)/71#\1#')
shard="$k/71"
rm -rf "$C"
mkdir -p "$C/data/r0/parts" "$C/adapters"

step() { echo "== $*"; }

raw=fixtures/rollouts_small.jsonl
if [ "${SAMPLE:-0}" = 1 ]; then
    step "1. sampler, --split train --shard $shard"
    sha256sum -c --ignore-missing --quiet models/models.lock
    raw=$C/data/r0/parts/shard-$k.jsonl
    build/bin/sampler --split train --shard "$shard" --n 8 --round 0 --out "$raw" 2> "$C/sampler.log"
else
    step "1. fixture $raw (--shard $shard)"
fi
"$py" tools/validate.py "$raw" --lock models/models.lock --split train --shard "$shard"

step "2. exp/score.py"
"$py" exp/score.py "$raw" --split train --shard "$shard" --out "$C/data/r0/rollouts.jsonl"
"$py" tools/validate.py "$C/data/r0/rollouts.jsonl" --lock models/models.lock --split train --shard "$shard"

step "3. exp/mine_pairs.py"
"$py" exp/mine_pairs.py "$C/data/r0/rollouts.jsonl" --out "$C/data/r0/pairs.jsonl"
"$py" tools/validate.py "$C/data/r0/pairs.jsonl" --rollouts "$C/data/r0/rollouts.jsonl"
pairs=$(grep -c . "$C/data/r0/pairs.jsonl" || [ $? -eq 1 ])
if [ "$pairs" -lt 1 ]; then
    echo "no DPO pair from shard $shard: move the fixture to the next shard (PLAN.md I2)" >&2
    exit 1
fi
echo "pairs: $pairs"

step "4. rl/prepass.py --dry-run"
"$py" rl/prepass.py --rollouts "$C/data/r0/rollouts.jsonl" --dry-run
"$py" tools/validate.py "$C/data/r0/prepass-base.jsonl" --rollouts "$C/data/r0/rollouts.jsonl"

step "5. rl/train.py --dry-run (dpo, b2, naive_b2)"
common=(--round 1 --dry-run --rollouts "$C/data/r0/rollouts.jsonl" --prepass "$C/data/r0/prepass-base.jsonl")
"$py" rl/train.py --loss dpo --out "$C/adapters/dpo-r1" "${common[@]}" --pairs "$C/data/r0/pairs.jsonl"
"$py" rl/train.py --loss b2 --out "$C/adapters/b2-r1" "${common[@]}"
"$py" rl/train.py --loss naive_b2 --out "$C/adapters/naive-r1" "${common[@]}"
"$py" tools/validate.py "$C/adapters/dpo-r1" "$C/adapters/b2-r1" "$C/adapters/naive-r1"
for a in dpo-r1 b2-r1 naive-r1; do
    steps=$(($(grep -c . "$C/adapters/$a/train_log.csv") - 1))
    if [ "$steps" -lt 1 ]; then
        echo "$a: train_log.csv has no step" >&2
        exit 1
    fi
    echo "$a: $steps steps"
done

echo "chain check passed (shard $shard, $pairs pairs)"
