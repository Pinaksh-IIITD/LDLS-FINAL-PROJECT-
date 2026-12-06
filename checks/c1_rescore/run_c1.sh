#!/usr/bin/env bash
# C1: teacher-force at least 20 stored completions with the same model, settings and batch layout as sampling,
# and compare every token's logprob with behavior_logprobs (pass: all within 1e-3). Also records the gap with a
# different layout (each completion alone in one batch), which shows why the layout must match.
# Usage: checks/c1_rescore/run_c1.sh ROLLOUTS NAME [--lora adapters/NAME.gguf]   (C1_DIR: output folder, default results/c1)
set -euo pipefail
cd "$(dirname "$0")/../.."

rollouts=$1
name=$2
dir=${C1_DIR:-results/c1}
shift 2
host=$(python3 -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['sampler']['host'])" "$rollouts")
if [ "$host" != "$(hostname)" ]; then
    echo "C1 must run on the machine that sampled ($host), this is $(hostname)" >&2
    exit 1
fi
mkdir -p "$dir"
build/bin/sampler --rescore "$rollouts" --limit 20 --out "$dir/$name.csv" "$@" | tee "$dir/$name.json"
build/bin/sampler --rescore "$rollouts" --limit 20 --layout full --out "$dir/$name-full-layout.csv" "$@" \
    | tee "$dir/$name-full-layout.json"
grep -q '"pass_1e-3": true' "$dir/$name.json"
