#!/usr/bin/env bash
# Timing harness (PLAN.md I7): runs the sampler in one mode on a fixed task set under /usr/bin/time -v
# and appends one row to results/timing.csv. Usage: scripts/timing.sh a1|naive|a1+a2 [SHARD] [THREADS]
# a1+a2 is A1 with the A2 grammar (sampler --mode a1 --a2 grammar).
# The default shard 1/53 is 4 train tasks (T01-01, T07-04, T13-07, T20-04), 32 rollouts.
set -euo pipefail
cd "$(dirname "$0")/.."

mode=$1
shard=${2:-1/53}
threads=${3:-4}
out=${TIMING_CSV:-results/timing.csv}

if [ -n "$(swapon --show 2>/dev/null)" ] && [ "${ALLOW_SWAP:-0}" != 1 ]; then
    echo "swap is on: run 'sudo swapoff -a' first (laptop rules)" >&2
    exit 1
fi
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)
[ "$gov" = performance ] || echo "warning: CPU governor is $gov, not performance" >&2

flags=(--mode "$mode")
[ "$mode" = a1+a2 ] && flags=(--mode a1 --a2 grammar)

tmp=$(mktemp -d)
/usr/bin/time -v build/bin/sampler --split train --shard "$shard" --n 8 --round 0 "${flags[@]}" \
    --threads "$threads" --out "$tmp/rollouts.jsonl" --stats "$tmp/stats.json" 2> "$tmp/log"
rss_kb=$(grep "Maximum resident" "$tmp/log" | awk '{print $NF}')

python3 - "$tmp/stats.json" "$rss_kb" "$out" <<'PY'
import csv
import datetime
import json
import os
import sys

stats = json.load(open(sys.argv[1]))
cols = ["mode", "tasks", "rollouts", "wall_s", "rollouts_per_hour", "prefill_tokens_per_task", "decode_tok_s",
        "peak_rss_mb", "threads", "host", "date"]
row = {k: stats[k] for k in cols if k in stats}
row["peak_rss_mb"] = round(int(sys.argv[2]) / 1024, 1)
row["date"] = datetime.date.today().isoformat()
for k in ["wall_s", "rollouts_per_hour", "prefill_tokens_per_task", "decode_tok_s"]:
    row[k] = round(row[k], 3)
new = not os.path.exists(sys.argv[3])
os.makedirs(os.path.dirname(sys.argv[3]) or ".", exist_ok=True)
with open(sys.argv[3], "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()
    w.writerow(row)
print(row)
PY
rm -rf "$tmp"
