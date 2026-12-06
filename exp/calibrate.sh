# Runs the lab's calibrate.py on scored rollouts and keeps its report and outputs: sh exp/calibrate.sh <rollouts> <out dir> [split] [tasks file]
set -e
rollouts=$1
out=$2
split=${3:-train}
[ -f "$rollouts" ] && [ -n "$out" ] || { echo "usage: sh exp/calibrate.sh <rollouts> <out dir> [train|heldout] [tasks file]"; exit 2; }
lab=$(cd "$(dirname "$0")/../env/lab" && pwd)
tasks=${4:-$lab/data/tasks.jsonl}
[ -f "$tasks" ] || { echo "no tasks file: $tasks"; exit 2; }
"${PYTHON:-python3}" -c 'import json, sys
ids = {json.loads(x)["task_id"] for x in open(sys.argv[2]) if x.strip()}
missing = sorted({json.loads(x)["task_id"] for x in open(sys.argv[1]) if x.strip()} - ids)
if missing:
    sys.exit(f"{len(missing)} rollout tasks are not in {sys.argv[2]}: {missing[:5]}")' "$rollouts" "$tasks"
mkdir -p "$out"
"${PYTHON:-python3}" "$lab/tools/calibrate.py" --env "$lab/solutions/sql_env.py" --rollouts "$rollouts" --split "$split" --tasks "$tasks" > "$out/report.txt"
cp "$lab/out/passrate_$split.csv" "$lab/out/passrate_hist_$split.csv" "$lab/out/keep_$split.jsonl" "$out/"
cat "$out/report.txt"
