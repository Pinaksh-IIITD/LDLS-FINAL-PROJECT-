# After a retune of the train task list: writes the old rollout rows of the tasks that stay, in task-list order,
# so that "sampler --resume" on that file samples only the new tasks. Every kept row must have exactly the
# prompt_ids of the new sampler/prompts.jsonl. With --new it instead copies the rows of the new tasks only.
# Usage: keep_rows.py --out FILE OLD.jsonl...            (before sampling)
#        keep_rows.py --new --out FILE FULL.jsonl OLD.jsonl...  (after sampling)
import argparse
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--new", action="store_true")
ap.add_argument("--prompts", default=str(root / "sampler" / "prompts.jsonl"))
args = ap.parse_args()


def fail(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def read_rows(paths):
    rows = {}
    for path in paths:
        for line in open(path):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["task_id"] in rows:
                fail(f"{row['task_id']} appears twice")
            rows[row["task_id"]] = (row, line if line.endswith("\n") else line + "\n")
    return rows


prompts = [json.loads(line) for line in open(args.prompts) if line.strip()]
train = [p for p in prompts if p["split"] == "train"]
if len({p["prompt_variant"] for p in train}) != 1:
    fail("prompts mix variants")

if Path(args.out).exists():
    fail(f"{args.out} exists")

if args.new:
    full = read_rows(args.files[:1])
    old = read_rows(args.files[1:])
    picked = [p for p in train if p["task_id"] not in old]
    lines = []
    for p in picked:
        if p["task_id"] not in full:
            fail(f"{p['task_id']} is not sampled yet")
        row, line = full[p["task_id"]]
        if row["prompt_ids"] != p["hf_ids"]:
            fail(f"{p['task_id']}: prompt_ids differ from {args.prompts}")
        lines.append(line)
    Path(args.out).write_text("".join(lines))
    print(f"new tasks: {len(lines)}  rows written to {args.out}")
    sys.exit(0)

old = read_rows(args.files)
kept = [p for p in train if p["task_id"] in old]
new = [p["task_id"] for p in train if p["task_id"] not in old]
dropped = sorted(set(old) - {p["task_id"] for p in train})
lines = []
for p in kept:
    row, line = old[p["task_id"]]
    if row["prompt_ids"] != p["hf_ids"]:
        fail(f"{p['task_id']}: prompt_ids differ from {args.prompts}")
    lines.append(line)
Path(args.out).write_text("".join(lines))
print(f"kept: {len(kept)}  new: {len(new)}  dropped: {len(dropped)}  train tasks: {len(train)}")
print("new: " + " ".join(new))
print("dropped: " + " ".join(dropped))
