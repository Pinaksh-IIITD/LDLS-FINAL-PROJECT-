# Round-0 retune (PLAN.md section 8, 6 Dec): replaces 16 all-wrong train tasks by 16 easier ones made from the lab's own
# templates and quality filters (env/lab/data/make_tasks.py, unchanged) with a separate random stream and new task IDs.
# Every train template keeps at least one task; the held-out rows stay byte-identical. Only tasks after train position 142
# are dropped and the new tasks are appended, so the 3-task fixture stays train --shard 1/71. Run once on the generated list.
# Usage: retune_tasks.py [--tasks FILE] [--scored FILE]
import argparse
import importlib.util
import json
import random
import sqlite3
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
drop = {"T18": 2, "T21": 3, "T22": 3, "T24": 2, "T26": 3, "T27": 3}
add = {"T04": 4, "T11": 4, "T12": 4, "T13": 4}
seed = 20261206

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default=str(root / "env" / "lab" / "data" / "tasks.jsonl"))
ap.add_argument("--scored", help="scored round-0 rollouts: every dropped task must have exactly one row with 8 rewards, all 0")
args = ap.parse_args()


def fail(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


spec = importlib.util.spec_from_file_location("make_tasks", root / "env" / "lab" / "data" / "make_tasks.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)
templates = {t["id"]: t for t in lab.TEMPLATES}

lines = open(args.tasks, encoding="utf-8").read().splitlines(keepends=True)
tasks = [json.loads(line) for line in lines]
ids = {t["task_id"] for t in tasks}
train_before = sorted({t["template_id"] for t in tasks if t["split"] == "train"})

if any(int(t["task_id"].split("-")[1]) > 10 for t in tasks):
    fail("the list is already retuned")
gone = []
for tid, n in drop.items():
    own = sorted(t["task_id"] for t in tasks if t["template_id"] == tid)
    if len(own) <= n:
        fail(f"{tid} has only {len(own)} tasks")
    gone += own[-n:]
if args.scored:
    rows = [json.loads(line) for line in open(args.scored) if line.strip()]
    bad = []
    for t in gone:
        own = [r["rewards"] for r in rows if r["task_id"] == t]
        if len(own) != 1 or len(own[0]) != 8 or any(type(x) not in (int, float) or x != 0 for x in own[0]):
            bad.append(t)
    if bad:
        fail(f"not all-wrong in {args.scored}: {bad}")

rng = random.Random(seed)
ctx = lab.load_context()
conns = [sqlite3.connect(p) for p in lab.DBS]
seen_q = {t["question"] for t in tasks}
seen_sql = {t["gold_sql"] for t in tasks}
new = {}
for tid, n in add.items():
    tpl = templates[tid]
    last = max(int(t["task_id"].split("-")[1]) for t in tasks if t["template_id"] == tid)
    made = []
    for _ in range(300):
        if len(made) == n:
            break
        params = tpl["params"](rng, ctx)
        sql = tpl["sql"].format(**params)
        if sql in seen_sql:
            continue
        seen_sql.add(sql)
        ok, reason = lab.try_task(tpl, params, conns)
        if not ok:
            continue
        question = rng.choice(tpl["q"]).format(**params)
        if question in seen_q:
            continue
        seen_q.add(question)
        made.append({
            "task_id": f"{tid}-{last + len(made) + 1:02d}",
            "question": question,
            "gold_sql": sql,
            "ordered": bool(tpl.get("ordered", False)),
            "tier": tpl["tier"],
            "template_id": tid,
            "split": "train",
        })
    if len(made) < n:
        fail(f"{tid}: only {len(made)} new tasks pass the filters")
    if {t["task_id"] for t in made} & ids:
        fail(f"{tid}: new task IDs already exist")
    new[tid] = made

out = [line for t, line in zip(tasks, lines) if t["task_id"] not in gone]
out += [json.dumps(x, ensure_ascii=False) + "\n" for made in new.values() for x in made]

after = [json.loads(line) for line in out]
if sum(t["split"] == "train" for t in after) != sum(t["split"] == "train" for t in tasks):
    fail("train task count changed")
if [x for x in out if '"split": "heldout"' in x] != [x for x in lines if '"split": "heldout"' in x]:
    fail("held-out rows changed")
if sorted({t["template_id"] for t in after if t["split"] == "train"}) != train_before:
    fail("a train template lost all its tasks")

Path(args.tasks).write_text("".join(out), encoding="utf-8")
print("dropped: " + " ".join(gone))
for made in new.values():
    for t in made:
        print(f"new: {t['task_id']}  tier {t['tier']}  {t['question']}")
