# From scored held-out rollouts data/eval/{model}/rollouts.jsonl to results/eval/{model}.jsonl and summary.csv (PLAN.md I8).
# With --bonus: the same for the bonus model dpo-r3, written to bonus.csv (summary.csv keeps exactly the seven models).
import argparse
import csv
import json
import sys
from pathlib import Path

from passk import mean_pass_at_k

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]
BONUS = ["dpo-r3"]
N = 16


def heldout_ids(tasks_file):
    tasks = [json.loads(line) for line in Path(tasks_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [t["task_id"] for t in tasks if t["split"] == "heldout"]


def counts_for(model, path, ids):
    problems, counts = [], {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rewards = r.get("rewards")
        adapter = r.get("sampler", {}).get("adapter")
        if not isinstance(rewards, list) or len(rewards) != N:
            problems.append(f"{model} {r.get('task_id')}: needs {N} rewards")
        elif adapter != (None if model == "base" else model):
            problems.append(f"{model} {r.get('task_id')}: sampler.adapter is {adapter}")
        elif r["task_id"] in counts:
            problems.append(f"{model} {r['task_id']}: duplicate task")
        else:
            counts[r["task_id"]] = sum(1 for v in rewards if v == 1)
    if set(counts) != set(ids):
        problems.append(f"{model}: has {len(counts)} of the {len(ids)} held-out tasks")
    return counts, problems


def main():
    ap = argparse.ArgumentParser(description="Held-out pass@1 and pass@8 for the seven evaluation models, or for the bonus model.")
    ap.add_argument("--bonus", action="store_true", help="evaluate the bonus model dpo-r3 into results/eval/bonus.csv; summary.csv is not touched")
    ap.add_argument("--root", default=str(ROOT), help="folder holding data/eval/ and results/eval/")
    ap.add_argument("--tasks-file", default=str(ROOT / "env" / "lab" / "data" / "tasks.jsonl"))
    args = ap.parse_args()
    root = Path(args.root)
    ids = heldout_ids(args.tasks_file)
    models = BONUS if args.bonus else MODELS
    table_name = "bonus.csv" if args.bonus else "summary.csv"
    table, problems = [], []
    for model in models:
        path = root / "data" / "eval" / model / "rollouts.jsonl"
        if not path.is_file():
            problems.append(f"{model}: {path} not found")
            continue
        counts, bad = counts_for(model, path, ids)
        problems += bad
        table.append((model, [(t, counts[t]) for t in ids if t in counts]))
    if problems:
        print(f"FAIL: {len(problems)} problems, nothing written")
        for p in problems[:30]:
            print("  " + p)
        sys.exit(1)
    out = root / "results" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / table_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "pass@1", "pass@8"])
        for model, rows in table:
            (out / f"{model}.jsonl").write_text("".join(json.dumps({"task_id": t, "n": N, "c": c}) + "\n" for t, c in rows),
                                                encoding="utf-8")
            c = [c for _, c in rows]
            w.writerow([model, f"{mean_pass_at_k(N, c, 1):.4f}", f"{mean_pass_at_k(N, c, 8):.4f}"])
            print(f"{model:<12} pass@1 {mean_pass_at_k(N, c, 1):.4f}   pass@8 {mean_pass_at_k(N, c, 8):.4f}")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
