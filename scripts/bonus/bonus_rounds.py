# Cross-round table of the DPO line for the bonus: for each round, the policy that sampled the train split, the signal
# in those samples, the pairs and steps of the DPO run trained on them, and the held-out pass@1 and pass@8 of that run
# with the paired change from the policy it started from (the estimator of exp/report_numbers.py, at full precision;
# "measurable" is the rule of results/bonus/preregistration.md: at least two standard errors in size).
#   python scripts/bonus/bonus_rounds.py      writes results/bonus/rounds.csv
import csv
import json
import math
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root / "exp"))
from passk import pass_at_k

LINE = [("base", None, None), ("dpo-r1", "r0", "base"), ("dpo-r2", "r1", "dpo-r1"), ("dpo-r3", "r2", "dpo-r2")]
COLUMNS = ["round", "policy", "starts_from", "data", "sampled_by", "tasks", "completions", "mean_reward", "no_correct_pct",
           "mixed_groups", "pairs", "steps", "pass1", "pass8", "diff1", "se1", "z1", "measurable1", "diff8", "se8", "z8",
           "measurable8", "tasks_up1", "tasks_down1", "tasks_same1"]


def rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def scores(name):
    return {r["task_id"]: r for r in rows(root / "results" / "eval" / f"{name}.jsonl")}


def num(x):
    return f"{x:.6f}" if isinstance(x, float) else x


table = []
for i, (name, data, prev) in enumerate(LINE):
    new = scores(name)
    row = {"round": i, "policy": name}
    for k in [1, 8]:
        row[f"pass{k}"] = sum(pass_at_k(r["n"], r["c"], k) for r in new.values()) / len(new)
    if data:
        sampled = rows(root / "data" / data / "rollouts.jsonl")
        rewards = [x for r in sampled for x in r["rewards"]]
        g = len(sampled[0]["rewards"])
        ks = [sum(r["rewards"]) for r in sampled]
        meta = json.loads((root / "adapters" / name / "meta.json").read_text())
        row["starts_from"] = prev
        row["data"] = f"data/{data}"
        row["sampled_by"] = "+".join(sorted({r["sampler"]["adapter"] or "base" for r in sampled}))
        row["tasks"] = len(sampled)
        row["completions"] = len(rewards)
        row["mean_reward"] = sum(rewards) / len(rewards)
        row["no_correct_pct"] = 100 * sum(k == 0 for k in ks) / len(ks)
        row["mixed_groups"] = sum(0 < k < g for k in ks)
        row["pairs"] = len(rows(root / "data" / data / "pairs.jsonl"))
        row["steps"] = meta["hyperparameters"]["steps"]
        init = meta["hyperparameters"].get("init_adapter")
        if (init or "base").split("/")[-1] != prev:
            sys.exit(f"{name} starts from {init}, not {prev}")
        old = scores(prev)
        ids = sorted(old)
        if sorted(new) != ids:
            sys.exit(f"{name} and {prev} were evaluated on different tasks")
        for k in [1, 8]:
            diff = [pass_at_k(new[t]["n"], new[t]["c"], k) - pass_at_k(old[t]["n"], old[t]["c"], k) for t in ids]
            mean = sum(diff) / len(diff)
            se = math.sqrt(sum((x - mean) ** 2 for x in diff) / (len(diff) - 1) / len(diff))
            row[f"diff{k}"] = mean
            row[f"se{k}"] = se
            row[f"z{k}"] = mean / se
            row[f"measurable{k}"] = "yes" if abs(mean) >= 2 * se else "no"
            if k == 1:
                row["tasks_up1"] = sum(x > 0 for x in diff)
                row["tasks_down1"] = sum(x < 0 for x in diff)
                row["tasks_same1"] = sum(x == 0 for x in diff)
    table.append(row)

out = root / "results" / "bonus" / "rounds.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    w.writeheader()
    for row in table:
        w.writerow({c: num(row.get(c, "")) for c in COLUMNS})
print(open(out).read(), end="")
