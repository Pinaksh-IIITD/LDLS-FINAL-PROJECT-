# QLoRA round-1 comparison, not a project result file: held-out pass@1 and pass@8 of each NF4 model with the functions
# of exp/eval.py, and the paired pass@1 difference to the bf16 model of the same loss with the formula of
# rl/report_numbers.py (pair_numbers), into results/eval/qlora.csv. Arguments: bf16 project root, then nf4=bf16 pairs.
import csv
import json
import math
import sys
from pathlib import Path

from eval import N, ROOT, counts_for, heldout_ids
from passk import mean_pass_at_k


def rates(path):
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {r["task_id"]: sum(r["rewards"]) / N for r in rows}


bf16_root = Path(sys.argv[1])
ids = heldout_ids(ROOT / "env" / "lab" / "data" / "tasks.jsonl")
out = ROOT / "results" / "eval"
out.mkdir(parents=True, exist_ok=True)
table = []
for pair in sys.argv[2:]:
    model, twin = pair.split("=")
    path, tpath = ROOT / "data" / "eval" / model / "rollouts.jsonl", bf16_root / "data" / "eval" / twin / "rollouts.jsonl"
    if not path.is_file():
        print(f"{model}: not evaluated")
        continue
    counts, problems = counts_for(model, path, ids)
    tcounts, tproblems = counts_for(twin, tpath, ids)
    if problems or tproblems:
        print("FAIL: " + "; ".join((problems + tproblems)[:5]))
        sys.exit(1)
    a, b = rates(path), rates(tpath)
    if set(a) != set(b):
        print(f"FAIL: {model} and {twin} hold different tasks")
        sys.exit(1)
    d = [a[t] - b[t] for t in sorted(a)]
    mean = sum(d) / len(d)
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
    c, tc = [counts[t] for t in ids], [tcounts[t] for t in ids]
    (out / f"{model}.jsonl").write_text("".join(json.dumps({"task_id": t, "n": N, "c": counts[t]}) + "\n" for t in ids),
                                        encoding="utf-8")
    row = [model, twin, f"{mean_pass_at_k(N, c, 1):.4f}", f"{mean_pass_at_k(N, c, 8):.4f}", f"{mean_pass_at_k(N, tc, 1):.4f}",
           f"{mean_pass_at_k(N, tc, 8):.4f}", f"{mean:+.4f}", f"{sd / math.sqrt(len(d)):.4f}", str(len(d))]
    table.append(row)
    print(" ".join(row))
with open(out / "qlora.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["model", "bf16_model", "pass@1", "pass@8", "bf16_pass@1", "bf16_pass@8", "diff_pass@1", "se", "tasks"]]
                            + table)
print(f"written: {out / 'qlora.csv'}")
