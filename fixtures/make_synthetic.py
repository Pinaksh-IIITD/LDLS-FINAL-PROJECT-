import json
import random
import sys
from pathlib import Path

lab = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
sys.path.insert(0, str(lab / "env"))
sys.path.insert(0, str(lab / "solutions"))
import sql_env

eot = 128009
rng = random.Random(0)
tasks = {}
for line in (lab / "data" / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        t = json.loads(line)
        tasks[t["task_id"]] = t
prefix = [128000, 128006] + [rng.randrange(1000, 30000) for _ in range(500)]


def block(sql):
    return f"```sql\n{sql}\n```"


def texts(task_id, gold):
    right = block(gold)
    fixed = block("SELECT 1") + "\n\nCorrected:\n\n" + right
    wrong = [
        "SELECT name FROM students",
        block("SELECT 1"),
        block("SELEC name FROM students"),
        block("DELETE FROM students"),
        block("SELECT * FROM students"),
        "I am not sure how to answer this.",
        block("SELECT name FROM students WHERE program = 'MTech'"),
    ]
    if task_id == "T01-01":
        return [right, "Here is the query.\n\n" + right, right + "\n\nThis returns the matching rows.", fixed] + wrong[:4]
    if task_id == "T06-01":
        return [fixed] + wrong
    long = ("SELECT name FROM students WHERE " * 60)[:1500]
    return wrong + [long]


rows = []
for task_id in ["T01-01", "T06-01", "T12-01"]:
    task = tasks[task_id]
    prompt_ids = prefix + [rng.randrange(1000, 30000) for _ in range(20)] + [128009, 128006, 78191, 128007, 271]
    comps = texts(task_id, task["gold_sql"])
    ids, lps, finish, expected = [], [], [], []
    for text in comps:
        if text.startswith("SELECT name FROM students WHERE SELECT"):
            n, stop = 384, False
        else:
            n, stop = max(4, len(text) // 4), True
        toks = [rng.randrange(1000, 30000) for _ in range(n - 1 if stop else n)]
        if stop:
            toks.append(eot)
        ids.append(toks)
        lps.append([round(-rng.uniform(0.001, 4.0), 6) for _ in toks])
        finish.append("stop" if stop else "length")
        score = sql_env.reward(text, task)
        expected.append(float(score[0] if isinstance(score, tuple) else score))
    rows.append({
        "task_id": task_id,
        "model": "synthetic",
        "temperature": 1.0,
        "max_tokens": 384,
        "prompt_ids": prompt_ids,
        "completions": comps,
        "token_ids": ids,
        "behavior_logprobs": lps,
        "finish": finish,
        "sampler": {
            "model_file": "synthetic", "model_sha256": "0" * 64,
            "hf_repo": "meta-llama/Llama-3.2-1B-Instruct", "hf_revision": "synthetic",
            "quant": "none", "llama_cpp": "b12286",
            "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
            "G": 8, "max_tokens": 384, "round": 0, "seed": 0,
            "adapter": None, "adapter_sha256": None, "prompt_variant": "base",
            "mode": "synthetic", "a2": None, "threads": 0, "host": "synthetic", "git_commit": None,
        },
        "_expected_rewards": expected,
    })

with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
for r in rows:
    print(r["task_id"], r["_expected_rewards"], r["finish"].count("length"))
