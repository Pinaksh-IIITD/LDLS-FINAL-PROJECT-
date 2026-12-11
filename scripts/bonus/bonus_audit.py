# Independent audit of one scored training round and its pairs file (bonus gate C).
# Usage: bonus_audit.py --root REPO --round N --policy NAME --rollouts FILE --pairs FILE [--prev FILE ...] --out JSON
import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--policy", required=True)
ap.add_argument("--rollouts", required=True)
ap.add_argument("--pairs", required=True)
ap.add_argument("--prev", nargs="*", default=[])
ap.add_argument("--out", required=True)
ap.add_argument("--no-decode", action="store_true")
args = ap.parse_args()

root = Path(args.root).resolve()
sys.path.insert(0, str(root / "env" / "lab" / "tools"))
sys.path.insert(0, str(root / "exp"))
from _common import load_env, safe_reward, sqlkit  # noqa: E402
import mine_pairs  # noqa: E402

EOG = {128001, 128008, 128009}
fails = []


def fail(msg):
    if len(fails) < 200:
        fails.append(msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows_of(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


tasks = rows_of(root / "env" / "lab" / "data" / "tasks.jsonl")
by_id = {t["task_id"]: t for t in tasks}
train_ids = [t["task_id"] for t in tasks if t["split"] == "train"]
held_ids = {t["task_id"] for t in tasks if t["split"] == "heldout"}
lock = {}
for line in open(root / "models" / "models.lock", encoding="utf-8"):
    if line.strip():
        h, p = line.split()
        lock[p] = h

rows = rows_of(args.rollouts)
ids = [r["task_id"] for r in rows]
if ids != train_ids:
    fail(f"task ids differ from the train split in task-list order: {len(ids)} rows, {len(set(ids))} unique, "
         f"{len(set(ids) - set(train_ids))} extra, {len(set(train_ids) - set(ids))} missing")
if set(ids) & held_ids:
    fail(f"held-out tasks in the training file: {sorted(set(ids) & held_ids)[:5]}")

want = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "G": 8, "max_tokens": 384,
        "round": args.round, "seed": 12345, "mode": "a1", "a2": None, "prompt_variant": "base",
        "model_sha256": lock["models/llama-3.2-1b-instruct-Q4_K_M.gguf"],
        "adapter": None if args.policy == "base" else args.policy,
        "adapter_sha256": None if args.policy == "base" else lock[f"adapters/{args.policy}.gguf"]}
samplers = Counter()
prev = [{r["task_id"]: r["prompt_ids"] for r in rows_of(p)} for p in args.prev]
lengths, finishes, dup_tasks, distinct = [], Counter(), 0, 0
for r in rows:
    t = r["task_id"]
    s = r["sampler"]
    for k, v in want.items():
        if s.get(k) != v:
            fail(f"{t}: sampler.{k} = {s.get(k)!r}, want {v!r}")
    samplers[json.dumps({k: s.get(k) for k in ("host", "git_commit", "threads", "llama_cpp", "hf_revision")})] += 1
    for p in prev:
        if t in p and p[t] != r["prompt_ids"]:
            fail(f"{t}: prompt_ids differ from an earlier round")
    n = len(r["completions"])
    if not (n == 8 == len(r["token_ids"]) == len(r["behavior_logprobs"]) == len(r["finish"]) == len(r["rewards"])):
        fail(f"{t}: list lengths differ or G != 8")
        continue
    for i in range(n):
        ids_i, lp = r["token_ids"][i], r["behavior_logprobs"][i]
        if len(ids_i) != len(lp):
            fail(f"{t}[{i}]: {len(ids_i)} tokens but {len(lp)} logprobs")
        if not all(isinstance(x, (int, float)) and math.isfinite(x) and x <= 1e-9 for x in lp):
            fail(f"{t}[{i}]: a logprob is not finite or is positive")
        f = r["finish"][i]
        finishes[f] += 1
        lengths.append(len(ids_i))
        if f == "stop" and (not ids_i or ids_i[-1] not in EOG or any(x in EOG for x in ids_i[:-1])):
            fail(f"{t}[{i}]: finish stop but the stop token is not last (or appears earlier)")
        if f == "length" and (len(ids_i) != 384 or any(x in EOG for x in ids_i)):
            fail(f"{t}[{i}]: finish length but {len(ids_i)} tokens or an EOG token")
        if f not in ("stop", "length"):
            fail(f"{t}[{i}]: finish {f!r}")
        if r["rewards"][i] not in (0, 1, 0.0, 1.0):
            fail(f"{t}[{i}]: reward {r['rewards'][i]!r} is not 0 or 1")
    d = len(set(r["completions"]))
    distinct += d
    dup_tasks += d < n

env = load_env(str(root / "env" / "lab" / "solutions" / "sql_env.py"))
mismatch, status = [], Counter()
for r in rows:
    for i, c in enumerate(r["completions"]):
        v, _, st = safe_reward(env, c, by_id[r["task_id"]], 5.0)
        status[st] += 1
        if float(v) != float(r["rewards"][i]):
            mismatch.append([r["task_id"], i, r["rewards"][i], v])
if mismatch:
    fail(f"{len(mismatch)} stored rewards differ from a fresh verifier call, e.g. {mismatch[:5]}")

decode_bad = None
if not args.no_decode:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(root / "models" / "hf"))
    decode_bad = 0
    for r in rows:
        for i, c in enumerate(r["completions"]):
            ids_i = r["token_ids"][i]
            ids_i = ids_i[:-1] if ids_i and ids_i[-1] in EOG else ids_i
            if tok.decode(ids_i, skip_special_tokens=False, clean_up_tokenization_spaces=False) != c:
                decode_bad += 1
    if decode_bad:
        fail(f"{decode_bad} completions differ from the decoded token_ids")

ks = Counter(sum(1 for x in r["rewards"] if x == 1) for r in rows)
all_wrong, all_right = ks.get(0, 0), ks.get(8, 0)
mixed = len(rows) - all_wrong - all_right
rewards = [x for r in rows for x in r["rewards"]]

pairs = rows_of(args.pairs)
again, stats = mine_pairs.mine(rows, by_id, 2, 1.5, 0)
if again != pairs:
    fail(f"re-mined pairs differ from {args.pairs}: {len(again)} vs {len(pairs)} rows")
roll = {r["task_id"]: r for r in rows}
per_task = Counter()
used_rej = set()
for n, p in enumerate(pairs):
    t = p["task_id"]
    r = roll.get(t)
    if r is None:
        fail(f"pair {n}: task {t} not in the rollouts")
        continue
    a, b = p["chosen_idx"], p["rejected_idx"]
    per_task[t] += 1
    if r["rewards"][a] != 1 or r["rewards"][b] != 0:
        fail(f"pair {n} ({t}): rewards {r['rewards'][a]} / {r['rewards'][b]}")
    ca, cb = r["completions"][a], r["completions"][b]
    if p["chosen"][-1]["content"] != ca or p["rejected"][-1]["content"] != cb:
        fail(f"pair {n} ({t}): text differs from the indexed completions")
    if r["completions"].index(ca) != a or next((i for i, c in enumerate(r["completions"]) if c == cb and r["rewards"][i] == 0), None) != b:
        fail(f"pair {n} ({t}): index is not the first index of that text")
    if max(len(ca), len(cb)) > 1.5 * max(1, min(len(ca), len(cb))):
        fail(f"pair {n} ({t}): length ratio over 1.5")
    if (t, b) in used_rej:
        fail(f"pair {n} ({t}): rejected completion used twice")
    used_rej.add((t, b))
    if p["prompt"] != sqlkit.render_prompt(by_id[t]):
        fail(f"pair {n} ({t}): prompt differs from render_prompt")
    if len(set(r["rewards"])) < 2:
        fail(f"pair {n} ({t}): task is not mixed")
if any(v > 2 for v in per_task.values()):
    fail("a task has more than 2 pairs")

out = {
    "rollouts": args.rollouts, "rollouts_sha256": sha(args.rollouts), "pairs": args.pairs, "pairs_sha256": sha(args.pairs),
    "round": args.round, "policy": args.policy, "tasks": len(rows), "completions": len(rewards),
    "mean_reward": sum(rewards) / len(rewards), "k_hist": {str(k): ks[k] for k in sorted(ks)},
    "all_wrong": all_wrong, "all_right": all_right, "mixed": mixed,
    "finish": dict(finishes), "mean_tokens": sum(lengths) / len(lengths), "tasks_with_duplicate_texts": dup_tasks,
    "distinct_texts": distinct, "rescore_status": dict(status), "rescore_mismatches": len(mismatch),
    "decode_mismatches": decode_bad, "pairs_count": len(pairs), "pair_tasks": len(per_task),
    "mine_stats": {"no_contrast": stats["no_contrast"], "dropped_by_length": stats["dropped"]},
    "samplers": {k: v for k, v in samplers.items()}, "failures": fails, "pass": not fails,
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k not in ("samplers",)}, indent=1))
sys.exit(0 if not fails else 1)
