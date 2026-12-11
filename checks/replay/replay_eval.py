import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from math import comb
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
ap.add_argument("--eval-dir", default="data/eval")
ap.add_argument("--policies", nargs="*")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--no-decode", action="store_true")
ap.add_argument("--out", required=True)
args = ap.parse_args()

root = Path(args.root).resolve()
sys.path.insert(0, str(root / "env" / "lab" / "tools"))
from _common import load_env, safe_reward  # noqa: E402

EOG = {128001, 128008, 128009}
G = 16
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


def rel(path):
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def pass_at(n, c, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


tasks = rows_of(root / "env" / "lab" / "data" / "tasks.jsonl")
by_id = {t["task_id"]: t for t in tasks}
held = [t["task_id"] for t in tasks if t["split"] == "heldout"]
train = {t["task_id"] for t in tasks if t["split"] == "train"}
lock = {}
for line in open(root / "models" / "models.lock", encoding="utf-8"):
    if line.strip():
        h, p = line.split()
        lock[p] = h

eval_dir = root / args.eval_dir
names = args.policies or sorted(p.name for p in eval_dir.iterdir() if (p / "rollouts.jsonl").exists())
if not args.policies:
    expected = {"base"} | {Path(p).stem for p in lock if p.startswith("adapters/")}
    for name in sorted(expected - set(names)):
        fail(f"{name}: in models/models.lock but no {args.eval_dir}/{name}/rollouts.jsonl")
summaries = {}
for csv_name in ["summary.csv", "bonus.csv"]:
    csv_path = root / "results" / "eval" / csv_name
    if csv_path.exists():
        for line in open(csv_path, encoding="utf-8").read().splitlines()[1:]:
            model, p1, p8 = line.split(",")
            summaries[model] = (float(p1), float(p8), csv_name)
env = load_env(str(root / "env" / "lab" / "solutions" / "sql_env.py"))
tok = None
if not args.no_decode:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(root / "models" / "hf"))

prompts = {}
report = {}
for name in names:
    path = eval_dir / name / "rollouts.jsonl"
    rows = rows_of(path)
    want_ids = held
    if args.limit:
        rows, want_ids = rows[:args.limit], held[:args.limit]
    ids = [r["task_id"] for r in rows]
    if ids != want_ids:
        fail(f"{name}: task ids differ from the held-out split in task-list order ({len(ids)} rows, {len(set(ids))} unique)")
    if set(ids) & train:
        fail(f"{name}: train tasks in a held-out file: {sorted(set(ids) & train)[:5]}")
    want = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "G": G, "max_tokens": 384,
            "seed": 12345, "mode": "a1", "a2": None, "prompt_variant": "base",
            "model_sha256": lock["models/llama-3.2-1b-instruct-Q4_K_M.gguf"],
            "adapter": None if name == "base" else name,
            "adapter_sha256": None if name == "base" else lock.get(f"adapters/{name}.gguf")}
    hosts, commits, finishes, status = Counter(), Counter(), Counter(), Counter()
    mismatch, decode_bad, counts = [], 0, {}
    for r in rows:
        t = r["task_id"]
        s = r["sampler"]
        for k, v in want.items():
            if s.get(k) != v:
                fail(f"{name} {t}: sampler.{k} = {s.get(k)!r}, want {v!r}")
        hosts[s.get("host")] += 1
        commits[s.get("git_commit")] += 1
        if t in prompts and prompts[t] != r["prompt_ids"]:
            fail(f"{name} {t}: prompt_ids differ from another policy's")
        prompts.setdefault(t, r["prompt_ids"])
        n = len(r["completions"])
        if not (n == G == len(r["token_ids"]) == len(r["behavior_logprobs"]) == len(r["finish"]) == len(r["rewards"])):
            fail(f"{name} {t}: list lengths differ or G != {G}")
            continue
        for i in range(n):
            ids_i, lp, f = r["token_ids"][i], r["behavior_logprobs"][i], r["finish"][i]
            if len(ids_i) != len(lp):
                fail(f"{name} {t}[{i}]: {len(ids_i)} tokens but {len(lp)} logprobs")
            if not all(isinstance(x, (int, float)) and math.isfinite(x) and x <= 1e-9 for x in lp):
                fail(f"{name} {t}[{i}]: a logprob is not finite or is positive")
            finishes[f] += 1
            if f == "stop" and (not ids_i or ids_i[-1] not in EOG or any(x in EOG for x in ids_i[:-1])):
                fail(f"{name} {t}[{i}]: finish stop but the stop token is not last (or appears earlier)")
            if len(ids_i) > 384:
                fail(f"{name} {t}[{i}]: {len(ids_i)} tokens, more than the cap of 384")
            if f == "length" and (len(ids_i) != 384 or any(x in EOG for x in ids_i)):
                fail(f"{name} {t}[{i}]: finish length but {len(ids_i)} tokens or an EOG token")
            if f not in ("stop", "length"):
                fail(f"{name} {t}[{i}]: finish {f!r}")
            if r["rewards"][i] not in (0, 1, 0.0, 1.0):
                fail(f"{name} {t}[{i}]: reward {r['rewards'][i]!r} is not 0 or 1")
            v, _, st = safe_reward(env, r["completions"][i], by_id[t], 5.0)
            status[st] += 1
            if st != "ok":
                fail(f"{name} {t}[{i}]: the verifier returned status {st!r}, so its 0 cannot confirm the stored reward")
            if float(v) != float(r["rewards"][i]):
                mismatch.append([t, i, r["rewards"][i], v])
            if tok is not None:
                body = ids_i[:-1] if ids_i and ids_i[-1] in EOG else ids_i
                if tok.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False) != r["completions"][i]:
                    decode_bad += 1
        counts[t] = sum(1 for x in r["rewards"] if x == 1)
    if mismatch:
        fail(f"{name}: {len(mismatch)} stored rewards differ from a fresh verifier call, e.g. {mismatch[:5]}")
    if decode_bad:
        fail(f"{name}: {decode_bad} completions differ from the decoded token_ids")
    result = root / "results" / "eval" / f"{name}.jsonl"
    if name in summaries and not result.exists():
        fail(f"{name}: in results/eval/{summaries[name][2]} but results/eval/{name}.jsonl is missing")
    if result.exists():
        stored_rows = rows_of(result)
        stored = {x["task_id"]: x for x in stored_rows}
        if len(stored) != len(stored_rows):
            fail(f"{name}: results/eval/{name}.jsonl repeats a task id")
        for t, c in counts.items():
            x = stored.get(t)
            if x is None or x.get("n") != G or x.get("c") != c:
                fail(f"{name} {t}: results/eval has {x}, the rollouts give n {G}, c {c}")
        if not args.limit and set(stored) != set(counts):
            fail(f"{name}: results/eval tasks differ from the rollout tasks")
    k = len(counts)
    p1 = sum(pass_at(G, c, 1) for c in counts.values()) / k if k else None
    p8 = sum(pass_at(G, c, 8) for c in counts.values()) / k if k else None
    if name in summaries and not args.limit and (round(p1, 4), round(p8, 4)) != summaries[name][:2]:
        fail(f"{name}: results/eval/{summaries[name][2]} gives {summaries[name][:2]}, the rollouts give {p1:.6f}, {p8:.6f}")
    report[name] = {
        "rollouts": rel(path), "rollouts_sha256": sha(path), "tasks": len(rows),
        "completions": sum(len(r["completions"]) for r in rows), "hosts": dict(hosts), "git_commits": dict(commits),
        "finish": dict(finishes), "rescore_status": dict(status), "rescore_mismatches": len(mismatch),
        "decode_mismatches": None if tok is None else decode_bad,
        "results_file": rel(result) if result.exists() else None,
        "summary_row": summaries[name][2] if name in summaries else None,
        "pass@1": p1,
        "pass@8": p8,
    }

out = {"split": "heldout", "policies": report, "failures": fails, "pass": not fails}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
for name, v in report.items():
    print(name, v["tasks"], v["completions"], v["finish"], v["rescore_mismatches"], v["decode_mismatches"],
          f"{v['pass@1']:.6f}", f"{v['pass@8']:.6f}")
print("pass" if not fails else f"FAIL: {fails[:5]}")
sys.exit(0 if not fails else 1)
