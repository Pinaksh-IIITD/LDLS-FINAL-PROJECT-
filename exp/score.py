# Checks the raw rollout parts of one round, joins them in task order and adds verifier rewards (PLAN.md I2).
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "env" / "lab"
sys.path.insert(0, str(LAB / "tools"))
from _common import load_env, read_jsonl, safe_reward, write_jsonl  # noqa: E402

SAME = ["model_sha256", "hf_revision", "quant", "llama_cpp", "round", "adapter", "adapter_sha256", "prompt_variant",
        "mode", "a2", "temperature", "top_k", "top_p", "min_p", "repeat_penalty", "max_tokens"]
G_FOR = {"train": 8, "heldout": 16}


def shard_arg(text):
    k, n = (int(x) for x in text.split("/"))
    if not 1 <= k <= n:
        raise argparse.ArgumentTypeError("use k/N with 1 <= k <= N")
    return k, n


def load_tasks(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def wanted_ids(tasks, split, shard):
    ids = [t["task_id"] for t in tasks if t["split"] == split]
    if shard:
        k, n = shard
        ids = [t for i, t in enumerate(ids) if i % n == k - 1]
    return ids


def check(parts, tasks, split, shard):
    problems = []
    split_of = {t["task_id"]: t["split"] for t in tasks}
    rows, seen, first = [], {}, None
    for path, part in parts:
        for r in part:
            tid = r.get("task_id")
            if tid in seen:
                same = seen[tid][1] == r.get("prompt_ids")
                problems.append(f"{path}: {tid} already in {seen[tid][0]} (prompt_ids {'equal' if same else 'differ'})")
                continue
            seen[tid] = (path, r.get("prompt_ids"))
            if tid not in split_of:
                problems.append(f"{path}: {tid} is not in the task list")
                continue
            g = len(r.get("completions", []))
            if g != G_FOR[split_of[tid]]:
                problems.append(f"{path}: {tid} has {g} completions, the {split_of[tid]} split needs {G_FOR[split_of[tid]]}")
            s = r.get("sampler", {})
            if s.get("G") != g:
                problems.append(f"{path}: {tid} has sampler.G {s.get('G')} but {g} completions")
            same = {k: s.get(k) for k in SAME}
            if first is None:
                first = (path, tid, same)
            elif same != first[2]:
                diff = {k: (same[k], first[2][k]) for k in SAME if same[k] != first[2][k]}
                problems.append(f"{path}: {tid} sampler differs from {first[0]} {first[1]}: {diff}")
            rows.append(r)
    splits = {split_of[t] for t in seen if t in split_of}
    if len(splits) > 1:
        problems.append(f"the parts mix splits {sorted(splits)}")
    if split:
        want = set(wanted_ids(tasks, split, shard))
        missing, extra = sorted(want - set(seen)), sorted(set(seen) - want)
        if missing:
            problems.append(f"{len(missing)} tasks missing, e.g. {missing[:5]}")
        if extra:
            problems.append(f"{len(extra)} tasks that do not belong to this split or shard, e.g. {extra[:5]}")
    order = {t["task_id"]: i for i, t in enumerate(tasks)}
    rows.sort(key=lambda r: order.get(r["task_id"], len(order)))
    return rows, problems


def score(rows, tasks, timeout):
    env = load_env(str(LAB / "solutions" / "sql_env.py"))
    by_id = {t["task_id"]: t for t in tasks}
    status = {"ok": 0, "timeout": 0, "crash": 0}
    for r in rows:
        r["rewards"] = []
        for c in r["completions"]:
            value, _, st = safe_reward(env, c, by_id[r["task_id"]], timeout)
            status[st] += 1
            r["rewards"].append(value)
    return status


def main():
    ap = argparse.ArgumentParser(description="Check, join and score raw rollout parts.")
    ap.add_argument("parts", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "heldout"], help="the parts must hold every task of this split once")
    ap.add_argument("--shard", type=shard_arg, help="with --split: only the tasks of shard k/N")
    ap.add_argument("--tasks-file", default=str(LAB / "data" / "tasks.jsonl"))
    ap.add_argument("--timeout", type=float, default=5.0)
    args = ap.parse_args()
    if args.shard and not args.split:
        ap.error("--shard needs --split")
    tasks = load_tasks(args.tasks_file)
    rows, problems = check([(p, read_jsonl(p)) for p in args.parts], tasks, args.split, args.shard)
    if problems:
        print(f"FAIL: {len(problems)} problems, nothing written")
        for p in problems[:30]:
            print("  " + p)
        sys.exit(1)
    if not args.split:
        print("WARNING: no --split, so the check that every task of the split (or shard) is present was skipped")
    status = score(rows, tasks, args.timeout)
    write_jsonl(args.out, rows)
    rewards = [x for r in rows for x in r["rewards"]]
    flat = sum(1 for r in rows if len(set(r["rewards"])) == 1)
    print(f"tasks: {len(rows)}   completions: {len(rewards)}   verifier timeouts: {status['timeout']}   crashes: {status['crash']}")
    print(f"mean reward: {sum(rewards) / len(rewards):.4f}   zero-variance tasks: {flat} ({flat / len(rows):.1%})")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
