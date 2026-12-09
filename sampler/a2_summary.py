# A2 summary (results/sampler/a2-summary.json): an A1 run and an A1 + A2 run on the same tasks, both scored with exp/score.py,
# and the mass the grammar removed. UNMASKED is the C1 rescore of the A2 file without the mask (a copy with mode a1 and
# a2 null): its "stored" column is the masked logprob log mu and its "rescored" column the model's log p, so
# log Z = rescored - stored, where Z is the probability of the tokens the grammar allows.
# It also compares each A2 completion with the A1 completion of the same seed: either A2 holds the A1 tokens up to
# where it stopped, or it parts from A1 at some token k. The decode step that gives token k holds every completion of
# the task still running, with its tokens so far. If all of them are the same in both runs up to k, the logits at k are
# the same (the replay in C1 is exact), so only the mask can change the draw; otherwise the batch has changed (a sibling
# stopped at another step or drew other tokens). A format failure "in its block" is a completion cut at the token
# limit with an unclosed fence (an odd number of ```).
# Usage: python sampler/a2_summary.py A1.scored.jsonl A1.stats.json A2.scored.jsonl A2.stats.json UNMASKED.csv [--out FILE]
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "env" / "lab" / "tools"))
from _common import load_env, read_jsonl  # noqa: E402


def run_summary(rows, stats, env):
    lens = [len(t) for r in rows for t in r["token_ids"]]
    comps = [c for r in rows for c in r["completions"]]
    rewards = [x for r in rows for x in r["rewards"]]
    finish = [f for r in rows for f in r["finish"]]
    parsed = [env.parse(c) is not None for c in comps]
    out = {
        "mode": rows[0]["sampler"]["mode"],
        "a2": rows[0]["sampler"]["a2"],
        "tasks": len(rows),
        "rollouts": len(lens),
        "tokens": sum(lens),
        "tokens_per_rollout": sum(lens) / len(lens),
        "decode_steps": sum(max(len(t) for t in r["token_ids"]) - 1 for r in rows),
        "truncated": sum(f == "length" for f in finish) / len(finish),
        "format_ok": sum(parsed) / len(parsed),
        "format_fail": parsed.count(False),
        "format_fail_at_limit": sum(not ok and f == "length" for ok, f in zip(parsed, finish)),
        "format_fail_in_block": sum(not ok and f == "length" and c.count("```") % 2 == 1
                                    for ok, f, c in zip(parsed, finish, comps)),
        "mean_reward": sum(rewards) / len(rewards),
        "wall_s": stats["wall_s"],
        "rollouts_per_hour": stats["rollouts_per_hour"],
        "decode_tok_s": stats["decode_tok_s"],
    }
    if "a2_masks" in stats:
        out["mask_ms_per_token"] = 1000 * stats["a2_mask_s"] / stats["a2_masks"]
        out["grammar_states"] = stats["a2_states"]
    return out


def paired(a, b):
    rate_a = {r["task_id"]: sum(r["rewards"]) / len(r["rewards"]) for r in a}
    rate_b = {r["task_id"]: sum(r["rewards"]) / len(r["rewards"]) for r in b}
    if set(rate_a) != set(rate_b):
        sys.exit("the two runs hold different tasks")
    d = [rate_b[t] - rate_a[t] for t in sorted(rate_a)]
    mean = sum(d) / len(d)
    if len(d) < 2:
        return {"tasks": len(d), "mean": mean, "se": None}
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
    return {"tasks": len(d), "mean": mean, "se": sd / math.sqrt(len(d))}


def same_tasks(a, b):
    if [r["task_id"] for r in a] != [r["task_id"] for r in b]:
        sys.exit("the two runs hold different tasks or another task order")
    for x, y in zip(a, b):
        sx = {k: v for k, v in x["sampler"].items() if k not in ("mode", "a2")}
        sy = {k: v for k, v in y["sampler"].items() if k not in ("mode", "a2")}
        if sx != sy:
            sys.exit(f"task {x['task_id']}: the runs differ in " + ", ".join(sorted(k for k in sx if sx[k] != sy.get(k))))
        if x["prompt_ids"] != y["prompt_ids"] or len(x["token_ids"]) != len(y["token_ids"]):
            sys.exit(f"task {x['task_id']}: other prompt IDs or another number of completions")


def token_log_z(path, rows):
    tokens = {}
    with open(path, newline="") as f:
        for x in csv.DictReader(f):
            tokens.setdefault((x["task_id"], int(x["i"])), []).append(float(x["rescored"]) - float(x["stored"]))
    want = {(r["task_id"], i): len(t) for r in rows for i, t in enumerate(r["token_ids"])}
    if {k: len(v) for k, v in tokens.items()} != want:
        sys.exit(f"{path} does not cover every token of the A2 file")
    flat = [z for v in tokens.values() for z in v]
    if max(flat) > 1e-6:
        sys.exit(f"{path}: log Z above 0; the columns are swapped or the file was rescored with the mask")
    return tokens


def log_z(tokens, rows):
    flat = [z for v in tokens.values() for z in v]
    finish = {(r["task_id"], i): f for r in rows for i, f in enumerate(r["finish"])}
    per = [sum(v) for v in tokens.values()]
    last = [v[-1] for k, v in tokens.items() if finish[k] == "stop"]
    first = [v[0] for v in tokens.values()]
    return {
        "tokens": len(flat),
        "masked_share": sum(z < -1e-6 for z in flat) / len(flat),
        "mean_per_token": sum(flat) / len(flat),
        "min": min(flat),
        "mean_per_rollout": sum(per) / len(per),
        "median_per_rollout": sorted(per)[len(per) // 2],
        "rollouts_below_log_0_1": sum(s < math.log(0.1) for s in per) / len(per),
        "mean_first_token": sum(first) / len(first),
        "mean_stop_token": sum(last) / len(last) if last else None,
        "stopped": len(last),
        "stop_share": sum(last) / sum(flat) if sum(flat) < 0 else None,
    }


def same_tokens(a, b):
    a = {r["task_id"]: r for r in a}
    out = {"completions": 0, "a2_is_a1_prefix": 0, "parted_same_batch": 0, "parted_batch_changed": 0, "same_reward": 0}
    lp = []
    for r in b:
        x = a[r["task_id"]]
        pairs = list(zip(x["token_ids"], r["token_ids"], strict=True))
        for i, (t1, t2) in enumerate(pairs):
            out["completions"] += 1
            out["same_reward"] += x["rewards"][i] == r["rewards"][i]
            body = t2[:-1] if r["finish"][i] == "stop" else t2
            if t1[:len(body)] == body:
                out["a2_is_a1_prefix"] += 1
                continue
            k = next((j for j, (p, q) in enumerate(zip(t1, t2)) if p != q), min(len(t1), len(t2)))
            if all(p[:k] == q[:k] for p, q in pairs):
                out["parted_same_batch"] += 1
                if k < len(t1):
                    lp.append(x["behavior_logprobs"][i][k])
            else:
                out["parted_batch_changed"] += 1
    out["same_batch_max_a1_logprob"] = max(lp, default=None)
    return out


def main():
    ap = argparse.ArgumentParser(description="A1 against A1 + A2 on the same tasks, and log Z of the grammar mask.")
    for name in ["a1", "a1_stats", "a2", "a2_stats", "unmasked"]:
        ap.add_argument(name)
    ap.add_argument("--out", default=str(ROOT / "results" / "sampler" / "a2-summary.json"))
    args = ap.parse_args()
    env = load_env(str(ROOT / "env" / "lab" / "solutions" / "sql_env.py"))
    a1, a2 = read_jsonl(args.a1), read_jsonl(args.a2)
    if a1[0]["sampler"]["mode"] != "a1" or a2[0]["sampler"]["mode"] != "a1+a2":
        sys.exit("the first file must be mode a1 and the second mode a1+a2")
    if any("rewards" not in r for r in a1 + a2):
        sys.exit("score both files with exp/score.py first")
    same_tasks(a1, a2)
    z = token_log_z(args.unmasked, a2)
    out = {
        "inputs": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                   for p in [args.a1, args.a1_stats, args.a2, args.a2_stats, args.unmasked]},
        "a1": run_summary(a1, json.load(open(args.a1_stats)), env),
        "a2": run_summary(a2, json.load(open(args.a2_stats)), env),
        "reward_a2_minus_a1": paired(a1, a2),
        "log_z": log_z(z, a2),
        "same_tokens": same_tokens(a1, a2),
    }
    out["speedup"] = out["a2"]["rollouts_per_hour"] / out["a1"]["rollouts_per_hour"]
    out["token_ratio"] = out["a2"]["tokens_per_rollout"] / out["a1"]["tokens_per_rollout"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
