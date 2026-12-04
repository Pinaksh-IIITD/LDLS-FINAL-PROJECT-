# The lab's length-matched DPO pair mining on scored rollouts, with chosen_idx and rejected_idx added (PLAN.md I4).
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "env" / "lab"
sys.path.insert(0, str(LAB / "tools"))
from _common import read_jsonl, sqlkit, tasks_by_id, write_jsonl  # noqa: E402


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def first_index(row, reward):
    seen = {}
    for i, (c, r) in enumerate(zip(row["completions"], row["rewards"])):
        if r == reward and c not in seen:
            seen[c] = i
    return seen


def mine(rows, tasks, pairs_per_task, max_len_ratio, seed):
    rng = random.Random(seed)
    pairs, no_contrast, dropped = [], 0, 0
    naive_len, matched_len = ([], []), ([], [])
    for row in rows:
        task = tasks[row["task_id"]]
        good, bad = first_index(row, 1), first_index(row, 0)
        good_texts = sorted(good, key=len)
        bad_texts = sorted(bad, key=len)
        if not good_texts or not bad_texts:
            no_contrast += 1
            continue
        for c in good_texts[:pairs_per_task]:
            naive_len[0].append(len(c))
            naive_len[1].append(len(rng.choice(bad_texts)))
        unused = list(bad_texts)
        for c in good_texts[:pairs_per_task]:
            if not unused:
                break
            r = min(unused, key=lambda w: abs(len(w) - len(c)))
            if max(len(c), len(r)) > max_len_ratio * max(1, min(len(c), len(r))):
                dropped += 1
                continue
            unused.remove(r)
            matched_len[0].append(len(c))
            matched_len[1].append(len(r))
            pairs.append({
                "task_id": row["task_id"],
                "prompt": sqlkit.render_prompt(task),
                "chosen": [{"role": "assistant", "content": c}],
                "rejected": [{"role": "assistant", "content": r}],
                "chosen_idx": good[c],
                "rejected_idx": bad[r],
            })
    stats = {"tasks": len(rows), "no_contrast": no_contrast, "dropped": dropped, "naive_len": naive_len,
             "matched_len": matched_len}
    return pairs, stats


def main():
    ap = argparse.ArgumentParser(description="Mine length-matched DPO pairs from scored rollouts.")
    ap.add_argument("rollouts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs-per-task", type=int, default=2)
    ap.add_argument("--max-len-ratio", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = read_jsonl(args.rollouts)
    if any("rewards" not in r for r in rows):
        sys.exit("the rollouts are not scored: run exp/score.py first")
    pairs, s = mine(rows, tasks_by_id(), args.pairs_per_task, args.max_len_ratio, args.seed)
    write_jsonl(args.out, pairs)
    print(f"tasks: {s['tasks']}   with contrast: {s['tasks'] - s['no_contrast']}   no contrast (k=0 or k=G): {s['no_contrast']}")
    print(f"pairs written: {len(pairs)} -> {args.out}   (dropped for length mismatch: {s['dropped']})")
    print("mean length in characters        chosen   rejected")
    print(f"  random pairing               {mean(s['naive_len'][0]):>8.0f}   {mean(s['naive_len'][1]):>8.0f}")
    print(f"  length-matched pairing       {mean(s['matched_len'][0]):>8.0f}   {mean(s['matched_len'][1]):>8.0f}")


if __name__ == "__main__":
    main()
