# Compares two scored rollout files (two prompt variants, same seeds) on the tasks they share: flat tasks (k = 0 or k = G), mean reward, length cut-offs and answers with more than one SQL statement, overall and by tier.
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MULTI = re.compile(r";\s*(SELECT|WITH)\b", re.IGNORECASE)


def load(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {r["task_id"]: r for r in (json.loads(line) for line in lines if line.strip())}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(rows, tier):
    out = Counter()
    by_tier = {}
    for tid, r in rows.items():
        k, g = sum(1 for x in r["rewards"] if x == 1), len(r["rewards"])
        flat = k in (0, g)
        out["tasks"] += 1
        out["flat"] += flat
        out["k0"] += k == 0
        out["kG"] += k == g
        out["correct"] += k
        out["completions"] += g
        out["length"] += r["finish"].count("length")
        out["multi_sql"] += sum(1 for c in r["completions"] if c.count("```sql") > 1 or MULTI.search(c))
        t = by_tier.setdefault(str(tier[tid]), [0, 0])
        t[0] += flat
        t[1] += 1
    out = dict(out)
    out["flat_share"] = round(out["flat"] / out["tasks"], 4)
    out["mean_reward"] = round(out["correct"] / out["completions"], 4)
    out["flat_by_tier"] = {t: f"{f}/{n}" for t, (f, n) in sorted(by_tier.items())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("variant")
    ap.add_argument("--tasks-file", default=str(ROOT / "env" / "lab" / "data" / "tasks.jsonl"))
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    tier = {t["task_id"]: t["tier"] for t in map(json.loads, Path(args.tasks_file).read_text(encoding="utf-8").splitlines())}
    base, variant = load(args.base), load(args.variant)
    common = sorted(set(base) & set(variant))
    if not common:
        raise SystemExit("the two files share no task")
    result = {
        "inputs": {p: sha256(p) for p in (args.base, args.variant)},
        "variant_whole_file": summary(variant, tier),
        "common_tasks": len(common),
        "base_on_common": summary({t: base[t] for t in common}, tier),
        "variant_on_common": summary({t: variant[t] for t in common}, tier),
    }
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
