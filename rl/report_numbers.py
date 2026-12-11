# Numbers for report/sections/rl.tex and the analysis questions, read from the training logs, adapter metadata, gpu_budget.csv and the data files.
import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ["dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh", "b2-r2-c5"]
EVAL = ["base"] + RUNS
PAIRS = [("naive-r1", "b2-r1"), ("b2-r2-fresh", "b2-r2"), ("b2-r2-c5", "b2-r2")]
SAMPLES = 16
ROUNDS = {"r0": "data/r0/rollouts.jsonl", "r1": "data/r1/rollouts.jsonl"}
SHARES = {"stale": ("data/r0/rollouts.jsonl", "data/r0/prepass-b2-r1.jsonl"),
          "fresh": ("data/r1/rollouts.jsonl", "data/r1/prepass-b2-r1.jsonl")}
BUDGET = {"setup": ["ta-sample-job", "gpu-smoke-test"],
          "round1": ["prepass-1", "dpo-r1", "b2-r1", "naive-r1"],
          "round2": ["stale-prepass", "prepass-2", "dpo-r2", "b2-r2", "b2-r2-fresh"],
          "ablation": ["b2-r2-c5"],
          "bonus": ["bonus-prepass", "dpo-r3"],
          "qlora": ["qlora-feasibility-benchmark", "qlora-prepass-nf4", "qlora-b2-r1-nf4", "qlora-dpo-r1-nf4",
                    "qlora-naive-r1-nf4"]}
DPO = {"loss": "{:.4f}", "margin": "{:.3f}", "accuracy": "{:.2f}"}
B2 = {"kl": "{:.4f}", "clip_frac": "pct1", "mean_w": "{:.3f}", "trunc_frac": "pct2"}
SHORT = {"clip_frac": "clip", "mean_w": "meanw", "trunc_frac": "trunc"}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fmt(x, style):
    if style == "pct1":
        return f"{100 * x:.1f}"
    if style == "pct2":
        return f"{100 * x:.2f}"
    return style.format(x)


def power(x):
    m, e = f"{x:.0e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def log_numbers(name, rows, out):
    cols = DPO if "loss" in rows[0] and "margin" in rows[0] else B2
    out[f"{name}.steps"] = rows[-1]["step"]
    for col, style in cols.items():
        v = [float(r[col]) for r in rows]
        key = f"{name}.{SHORT.get(col, col)}"
        stats = {"first": v[0], "last": v[-1], "min": min(v), "max": max(v), "mean": sum(v) / len(v)}
        for stat, x in stats.items():
            out[f"{key}.{stat}"] = fmt(x, style)


def meta_numbers(name, meta, root, out):
    used = meta["used"]
    for unit, n in used.items():
        out[f"{name}.{unit}"] = f"{n:,}"
    files = [d["path"] for d in meta["data"] if d["path"].endswith("rollouts.jsonl")]
    if files and all((root / p).is_file() for p in files):
        total = sum(len(r["completions"]) for p in files for r in read_jsonl(root / p))
        out[f"{name}.available"] = f"{total:,}"
        out[f"{name}.usedpct"] = f"{100 * used['completions'] / total:.0f}"
    h = meta["hyperparameters"]
    for key in ["beta", "epsilon", "C", "passes", "batch", "warmup_steps", "lora_r", "lora_alpha"]:
        if h.get(key) is not None:
            out[f"{name}.{key.replace('_', '')}"] = f"{h[key]:g}"
    out[f"{name}.lr"] = power(h["lr"])
    out[f"{name}.gpu"] = meta["gpu"].replace("NVIDIA ", "")


def round_numbers(name, path, out):
    rows = read_jsonl(path)
    rewards = [x for r in rows for x in r["rewards"]]
    mixed = sum(1 for r in rows if len(set(r["rewards"])) > 1)
    out[f"{name}.tasks"] = f"{len(rows):,}"
    out[f"{name}.completions"] = f"{len(rewards):,}"
    out[f"{name}.mixed"] = f"{mixed:,}"
    out[f"{name}.zero"] = f"{len(rows) - mixed:,}"
    out[f"{name}.zeropct"] = f"{100 * (len(rows) - mixed) / len(rows):.0f}"
    out[f"{name}.reward"] = f"{sum(rewards) / len(rewards):.3f}"


def share_numbers(name, rollouts, prepass, out):
    old = {r["task_id"]: r["old_logprobs"] for r in read_jsonl(prepass)}
    total = groups = 0
    above = {2: 0, 5: 0}
    for r in read_jsonl(rollouts):
        if len(set(r["rewards"])) < 2:
            continue
        groups += 1
        for a_seq, b_seq in zip(old[r["task_id"]], r["behavior_logprobs"]):
            for a, b in zip(a_seq, b_seq):
                total += 1
                for c in above:
                    above[c] += a - b > math.log(c)
    out[f"share.{name}.groups"] = f"{groups:,}"
    out[f"share.{name}.tokens"] = f"{total:,}"
    for c, n in above.items():
        out[f"share.{name}.above{c}"] = f"{n:,}"
        out[f"share.{name}.c{c}"] = f"{100 * n / total:.2f}"


def pass_at_k(n, c, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def eval_numbers(name, path, out):
    rows = read_jsonl(path)
    if not rows or any(len(r.get("rewards") or []) != SAMPLES for r in rows):
        print(f"skipped eval {name}: {path} is not scored with {SAMPLES} samples per task")
        return
    for k in (1, 8):
        x = sum(pass_at_k(SAMPLES, int(sum(r["rewards"])), k) for r in rows) / len(rows)
        out[f"eval.{name}.pass{k}"] = f"{x:.3f}"
    out[f"eval.{name}.tasks"] = str(len(rows))


def pair_numbers(a, b, root, out):
    rates = []
    for name in (a, b):
        rows = read_jsonl(root / "data" / "eval" / name / "rollouts.jsonl")
        rates.append({r["task_id"]: sum(r["rewards"]) / SAMPLES for r in rows})
    if set(rates[0]) != set(rates[1]) or len(rates[0]) < 2:
        print(f"skipped pair {a} {b}: the task sets differ")
        return
    d = [rates[0][t] - rates[1][t] for t in sorted(rates[0])]
    mean = sum(d) / len(d)
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
    out[f"diff.{a}.{b}.pass1"] = f"{mean:+.3f}"
    out[f"diff.{a}.{b}.se"] = f"{sd / math.sqrt(len(d)):.3f}"


def budget_numbers(rows, out):
    minutes = {}
    for r in rows:
        name = r["purpose"].split(":")[0].split(" (")[0].strip().lower().replace(" ", "-")
        minutes[name] = minutes.get(name, 0) + int(r["minutes"])
        wall = re.search(r"(\d+:\d\d) incl\. start-up", r["outcome"])
        if wall:
            out[f"budget.{name}.wall"] = wall.group(1)
    out["budget.jobs"] = str(len(rows))
    out["budget.failed"] = str(sum(1 for r in rows if r["outcome"].startswith("failed")))
    out["budget.unrun"] = str(sum(1 for r in rows if int(r["minutes"]) == 0))
    out["budget.minutes"] = str(sum(minutes.values()))
    out["budget.hours"] = f"{sum(minutes.values()) / 60:.1f}"
    for name, n in minutes.items():
        out[f"budget.{name}"] = str(n)
    for group, names in BUDGET.items():
        out[f"budget.{group}"] = str(sum(minutes.get(n, 0) for n in names))


def tex(numbers):
    lines = ["% Written by rl/report_numbers.py; do not edit by hand.",
             "\\def\\rl#1{\\ifcsname rl@#1\\endcsname\\csname rl@#1\\endcsname\\else\\errmessage{rl number #1 missing}\\fi}"]
    for key, value in numbers.items():
        lines.append(f"\\expandafter\\def\\csname rl@{key}\\endcsname{{{value}}}")
    return "\n".join(lines) + "\n"


def slides(text, numbers):
    keys = re.findall(r"\{\{([^{}]+)\}\}", text)
    missing = sorted({k for k in keys if k not in numbers})
    filled = re.sub(r"\{\{([^{}]+)\}\}", lambda m: numbers.get(m.group(1), f"[missing: {m.group(1)}]"), text)
    return filled, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write rl/numbers.tex and rl/numbers.json from the files of both rounds.")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=None, help="default: <root>/rl/numbers.tex (and .json beside it)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "rl" / "numbers.tex"
    numbers = {}
    for name in RUNS:
        folder = root / "adapters" / name
        if not (folder / "train_log.csv").is_file() or not (folder / "meta.json").is_file():
            print(f"skipped {name}: no train_log.csv or meta.json")
            continue
        log_numbers(name, read_csv(folder / "train_log.csv"), numbers)
        meta_numbers(name, json.loads((folder / "meta.json").read_text(encoding="utf-8")), root, numbers)
    for name, path in ROUNDS.items():
        if (root / path).is_file():
            round_numbers(name, root / path, numbers)
        else:
            print(f"skipped {name}: no {path}")
    for name, (rollouts, prepass) in SHARES.items():
        if (root / rollouts).is_file() and (root / prepass).is_file():
            share_numbers(name, root / rollouts, root / prepass, numbers)
        else:
            print(f"skipped share {name}: no {rollouts} or {prepass}")
    for name in EVAL:
        path = root / "data" / "eval" / name / "rollouts.jsonl"
        if path.is_file():
            eval_numbers(name, path, numbers)
    for a, b in PAIRS:
        if f"eval.{a}.pass1" in numbers and f"eval.{b}.pass1" in numbers:
            pair_numbers(a, b, root, numbers)
    if (root / "gpu_budget.csv").is_file():
        budget_numbers(read_csv(root / "gpu_budget.csv"), numbers)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex(numbers), encoding="utf-8", newline="\n")
    out.with_suffix(".json").write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"written: {out} and {out.with_suffix('.json')} ({len(numbers)} numbers)")
    template = root / "rl" / "slides.in.md"
    if template.is_file():
        filled, missing = slides(template.read_text(encoding="utf-8"), numbers)
        out.with_name("slides.md").write_text(filled, encoding="utf-8", newline="\n")
        print(f"written: {out.with_name('slides.md')}" + (f" (missing: {', '.join(missing)})" if missing else ""))


if __name__ == "__main__":
    main()
