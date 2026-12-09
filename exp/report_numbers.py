# Numbers for report/sections/setup.tex, results.tex and analysis.tex: writes exp/numbers.json and exp/numbers.tex (the
# macro \ex{key}) from the task list, the round-0 data, results/eval/, the adapters and plots/numbers.json (run
# python exp/plots.py first). A key whose input file is missing is left out and reported, and LaTeX then stops at it.
# Usage: python exp/report_numbers.py [--root DIR]
import argparse
import csv
import json
import math
import re
import struct
import sys
from pathlib import Path

from passk import pass_at_k

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]
PAIRS = [("dpo-r1", "base"), ("b2-r1", "base"), ("b2-r1", "dpo-r1"), ("dpo-r2", "dpo-r1"), ("b2-r2", "b2-r1"),
         ("b2-r2", "dpo-r2")]


def fmt(x, digits):
    return f"{x:,.{digits}f}".replace(",", "{,}")


def rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def tensor_params(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    return sum(math.prod(v["shape"]) for k, v in header.items() if k != "__metadata__")


def tasks(out, root):
    path = root / "env" / "lab" / "data" / "tasks.jsonl"
    split = [r["split"] for r in rows(path)]
    out["tasks.train"] = str(split.count("train"))
    out["tasks.heldout"] = str(split.count("heldout"))
    retune = root / "data" / "r0" / "parts" / "retune-new.jsonl"
    if retune.is_file():
        out["retune.tasks"] = str(len(rows(retune)))


def rounds(out, root):
    for n in [0, 1]:
        path = root / "data" / f"r{n}" / "rollouts.jsonl"
        if not path.is_file():
            continue
        ks = [sum(r["rewards"]) for r in rows(path)]
        g = len(rows(path)[0]["rewards"])
        out[f"r{n}.k0"] = fmt(100 * sum(k == 0 for k in ks) / len(ks), 0)
        out[f"r{n}.kg"] = fmt(100 * sum(k == g for k in ks) / len(ks), 0)
        out[f"r{n}.mixed"] = str(sum(0 < k < g for k in ks))


def plots(out, root):
    path = root / "plots" / "numbers.json"
    if not path.is_file():
        return
    d = json.loads(path.read_text())
    q1 = d.get("q1")
    if q1:
        out["q1.tokens"] = fmt(q1["tokens"], 0)
        out["q1.mean"] = fmt(q1["mean"], 3)
        out["q1.std"] = fmt(q1["std"], 2)
        out["q1.trunc"] = fmt(100 * q1["truncated_fraction"], 2)
        out["q1.C"] = f"{q1['C']:g}"
    q2 = d.get("q2")
    if q2:
        out["q2.seqs"] = fmt(q2["sequences"], 0)
        out["q2.ess.seq"] = fmt(100 * q2["ess_fraction_sequence"], 1)
        out["q2.ess.tok"] = fmt(100 * q2["ess_fraction_token_truncated"], 1)
        out["q2.C"] = f"{q2['C']:g}"


def evaluation(out, root):
    summary = root / "results" / "eval" / "summary.csv"
    if summary.is_file():
        models = list(csv.DictReader(open(summary)))
        out["eval.models"] = str(len(models))
        for r in models:
            out[f"pass.{r['model']}.1"] = fmt(float(r["pass@1"]), 3)
            out[f"pass.{r['model']}.8"] = fmt(float(r["pass@8"]), 3)
    per_task = {}
    for m in MODELS:
        path = root / "results" / "eval" / f"{m}.jsonl"
        if path.is_file():
            per_task[m] = {r["task_id"]: r for r in rows(path)}
    for a, b in PAIRS:
        if a not in per_task or b not in per_task:
            continue
        for k in [1, 8]:
            ids = sorted(per_task[a])
            diff = [pass_at_k(per_task[a][t]["n"], per_task[a][t]["c"], k) -
                    pass_at_k(per_task[b][t]["n"], per_task[b][t]["c"], k) for t in ids]
            mean = sum(diff) / len(diff)
            se = math.sqrt(sum((x - mean) ** 2 for x in diff) / (len(diff) - 1) / len(diff))
            out[f"diff.{a}.{b}.{k}"] = f"{mean:+.3f}"
            out[f"diff.{a}.{b}.{k}.se"] = fmt(se, 3)
            if se > 0:
                out[f"diff.{a}.{b}.{k}.z"] = fmt(mean / se, 1)
        out["eval.tasks"] = str(len(per_task[a]))
    if "base" in per_task:
        out["eval.n"] = str(next(iter(per_task["base"].values()))["n"])


def q3(out, root):
    roll, pairs = root / "data" / "r0" / "rollouts.jsonl", root / "data" / "r0" / "pairs.jsonl"
    summary = root / "results" / "eval" / "summary.csv"
    if not (roll.is_file() and pairs.is_file() and summary.is_file()):
        return
    groups = rows(roll)
    g = len(groups[0]["rewards"])
    total = g * len(groups)
    b2 = g * sum(0 < sum(r["rewards"]) < g for r in groups)
    dpo = 2 * len(rows(pairs))
    p1 = {r["model"]: float(r["pass@1"]) for r in csv.DictReader(open(summary))}
    out["q3.total"] = fmt(total, 0)
    out["q3.dpo"] = fmt(dpo, 0)
    out["q3.b2"] = fmt(b2, 0)
    out["q3.ratio"] = fmt(b2 / dpo, 1)
    gain_dpo, gain_b2 = p1["dpo-r1"] - p1["base"], p1["b2-r1"] - p1["base"]
    out["q3.gain.dpo"] = fmt(gain_dpo, 3)
    out["q3.gain.b2"] = fmt(gain_b2, 3)
    out["q3.gain.ratio"] = fmt(gain_b2 / gain_dpo, 1)
    out["q3.per1000.dpo"] = fmt(1000 * gain_dpo / dpo, 3)
    out["q3.per1000.b2"] = fmt(1000 * gain_b2 / b2, 3)


def lora(out, root):
    adapter = root / "adapters" / "b2-r1" / "adapter_model.safetensors"
    base = root / "models" / "hf" / "model.safetensors"
    if not (adapter.is_file() and base.is_file()):
        return
    a, b = tensor_params(adapter), tensor_params(base)
    out["lora.params"] = fmt(a / 1e6, 1)
    out["base.params"] = fmt(b / 1e9, 2)
    out["lora.pct"] = fmt(100 * a / b, 2)


def tex(numbers):
    lines = ["% Written by exp/report_numbers.py; do not edit by hand.",
             "\\def\\ex#1{\\ifcsname ex@#1\\endcsname\\csname ex@#1\\endcsname\\else\\errmessage{exp number #1 missing}\\fi}"]
    for k, v in numbers.items():
        lines.append(f"\\expandafter\\def\\csname ex@{k}\\endcsname{{{v}}}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Write exp/numbers.json and exp/numbers.tex for the report.")
    ap.add_argument("--root", default=str(ROOT), help="folder holding env/, data/, results/, adapters/, models/ and plots/")
    root = Path(ap.parse_args().root)
    out = {}
    for part in [tasks, rounds, plots, evaluation, q3, lora]:
        part(out, root)
    (root / "exp").mkdir(parents=True, exist_ok=True)
    (root / "exp" / "numbers.json").write_text(json.dumps(out, indent=1) + "\n")
    (root / "exp" / "numbers.tex").write_text(tex(out))
    used = set()
    for name in ["setup", "results", "analysis", "learned"]:
        path = root / "report" / "sections" / f"{name}.tex"
        if path.is_file():
            used |= set(re.findall(r"\\ex\{([^}]+)\}", re.sub(r"(?m)^%.*$", "", path.read_text())))
    missing = sorted(used - set(out))
    print(f"{len(out)} numbers written to exp/numbers.json and exp/numbers.tex")
    if missing:
        print("missing in report/sections: " + ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
