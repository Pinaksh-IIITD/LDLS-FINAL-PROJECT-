# Numbers for report/sections/setup.tex, results.tex and analysis.tex: writes exp/numbers.json and exp/numbers.tex (the
# macro \ex{key}) from the task list, the round-0 data, results/eval/, the adapters and plots/numbers.json (run
# python exp/plots.py first). A key whose input file is missing is left out and reported, and LaTeX then stops at it.
# Usage: python exp/report_numbers.py [--root DIR]
import argparse
import ast
import csv
import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path

from passk import pass_at_k

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]
PAIRS = [("dpo-r1", "base"), ("b2-r1", "base"), ("b2-r1", "dpo-r1"), ("dpo-r2", "dpo-r1"), ("b2-r2", "b2-r1"),
         ("b2-r2", "dpo-r2"), ("naive-r1", "base")]


def fmt(x, digits):
    return f"{x:,.{digits}f}".replace(",", "{,}")


def exact_pass(tasks, k):
    return sum(pass_at_k(r["n"], r["c"], k) for r in tasks.values()) / len(tasks)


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


def rollout_provenance(out, root):
    r0 = root / "data" / "r0" / "rollouts.jsonl"
    r1 = root / "data" / "r1" / "rollouts.jsonl"
    if r0.is_file():
        counts = Counter(r.get("sampler", {}).get("host") for r in rows(r0))
        if counts and None not in counts:
            out["r0.hosts"] = str(len(counts))
            tasks = [str(count) for _, count in counts.most_common()]
            out["r0.host.tasks"] = ", ".join(tasks[:-1]) + " and " + tasks[-1] if len(tasks) > 1 else tasks[0]
    eval_paths = {name: root / "data" / "eval" / name / "rollouts.jsonl" for name in MODELS + ["b2-r2-c5"]}
    evaluated = {name: rows(path) for name, path in eval_paths.items() if path.is_file()}
    evaluated = {name: rollouts for name, rollouts in evaluated.items() if rollouts}
    if evaluated:
        out["eval.policies"] = str(len(evaluated))
        out["eval.required"] = str(len(evaluated.keys() - {"b2-r2-fresh", "b2-r2-c5"}))
    if r1.is_file() and evaluated:
        datasets = [rows(r1), *evaluated.values()]
        hosts = {r.get("sampler", {}).get("host") for rollouts in datasets for r in rollouts}
        if hosts and None not in hosts:
            out["r1-eval.hosts"] = str(len(hosts))


def check_numbers(out, root):
    bandit = root / "rl" / "tests" / "test_bandit.py"
    if bandit.is_file():
        assignments = {s.targets[0].id: s.value for s in ast.parse(bandit.read_text()).body
                       if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)}
        probabilities = ast.literal_eval(assignments["MU"].args[0])
        best = ast.literal_eval(assignments["BEST"])
        out["c2.actions"] = str(len(probabilities))
        out["c2.best.mu"] = fmt(probabilities[best], 2)
    budget = root / "gpu_budget.csv"
    if budget.is_file():
        with budget.open(newline="", encoding="utf-8") as handle:
            # The first recorded C1 pass is dated 6 Dec in team/progress/pinaksh.md.
            out["checks.gpu-before-c1"] = str(sum(row["date"] < "2026-12-06" for row in csv.DictReader(handle)))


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
        out["q2.ess.seq.precise"] = fmt(100 * q2["ess_fraction_sequence"], 2)
        out["q2.ess.tok.precise"] = fmt(100 * q2["ess_fraction_token_truncated"], 2)


def paired(out, a, b, new, old):
    ids = sorted(old)
    if sorted(new) != ids:
        sys.exit(f"{a} and {b} were evaluated on different tasks")
    diffs = {}
    for k in [1, 8]:
        diff = [pass_at_k(new[t]["n"], new[t]["c"], k) - pass_at_k(old[t]["n"], old[t]["c"], k) for t in ids]
        mean = sum(diff) / len(diff)
        se = math.sqrt(sum((x - mean) ** 2 for x in diff) / (len(diff) - 1) / len(diff))
        out[f"diff.{a}.{b}.{k}"] = f"{mean:+.3f}"
        out[f"diff.{a}.{b}.{k}.se"] = fmt(se, 3)
        if se > 0:
            out[f"diff.{a}.{b}.{k}.z"] = fmt(mean / se, 1)
        diffs[k] = diff
    return diffs


def passes(out, root):
    for name in ["b2-r2", "b2-r2-fresh"]:
        path = root / "adapters" / name / "meta.json"
        if path.is_file():
            meta = json.loads(path.read_text())
            hp = meta["hyperparameters"]
            per_pass = (meta["used"]["groups"] + hp["batch"] - 1) // hp["batch"]
            out[f"data.passes.{name}"] = fmt(hp["steps"] / per_pass, 1)


def bonus_data(out, root):
    path = root / "data" / "r2" / "rollouts.jsonl"
    if path.is_file():
        data = rows(path)
        rewards = [x for r in data for x in r["rewards"]]
        g = len(data[0]["rewards"])
        ks = [sum(r["rewards"]) for r in data]
        out["bonus.r2.completions"] = fmt(len(rewards), 0)
        out["bonus.r2.reward"] = fmt(sum(rewards) / len(rewards), 3)
        out["bonus.r2.mixed"] = str(sum(0 < k < g for k in ks))
        out["bonus.r2.k0"] = fmt(100 * sum(k == 0 for k in ks) / len(ks), 0)
    pairs = root / "data" / "r2" / "pairs.jsonl"
    if pairs.is_file():
        out["bonus.r2.pairs"] = str(len(rows(pairs)))
    meta = root / "adapters" / "dpo-r3" / "meta.json"
    if meta.is_file():
        out["bonus.r3.steps"] = str(json.loads(meta.read_text())["hyperparameters"]["steps"])


def bonus(out, root):
    new_path = root / "results" / "eval" / "dpo-r3.jsonl"
    old_path = root / "results" / "eval" / "dpo-r2.jsonl"
    if not new_path.is_file() or not old_path.is_file():
        return
    new = {r["task_id"]: r for r in rows(new_path)}
    old = {r["task_id"]: r for r in rows(old_path)}
    for k in [1, 8]:
        out[f"pass.dpo-r3.{k}"] = fmt(exact_pass(new, k), 3)
    diff = paired(out, "dpo-r3", "dpo-r2", new, old)[1]
    out["bonus.tasks.up"] = str(sum(x > 0 for x in diff))
    out["bonus.tasks.down"] = str(sum(x < 0 for x in diff))
    out["bonus.tasks.same"] = str(sum(x == 0 for x in diff))


def evaluation(out, root):
    summary = root / "results" / "eval" / "summary.csv"
    per_task = {}
    for m in MODELS:
        path = root / "results" / "eval" / f"{m}.jsonl"
        if path.is_file():
            per_task[m] = {r["task_id"]: r for r in rows(path)}
    if summary.is_file():
        models = list(csv.DictReader(open(summary)))
        out["eval.models"] = str(len(models))
        for r in models:
            if r["model"] in per_task:
                for k in [1, 8]:
                    out[f"pass.{r['model']}.{k}"] = fmt(exact_pass(per_task[r["model"]], k), 3)
    for a, b in PAIRS:
        if a not in per_task or b not in per_task:
            continue
        paired(out, a, b, per_task[a], per_task[b])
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
    p1 = {}
    for m in ["base", "dpo-r1", "b2-r1"]:
        path = root / "results" / "eval" / f"{m}.jsonl"
        if not path.is_file():
            return
        p1[m] = exact_pass({r["task_id"]: r for r in rows(path)}, 1)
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
    meta = adapter.with_name("meta.json")
    if meta.is_file():
        out["lora.targets"] = str(len(json.loads(meta.read_text())["hyperparameters"]["lora_targets"]))
    base = root / "models" / "hf" / "model.safetensors"
    if not (adapter.is_file() and base.is_file()):
        return
    a, b = tensor_params(adapter), tensor_params(base)
    out["lora.params"] = fmt(a / 1e6, 1)
    out["base.params"] = fmt(b / 1e9, 2)
    out["lora.pct"] = fmt(100 * a / b, 2)


def seeds(out, root):
    found = set()
    for meta in sorted((root / "adapters").glob("*/meta.json")):
        seed = json.loads(meta.read_text()).get("hyperparameters", {}).get("seed")
        if seed is not None:
            found.add(seed)
    if found:
        out["train.seed"] = ", ".join(str(s) for s in sorted(found))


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
    for part in [tasks, rounds, plots, evaluation, q3, lora, rollout_provenance, check_numbers, passes, bonus_data, bonus, seeds]:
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
