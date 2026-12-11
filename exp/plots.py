# Makes every required plot whose input files exist, plus plots/numbers.json and plots/pass_table.tex for the report.
# Held-out scores come from the per-task counts in results/eval/{model}.jsonl at full precision, rounded once for display.
# The bonus plot (held-out pass@1 and pass@8 against round, base and dpo-r1 to dpo-r3) also needs summary.csv and bonus.csv.
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

from passk import mean_pass_at_k

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"dpo-r1": "#f47230", "dpo-r2": "#6a4ce2", "b2-r1": "#00b894", "naive-r1": "#f2a600", "b2-r2": "#008a17",
          "b2-r2-fresh": "#ec4647", "b2-r2-c5": "#b03a9c"}
ONE = "#257de0"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
INK = "#3c3c3c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#b0b0b0", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "lines.linewidth": 1.5, "legend.frameon": False, "savefig.dpi": 200})


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name)
    plt.close(fig)
    print(f"written: {out / name}")


def log_ratios(rollouts, prepass):
    pre, rows = read_jsonl(prepass), read_jsonl(rollouts)
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids) or sorted(ids) != sorted(r["task_id"] for r in pre):
        raise SystemExit(f"{prepass} and {rollouts} do not hold the same tasks once each")
    old = {r["task_id"]: r["old_logprobs"] for r in pre}
    seqs = []
    for r in rows:
        mus, pis = r["behavior_logprobs"], old[r["task_id"]]
        if len(mus) != len(pis) or any(len(mu) != len(pi) for mu, pi in zip(mus, pis)):
            raise SystemExit(f"{prepass} and {rollouts} differ in length for {r['task_id']}")
        seqs.extend([p - m for p, m in zip(pi, mu)] for mu, pi in zip(mus, pis))
    return seqs


def clip_c(root, adapter):
    path = root / "adapters" / adapter / "meta.json"
    if path.is_file():
        c = json.loads(path.read_text(encoding="utf-8")).get("hyperparameters", {}).get("C")
        if c is not None:
            return float(c), str(path.relative_to(root))
    print(f"C not found in {path}, so the spec's starting value C = 2 is used")
    return 2.0, "spec starting value"


def ess_fraction(log_w):
    top = max(log_w)
    w = [math.exp(x - top) for x in log_w]
    return sum(w) ** 2 / sum(x * x for x in w) / len(w)


def timing_plot(root, out):
    path = root / "results" / "timing.csv"
    if not path.is_file():
        return None
    rows = read_csv(path)
    names = {"naive": "naive", "a1": "A1", "a1+a2": "A1 + A2"}
    labels, seen = [], {}
    for r in rows:
        day = f"{int(r['date'][8:])} {MONTHS[int(r['date'][5:7]) - 1]}"
        seen[(r["mode"], day)] = seen.get((r["mode"], day), 0) + 1
        n = seen[(r["mode"], day)]
        labels.append(f"{names.get(r['mode'], r['mode'])}, {day}" + (f", run {n}" if n > 1 else ""))
    values = [int(r["rollouts"]) * 3600 / float(r["wall_s"]) for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 0.7 + 0.3 * len(rows)))
    ax.barh(labels, values, color=[INK if r["mode"] == "naive" else ONE for r in rows], height=0.5)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.0f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("rollouts per hour")
    ax.set_title("naive vs A1 vs A1 + A2", loc="left")
    ax.set_xlim(0, max(values) * 1.18)
    save(fig, out, "timing.png")
    return [{"label": lab, "mode": r["mode"], "rollouts_per_hour": v} for lab, r, v in zip(labels, rows, values)]


def q1_plot(root, out):
    rollouts, prepass = root / "data" / "r0" / "rollouts.jsonl", root / "data" / "r0" / "prepass-base.jsonl"
    if not (rollouts.is_file() and prepass.is_file()):
        return None
    c, source = clip_c(root, "b2-r1")
    x = [v for s in log_ratios(rollouts, prepass) for v in s]
    mean = sum(x) / len(x)
    std = math.sqrt(sum((v - mean) ** 2 for v in x) / len(x))
    trunc = sum(1 for v in x if v > math.log(c)) / len(x)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(x, bins=80, color=ONE, edgecolor="white", linewidth=0.3)
    ax.axvline(math.log(c), color=INK, linewidth=1, linestyle="--")
    ax.annotate(f"log C (C = {c:g}): {trunc:.2%} of tokens truncated", (math.log(c), ax.get_ylim()[1] * 0.9),
                xytext=(-4, 0), textcoords="offset points", fontsize=8, ha="right")
    ax.set_yscale("log")
    ax.set_xlabel("per-token log(π_old / µ), round 0")
    ax.set_ylabel("tokens")
    ax.set_title("Round 0: bf16 π_old vs Q4_K_M µ", loc="left")
    save(fig, out, "q1_log_ratio.png")
    return {"tokens": len(x), "mean": mean, "std": std, "truncated_fraction": trunc, "C": c, "C_from": source}


def curves_plot(root, out, kind, models, cols):
    logs = {m: read_csv(root / "adapters" / m / "train_log.csv") for m in models
            if (root / "adapters" / m / "train_log.csv").is_file()}
    if not logs:
        return None
    fig, axes = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 2.8))
    for ax, col in zip(axes, cols):
        for m, rows in logs.items():
            x, y = [int(r["step"]) for r in rows], [float(r[col]) for r in rows]
            ax.plot(x, y, color=COLORS[m], label=m)
            ax.annotate(m, (x[-1], y[-1]), xytext=(3, 0), textcoords="offset points", fontsize=7, va="center")
        ax.set_title(col.replace("_", " "), loc="left")
        ax.set_xlabel("step")
    if len(logs) > 1:
        axes[0].legend(fontsize=8)
    else:
        fig.suptitle(next(iter(logs)), x=0.01, ha="left")
    save(fig, out, f"curves_{kind}.png")
    return sorted(logs)


def rounds_plot(root, out):
    found = {}
    for n in range(10):
        path = root / "data" / f"r{n}" / "rollouts.jsonl"
        if path.is_file():
            rows = read_jsonl(path)
            rewards = [v for r in rows for v in r["rewards"]]
            flat = sum(1 for r in rows if len(set(r["rewards"])) == 1)
            found[f"round {n}"] = {"mean_reward": sum(rewards) / len(rewards), "zero_variance_fraction": flat / len(rows)}
    if not found:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.6))
    for ax, key, title in zip(axes, ["mean_reward", "zero_variance_fraction"], ["mean train reward", "zero-variance fraction"]):
        values = [v[key] for v in found.values()]
        ax.bar(list(found), values, color=ONE, width=0.5)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left")
    save(fig, out, "rounds.png")
    return found


def q2_plot(root, out):
    rollouts, prepass = root / "data" / "r0" / "rollouts.jsonl", root / "data" / "r0" / "prepass-b2-r1.jsonl"
    if not (rollouts.is_file() and prepass.is_file()):
        return None
    c, source = clip_c(root, "b2-r2")
    seqs = log_ratios(rollouts, prepass)
    log_w = [sum(s) for s in seqs]
    tokens = [min(v, math.log(c)) for s in seqs for v in s]
    numbers = {"sequences": len(log_w), "ess_fraction_sequence": ess_fraction(log_w),
               "ess_fraction_token_truncated": ess_fraction(tokens), "C": c, "C_from": source}
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), gridspec_kw={"width_ratios": [3, 2]})
    axes[0].hist([v / math.log(10) for v in log_w], bins=50, color=ONE, edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("log10 W_i (sequence weight)")
    axes[0].set_ylabel("completions")
    axes[0].set_title("Round-0 sequence weights under b2-r1", loc="left")
    labels = ["sequence W_i", "per-token, truncated"]
    values = [numbers["ess_fraction_sequence"], numbers["ess_fraction_token_truncated"]]
    axes[1].bar(labels, values, color=ONE, width=0.5)
    for i, v in enumerate(values):
        axes[1].annotate(f"{v:.3f}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(axis="x", visible=False)
    axes[1].set_title("ESS / N", loc="left")
    save(fig, out, "q2_ess.png")
    return numbers


def q3_plot(root, out):
    roll, pairs = root / "data" / "r0" / "rollouts.jsonl", root / "data" / "r0" / "pairs.jsonl"
    evals = {m: root / "results" / "eval" / f"{m}.jsonl" for m in ["base", "dpo-r1", "b2-r1"]}
    if not (roll.is_file() and pairs.is_file() and all(p.is_file() for p in evals.values())):
        return None
    groups = read_jsonl(roll)
    g = len(groups[0]["rewards"])
    total = g * len(groups)
    used = {"dpo-r1": 2 * len(read_jsonl(pairs)), "b2-r1": g * sum(0 < sum(r["rewards"]) < g for r in groups)}
    score = {m: {r["task_id"]: r["c"] / r["n"] for r in read_jsonl(p)} for m, p in evals.items()}
    gain = {}
    for m in used:
        d = [score[m][t] - score["base"][t] for t in score["base"]]
        mean = sum(d) / len(d)
        gain[m] = {"mean": mean, "se": math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))}
    names = list(used)
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.6))
    axes[0].bar(names, [used[m] for m in names], color=[COLORS[m] for m in names], width=0.5)
    for i, m in enumerate(names):
        axes[0].annotate(f"{used[m]} ({used[m] / total:.0%})", (i, used[m]), xytext=(0, 2), textcoords="offset points",
                         ha="center", fontsize=8)
    axes[0].set_title(f"round-0 completions learned from, of {total}", loc="left", fontsize=8)
    axes[1].bar(names, [gain[m]["mean"] for m in names], yerr=[gain[m]["se"] for m in names],
                color=[COLORS[m] for m in names], width=0.5, capsize=3)
    for i, m in enumerate(names):
        axes[1].annotate(f"{gain[m]['mean']:+.3f}", (i, gain[m]["mean"] + gain[m]["se"]), xytext=(0, 2),
                         textcoords="offset points", ha="center", fontsize=8)
    axes[1].set_title("held-out pass@1 gain over base (± SE)", loc="left", fontsize=8)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    save(fig, out, "q3_data.png")
    return {"total": total, "used": used, "gain_pass1": gain}


def exact_pass(root, model):
    path = root / "results" / "eval" / f"{model}.jsonl"
    if not path.is_file():
        return None
    rows = read_jsonl(path)
    n = rows[0]["n"]
    if any(r["n"] != n for r in rows):
        raise SystemExit(f"{path}: tasks have different n")
    counts = [r["c"] for r in rows]
    return {"pass@1": mean_pass_at_k(n, counts, 1), "pass@8": mean_pass_at_k(n, counts, 8)}


def pass_table(root, out):
    path = root / "results" / "eval" / "summary.csv"
    if not path.is_file():
        return None
    names = [r["model"] for r in read_csv(path)]
    scores = {m: exact_pass(root, m) for m in names}
    if any(v is None for v in scores.values()):
        return None
    lines = ["\\begin{tabular}{lrr}", "\\hline", "Model & pass@1 & pass@8 \\\\", "\\hline"]
    for m in names:
        name = m + (" (control)" if m == "b2-r2-fresh" else "")
        if m == "b2-r2-fresh":
            lines.append("\\hline")
        lines.append(f"{name} & {scores[m]['pass@1']:.3f} & {scores[m]['pass@8']:.3f} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (out / "pass_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {out / 'pass_table.tex'}")
    return scores


BONUS_ROUNDS = [("base", 0), ("dpo-r1", 1), ("dpo-r2", 2), ("dpo-r3", 3)]


def bonus_plot(root, out):
    main_path = root / "results" / "eval" / "summary.csv"
    bonus_path = root / "results" / "eval" / "bonus.csv"
    if not main_path.is_file() or not bonus_path.is_file():
        return None
    listed = {r["model"] for r in read_csv(main_path) + read_csv(bonus_path)}
    if any(model not in listed for model, _ in BONUS_ROUNDS):
        return None
    scores = {model: exact_pass(root, model) for model, _ in BONUS_ROUNDS}
    if any(v is None for v in scores.values()):
        return None
    rounds = [{"round": n, "model": model, "pass@1": scores[model]["pass@1"], "pass@8": scores[model]["pass@8"]}
              for model, n in BONUS_ROUNDS]
    change = {k: rounds[3][k] - rounds[2][k] for k in ["pass@1", "pass@8"]}
    fig, ax = plt.subplots(figsize=(3.0, 2.9))
    for key, color, style in [("pass@1", ONE, "-"), ("pass@8", "#8d99a6", "--")]:
        values = [r[key] for r in rounds]
        ax.plot(range(4), values, style, color=color, marker="o", label=key)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{r['round']}\n{r['model']}" for r in rounds])
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(0, min(1, max(r["pass@8"] for r in rounds) + 0.2))
    ax.set_ylabel("held-out score")
    ax.set_title("held-out pass@k against round", loc="left")
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
    save(fig, out, "bonus_rounds.png")
    return {"rounds": rounds, "change_round_2_to_3": change}


def main():
    ap = argparse.ArgumentParser(description="Make the required plots from data/, results/ and adapters/.")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=None, help="default: <root>/plots")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    numbers = {
        "timing": timing_plot(root, out),
        "q1": q1_plot(root, out),
        "curves_dpo": curves_plot(root, out, "dpo", ["dpo-r1", "dpo-r2"], ["loss", "margin", "accuracy"]),
        "curves_b2": curves_plot(root, out, "b2", ["b2-r1", "naive-r1", "b2-r2", "b2-r2-fresh"], ["clip_frac", "mean_w", "kl"]),
        "rounds": rounds_plot(root, out),
        "q2": q2_plot(root, out),
        "q3": q3_plot(root, out),
        "q5": curves_plot(root, out, "q5", ["b2-r2", "b2-r2-c5"], ["trunc_frac", "kl"]),
        "pass": pass_table(root, out),
        "bonus": bonus_plot(root, out),
    }
    for name, value in numbers.items():
        if value is None:
            print(f"skipped {name}: input files not found")
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8")
    print(f"written: {out / 'numbers.json'}")


if __name__ == "__main__":
    main()
