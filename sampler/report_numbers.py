# Numbers for report/sections/sampler.tex: writes sampler/numbers.json and sampler/numbers.tex (the macro \sm{key}) from
# results/timing.csv, results/sampler/, results/c1/, results/c5/ and models/hf/config.json. A key whose input file is
# missing is left out and reported, and LaTeX then stops at that key. Usage: python sampler/report_numbers.py [--root DIR]
import argparse
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = Path("models") / "llama-3.2-1b-instruct-Q4_K_M.gguf"


def fmt(x, digits):
    return f"{x:,.{digits}f}".replace(",", "{,}")


def exact(x):
    return "0" if x == 0 else f"{x:.1g}"


def gflop_per_token(path):
    # Two FLOP per weight of every matrix product (attention over the cache adds a few percent at this context length).
    if not path.is_file():
        return None
    c = json.loads(path.read_text())
    h, n = c["hidden_size"], c["num_hidden_layers"]
    kv = h // c["num_attention_heads"] * c["num_key_value_heads"]
    return 2 * (n * (2 * h * h + 2 * h * kv + 3 * h * c["intermediate_size"]) + c["vocab_size"] * h) / 1e9


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def rate(r):
    return int(r["rollouts"]) * 3600 / float(r["wall_s"])


def timing_rows(out, res):
    path = res / "timing.csv"
    if not path.is_file():
        return
    rows = list(csv.DictReader(open(path)))
    first = {}
    for r in rows:
        first.setdefault(r["mode"], r)
    for mode in ["naive", "a1"]:
        if mode in first:
            r = first[mode]
            out[f"{mode}.rph"] = fmt(rate(r), 0)
            out[f"{mode}.prefill"] = fmt(float(r["prefill_tokens_per_task"]), 0)
            out[f"{mode}.decode"] = fmt(float(r["decode_tok_s"]), 1)
            out[f"{mode}.rss"] = fmt(float(r["peak_rss_mb"]), 0)
            out[f"{mode}.tasks"] = r["tasks"]
            out[f"{mode}.rollouts"] = r["rollouts"]
    # The A1 + A2 row and the A1 rows just before and after it, so that the table and the timing plot read one file.
    # Rates come from rollouts and wall_s, not from the one-decimal rollouts_per_hour column, so each is rounded once.
    for i, r in enumerate(rows):
        if r["mode"] == "a1+a2":
            before = next((x for x in reversed(rows[:i]) if x["mode"] == "a1"), None)
            after = next((x for x in rows[i + 1:] if x["mode"] == "a1"), None)
            for key, x in [("a2", r), ("a2.base", before)]:
                if x:
                    out[f"{key}.rph"] = fmt(rate(x), 0)
                    out[f"{key}.prefill"] = fmt(float(x["prefill_tokens_per_task"]), 0)
                    out[f"{key}.decode"] = fmt(float(x["decode_tok_s"]), 1)
                    out[f"{key}.rss"] = fmt(float(x["peak_rss_mb"]), 0)
            if after:
                out["a2.after.rph"] = fmt(rate(after), 0)
            break


def q4(out, runs, roof, model_bytes, gflop):
    n, a = runs.get("naive-7dec"), runs.get("a1-7dec")
    if not (n and a):
        return
    saved = n["wall_s"] - a["wall_s"]
    out["naive.tokens"] = fmt(n["tokens_per_rollout"], 1)
    out["a1.tokens"] = fmt(a["tokens_per_rollout"], 1)
    out["q4.speedup"] = fmt(a["rollouts_per_hour"] / n["rollouts_per_hour"], 2)
    if "a1-7dec-repeat" in runs:
        out["q4.speedup.repeat"] = fmt(runs["a1-7dec-repeat"]["rollouts_per_hour"] / n["rollouts_per_hour"], 2)
    if a.get("shared_prefix"):
        out["a1.prefix"] = str(a["shared_prefix"])
        out["a1.suffix"] = fmt(n["prefill_tokens_per_task"] * n["tasks"] / n["rollouts"] - a["shared_prefix"], 0)
    out["q4.saved"] = fmt(saved, 0)
    out["q4.prefill.saved"] = fmt(n["prefill_s"] - a["prefill_s"], 0)
    out["q4.prefill.share"] = fmt(100 * (n["prefill_s"] - a["prefill_s"]) / saved, 0)
    out["q4.naive.prefill.share"] = fmt(100 * n["prefill_s"] / n["wall_s"], 0)
    out["q4.naive.pp"] = fmt(n["prefill_tokens_per_task"] * n["tasks"] / n["prefill_s"], 0)
    out["q4.a1.decode.share"] = fmt(100 * a["decode_s"] / a["wall_s"], 1)
    out["q4.prefill.cut"] = fmt(100 * (1 - a["prefill_tokens_per_task"] / n["prefill_tokens_per_task"]), 1)
    out["q4.naive.ms"] = fmt(1000 / n["decode_tok_s"], 1)
    out["q4.a1.ms"] = fmt(1000 / a["decode_tok_s"], 1)
    out["q4.decode.gain"] = fmt(a["decode_tok_s"] / n["decode_tok_s"], 2)
    out["q4.a1.live"] = fmt(a["decoded"] / a["steps"], 1)
    out["q4.a1.steps"] = fmt(a["steps"], 0)
    if roof and model_bytes:
        bound = roof["read_gbs"] * 1e9 / model_bytes
        out["roof.gbs"] = fmt(roof["read_gbs"], 1)
        out["roof.tps"] = fmt(bound, 0)
        out["roof.naive.share"] = fmt(100 * n["decode_tok_s"] / bound, 0)
        out["roof.ms"] = fmt(1000 / bound, 1)
    if roof and gflop:
        out["model.gflop"] = fmt(gflop, 2)
        out["roof.fma.gflops"] = fmt(roof["fma_gflops"], 0)
        out["roof.fma.tps"] = fmt(roof["fma_gflops"] / gflop, 0)


def bench(out, res):
    rates, prefill = {}, []
    for path in sorted(glob.glob(str(res / "sampler" / "batched-bench-*.txt"))):
        for line in open(path):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 10 and cells[2].isdigit() and cells[1] == "64":
                rates.setdefault(int(cells[2]), []).append(float(cells[7]))
                if cells[2] == "1":
                    prefill.append(float(cells[5]))
    if not rates:
        return
    out["bench.pp"] = fmt(sum(prefill) / len(prefill), 0)
    out["bench.runs"] = str(len(rates[1]))
    out["bench.t1"] = fmt(sum(rates[1]) / len(rates[1]), 0)
    many = [x for b, v in rates.items() if 4 <= b <= 16 for x in v]
    if many:
        out["bench.lo"] = fmt(min(many), 0)
        out["bench.hi"] = fmt(max(many), 0)


def a2(out, runs, s):
    base, main = runs.get("a1-base"), runs.get("a2-main")
    if base and main:
        out["a2.speedup"] = fmt(main["rollouts_per_hour"] / base["rollouts_per_hour"], 2)
        out["a2.tokens"] = fmt(main["tokens_per_rollout"], 1)
        out["a2.base.tokens"] = fmt(base["tokens_per_rollout"], 1)
        out["a2.token.cut"] = fmt(100 * (1 - main["tokens_per_rollout"] / base["tokens_per_rollout"]), 0)
        out["a2.steps.cut"] = fmt(100 * (1 - main["steps"] / base["steps"]), 0)
        out["a2.trunc"] = fmt(100 * main["truncated"], 1)
        out["a2.base.trunc"] = fmt(100 * base["truncated"], 1)
        if "naive-7dec" in runs:
            out["a2.vs.naive"] = fmt(main["rollouts_per_hour"] / runs["naive-7dec"]["rollouts_per_hour"], 1)
        after = runs.get("a1-after")
        if after:
            out["a2.speedup.after"] = fmt(main["rollouts_per_hour"] / after["rollouts_per_hour"], 2)
    if s:
        out["a2.format"] = fmt(100 * s["a2"]["format_ok"], 1)
        out["a2.base.format"] = fmt(100 * s["a1"]["format_ok"], 1)
        out["a2.reward"] = fmt(s["a2"]["mean_reward"], 3)
        out["a2.base.reward"] = fmt(s["a1"]["mean_reward"], 3)
        out["a2.dreward"] = f"{s['reward_a2_minus_a1']['mean']:+.3f}"
        if s["reward_a2_minus_a1"]["se"] is not None:
            out["a2.dreward.se"] = fmt(s["reward_a2_minus_a1"]["se"], 3)
        out["a2.mask.ms"] = fmt(s["a2"]["mask_ms_per_token"], 2)
        out["a2.states"] = str(s["a2"]["grammar_states"])
        z = s["log_z"]
        out["logz.masked"] = fmt(100 * z["masked_share"], 1)
        out["logz.mean"] = fmt(z["mean_per_token"], 3)
        out["logz.min"] = fmt(z["min"], 1)
        out["logz.rollout.mean"] = fmt(z["mean_per_rollout"], 2)
        out["logz.rollout.median"] = fmt(z["median_per_rollout"], 2)
        out["logz.rollout.low"] = fmt(100 * z["rollouts_below_log_0_1"], 0)
        out["logz.first"] = fmt(z["mean_first_token"], 3)
        if z["mean_stop_token"] is not None:
            out["logz.stop"] = fmt(z["mean_stop_token"], 2)
        if z.get("stop_share") is not None:
            out["logz.stop.share"] = fmt(100 * z["stop_share"], 1)
        m = s.get("same_tokens")
        if m:
            out["a2.n"] = str(m["completions"])
            out["a2.prefix"] = str(m["a2_is_a1_prefix"])
            out["a2.parted.mask"] = str(m["parted_same_batch"])
            out["a2.parted.batch"] = str(m["parted_batch_changed"])
            out["a2.same.reward"] = str(m["same_reward"])
            if m.get("same_batch_max_a1_logprob") is not None:
                out["a2.parted.lp"] = fmt(m["same_batch_max_a1_logprob"], 1)
        # The report says every format failure hit the token limit inside its block; give the counts only when that holds.
        runs = [s["a1"], s["a2"]]
        if all("format_fail_in_block" in r for r in runs):
            if all(r["format_fail"] == r["format_fail_in_block"] for r in runs):
                out["a2.base.fail"] = str(s["a1"]["format_fail"])
                out["a2.fail"] = str(s["a2"]["format_fail"])
            else:
                print("a2.fail and a2.base.fail left out: a format failure was not cut at the token limit inside its block")


def health(out, res):
    faults = []
    for path in sorted(glob.glob(str(res / "sampler" / "runs" / "*.time"))):
        m = re.search(r"Major \(requiring I/O\) page faults: (\d+)", Path(path).read_text())
        if m:
            faults.append(int(m.group(1)))
    if faults:
        out["runs.majflt"] = str(max(faults))
    health_log = res / "sampler" / "runs" / "a1-7dec.health"
    if health_log.is_file():
        swap = re.findall(r"^(?:before|after): .*pswp_in_out=\d+,(\d+)", health_log.read_text(), re.MULTILINE)
        if len(swap) == 2:
            out["a1.system.swapouts"] = fmt(int(swap[1]) - int(swap[0]), 0)


def rerun(out, res):
    # The timing rerun of 10 Dec (same binary, shard and settings as the table), with the system swap counters
    # read before and after each run. Keys only when all three runs finished and their records are complete.
    rates, swapped, faults, rss = {}, [0, 0], [], []
    for key, tag in [("naive", "naive-10dec"), ("a1", "a1-10dec"), ("a2", "a2-10dec")]:
        base = res / "sampler" / "runs" / tag
        stats, health_log, time_log = load(f"{base}.stats.json"), Path(f"{base}.health"), Path(f"{base}.time")
        if not (stats and health_log.is_file() and time_log.is_file()):
            return
        text = health_log.read_text()
        counters = re.findall(r"^(?:before|after): .*pswp_in_out=(\d+),(\d+)", text, re.MULTILINE)
        if len(counters) != 2 or not re.search(r"^after: .*rc=0\b", text, re.MULTILINE):
            return
        for i in range(2):
            swapped[i] += int(counters[1][i]) - int(counters[0][i])
        t = time_log.read_text()
        faults.append(int(re.search(r"Major \(requiring I/O\) page faults: (\d+)", t).group(1)))
        rss.append(int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", t).group(1)))
        rates[key] = stats["rollouts"] * 3600 / stats["wall_s"]
    for key, v in rates.items():
        out[f"rerun.{key}.rph"] = fmt(v, 0)
    out["rerun.speedup"] = fmt(rates["a1"] / rates["naive"], 2)
    out["rerun.a2.gain"] = fmt(rates["a2"] / rates["a1"], 2)
    out["rerun.swapins"] = fmt(swapped[0], 0)
    out["rerun.swapouts"] = fmt(swapped[1], 0)
    out["rerun.majflt"] = str(max(faults))
    out["rerun.rss"] = fmt(max(rss) / 1024, 0)


def c1(out, res):
    same, full = [], []
    for path in sorted(glob.glob(str(res / "c1" / "*.json"))):
        d = json.load(open(path))
        if d.get("mode") != "a1":
            continue
        (full if d["layout"] == "full" else same).append(d)
    if same:
        out["c1.files"] = str(len(same))
        out["c1.tokens"] = fmt(sum(d["tokens"] for d in same), 0)
        out["c1.same.max"] = exact(max(d["max_abs_diff"] for d in same))
    if full:
        out["c1.full.max"] = fmt(max(d["max_abs_diff"] for d in full), 2)
        out["c1.full.mean"] = fmt(sum(d["mean_abs_diff"] * d["tokens"] for d in full) / sum(d["tokens"] for d in full), 3)
    for d in [load(res / "c1" / "a2-main.json"), load(res / "c1" / "a2-main-full-layout.json")]:
        if d:
            key = "c1.a2.full" if d["layout"] == "full" else "c1.a2"
            out[f"{key}.max"] = exact(d["max_abs_diff"]) if key == "c1.a2" else fmt(d["max_abs_diff"], 2)
            out[f"{key}.tokens"] = fmt(d["tokens"], 0)
            if "completions" in d:
                out[f"{key}.completions"] = str(d["completions"])


def c5(out, res):
    rows = [json.load(open(p)) for p in sorted(glob.glob(str(res / "c5" / "*.merged-bf16*.json")))]
    rows = [r for r in rows if r.get("prompts")]
    if not rows:
        return
    out["c5.adapters"] = str(len(rows))
    out["c5.prompts"] = str(rows[0]["prompts"])
    for r in rows:
        if r.get("adapter") in {"dpo-r1", "b2-r1", "naive-r1"}:
            out[f"c5.{r['adapter']}.ident"] = str(r["identical"])
    shift = load(res / "c5" / "shift-5rows-float32-reference.json")
    if shift:
        f16 = shift["gguf"]["llama-3.2-1b-instruct-f16.gguf"]
        pilots = [f16[name] for name in ("dpo-r1", "b2-r1")]
        corr = min(row["vs_hf"]["exact"]["corr"] for row in pilots)
        out["c5.shift.corr.floor"] = fmt(math.floor(corr * 10000) / 10000, 4)
        out["c5.shift.tasks"] = str(len(shift["tasks"]))
        out["c5.shift.tokens"] = str(shift["tokens"])
        out["c5.shift.top1.min"] = fmt(min(row["top1_agreement_vs_hf"]["exact"] for row in pilots), 1)
    ident = [r["identical"] for r in rows]
    top1 = [100 * r["top1_agreement"] for r in rows]
    pg = [r["ppl_gguf"] for r in rows]
    ph = [r["ppl_hf"] for r in rows]
    out["c5.ident.min"], out["c5.ident.max"] = str(min(ident)), str(max(ident))
    out["c5.top1.min"], out["c5.top1.max"] = fmt(min(top1), 1), fmt(max(top1), 1)
    out["c5.pplg.min"], out["c5.pplg.max"] = fmt(min(pg), 2), fmt(max(pg), 2)
    out["c5.pplh.min"], out["c5.pplh.max"] = fmt(min(ph), 2), fmt(max(ph), 2)
    base = [r["base"] for r in rows if isinstance(r.get("base"), dict) and "top1_agreement" in r["base"]]
    if base:
        out["c5.base.ident"] = str(base[0]["identical"])
        out["c5.base.top1"] = fmt(100 * base[0]["top1_agreement"], 1)
        out["c5.base.pplg"] = fmt(base[0]["ppl_gguf"], 2)
        out["c5.base.pplh"] = fmt(base[0]["ppl_hf"], 2)
    tensors = load(res / "c5" / "gguf_tensors.json")
    if tensors:
        out["c5.tensor.adapters"] = str(len(tensors))
        out["c5.tensor.max"] = exact(max(v["max_abs_diff"] for v in tensors.values()))
        out["c5.tensor.count"] = str(next(iter(tensors.values()))["gguf_tensors"])
    merge = load(res / "c5" / "merge_loss.json")
    kept = [100 * v["kept_share"] for v in (merge or {}).values() if isinstance(v, dict) and "kept_share" in v]
    if kept:
        out["c5.merge.kept.min"], out["c5.merge.kept.max"] = fmt(min(kept), 0), fmt(max(kept), 0)


def c5_controls(out, res):
    # The diagnostic greedy controls of C5 for b2-r1 (checks/c5_roundtrip/controls.py): GGUF + LoRA on the f16 and on
    # the Q4_K_M base against the unmerged float32 HF model, and the bf16-merged HF model against the float32 one.
    ctl = load(res / "c5" / "diag-greedy" / "b2-r1.controls.json")
    if not ctl:
        return
    for key, name in [("f16", "f16_lora_vs_exact"), ("q4", "q4_lora_vs_exact")]:
        out[f"c5.ctl.{key}.ident"] = str(ctl[name]["identical"])
        out[f"c5.ctl.{key}.top1"] = fmt(100 * ctl[name]["top1_agreement"], 1)
    out["c5.ctl.merge.ident"] = str(ctl["merged_bf16_vs_exact_hf_only"]["identical"])
    out["c5.ctl.repeat.ident"] = str(ctl["q4_lora_repeat"]["identical"])
    out["c5.ctl.tokens"] = fmt(ctl["f16_lora_vs_exact"]["sample_tokens"], 0)


def tex(numbers):
    lines = ["% Written by sampler/report_numbers.py; do not edit by hand.",
             "\\def\\sm#1{\\ifcsname sm@#1\\endcsname\\csname sm@#1\\endcsname\\else\\errmessage{sampler number #1 missing}\\fi}"]
    for k, v in numbers.items():
        lines.append(f"\\expandafter\\def\\csname sm@{k}\\endcsname{{{v}}}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Write sampler/numbers.json and sampler/numbers.tex for the report.")
    ap.add_argument("--root", default=str(ROOT), help="folder holding results/, models/ and report/")
    root = Path(ap.parse_args().root)
    res = root / "results"
    out = {}
    runs = load(res / "sampler" / "timing-runs.json") or {}
    model = root / MODEL
    model_bytes = model.stat().st_size if model.is_file() else None
    if model_bytes:
        out["model.mb"] = fmt(model_bytes / 1e6, 1)
    timing_rows(out, res)
    q4(out, runs, load(res / "sampler" / "roofline.json"), model_bytes, gflop_per_token(root / "models" / "hf" / "config.json"))
    bench(out, res)
    health(out, res)
    rerun(out, res)
    a2(out, runs, load(res / "sampler" / "a2-summary.json"))
    c1(out, res)
    c5(out, res)
    c5_controls(out, res)
    (root / "sampler").mkdir(parents=True, exist_ok=True)
    (root / "sampler" / "numbers.json").write_text(json.dumps(out, indent=1) + "\n")
    (root / "sampler" / "numbers.tex").write_text(tex(out))
    used = set()
    section = root / "report" / "sections" / "sampler.tex"
    if section.is_file():
        used = set(re.findall(r"\\sm\{([^}]+)\}", re.sub(r"(?m)^%.*$", "", section.read_text())))
    missing = sorted(used - set(out))
    print(f"{len(out)} numbers written to sampler/numbers.json and sampler/numbers.tex")
    if missing:
        print("missing in report/sections/sampler.tex: " + ", ".join(missing))
        sys.exit(1)


if __name__ == "__main__":
    main()
