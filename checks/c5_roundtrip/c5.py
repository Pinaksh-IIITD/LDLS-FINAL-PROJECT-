# Check C5: the adapter converted to GGUF (base Q4_K_M + --lora, or the merged fallback) against the Hugging Face
# model with the same adapter. Both get the same 20 prompts as token IDs: greedy outputs are compared as
# token IDs, their top-1 tokens are compared under teacher forcing, and the perplexity of each is measured on a fixed
# sample (completion 0 of the same 20 rollout rows). The rows are spread evenly over the rollout file.
# --reference merged_bf16 (the check as the specification states it): the adapter merged into the bfloat16 HF model,
#   which runs in bfloat16 with float32 logits. A bfloat16 merge rounds away the part of a small update below half a
#   bfloat16 step (merge_loss.py).
# --reference float32 (a diagnostic): the bfloat16 checkpoint weights (float32 weights need about 7.8 GB, over the
#   4.5 GB limit), float32 compute and the adapter unmerged in float32 (hf_ref.py): the exact merged function
#   W x + (alpha / r) B A x, as llama.cpp computes it.
# --base-gguf FILE (a diagnostic): another base GGUF for the --lora route, for example the f16 base, to separate the
#   quantization of the base from the conversion and application of the adapter; it needs its own --out-dir.
# --hf-cache FILE (a diagnostic): keeps the Hugging Face outputs, and reuses them when the adapter, reference, sample
#   and settings are the same, so two bases can be compared with one Hugging Face run.
# The Hugging Face greedy run also records, at every step, the gap between its two most likely tokens (nats), and each
# prompt whose outputs differ records that gap at the first different token.
# Writes results/c5/NAME.REFERENCE.json and .jsonl (REFERENCE merged-bf16 or float32; with --base-gguf, the base name is
# added).
# Usage: c5.py NAME [--reference merged_bf16|float32] [--route lora|merge] [--rollouts FILE] [--n 20] [--max 384]
#        [--threads 4] [--with-base] [--base-gguf FILE --out-dir DIR] [--hf-cache FILE]
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from hf_ref import float32_compute

root = Path(__file__).resolve().parents[2]
base_gguf = root / "models" / "llama-3.2-1b-instruct-Q4_K_M.gguf"
hf_dir = root / "models" / "hf"
eog = [128001, 128008, 128009]

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--reference", default="merged_bf16", choices=["merged_bf16", "float32"])
ap.add_argument("--route", default="lora", choices=["lora", "merge"])
ap.add_argument("--rollouts", default=str(root / "data" / "r0" / "rollouts.jsonl"))
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--max", type=int, default=384)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--with-base", action="store_true", help="also compare the base GGUF with the base HF model")
ap.add_argument("--out-dir", default=str(root / "results" / "c5"))
ap.add_argument("--base-gguf", default=str(base_gguf))
ap.add_argument("--hf-cache")
args = ap.parse_args()


def fail(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_lock(path):
    digest = sha256(path)
    lines = (root / "models" / "models.lock").read_text().splitlines()
    if not any(line.split()[0] == digest and line.endswith(path.name) for line in lines if line.strip()):
        fail(f"{path} (sha256 {digest[:12]}) is not in models/models.lock")
    return digest


def pick_rows():
    rows = [json.loads(line) for line in open(args.rollouts) if line.strip()]
    if len(rows) < args.n:
        fail(f"{args.rollouts} has {len(rows)} rows, need {args.n}")
    out = []
    for i in range(args.n):
        r = rows[i * len(rows) // args.n]
        out.append({"id": r["task_id"], "prompt_ids": r["prompt_ids"], "score_ids": r["token_ids"][0],
                    "behavior_lps": r["behavior_logprobs"][0]})
    return out


def run_gguf(items, model, lora):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.jsonl"
        dst = Path(tmp) / "out.jsonl"
        src.write_text("".join(json.dumps({k: x[k] for k in ["id", "prompt_ids", "score_ids"]}) + "\n" for x in items))
        cmd = [str(root / "build" / "bin" / "c5_greedy"), "--in", str(src), "--out", str(dst), "--model", str(model),
               "--threads", str(args.threads), "--max", str(args.max)]
        if lora:
            cmd += ["--lora", str(lora)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            fail(done.stderr)
        return [json.loads(line) for line in dst.read_text().splitlines()]


def run_hf(items, adapter):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(args.threads)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16)
    if args.reference == "float32":
        float32_compute(model)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload() if args.reference == "merged_bf16" else model.get_base_model()
    model.eval()
    head = model.lm_head.weight

    def logits(hidden):
        h = hidden.float()
        return torch.cat([h @ head[i:i + 16384].float().T for i in range(0, head.shape[0], 16384)], dim=-1)

    out = []
    with torch.no_grad():
        for k, x in enumerate(items):
            n = len(x["prompt_ids"])
            run = model.model(torch.tensor([x["prompt_ids"]]), use_cache=True)
            cache = run.past_key_values
            first = logits(run.last_hidden_state[0, -1:])
            lg = first
            if len(x["score_ids"]) > 1:
                rest = model.model(torch.tensor([x["score_ids"][:-1]]), past_key_values=cache, use_cache=True)
                lg = torch.cat([first, logits(rest.last_hidden_state[0])])
                cache.crop(n)
            lps = torch.log_softmax(lg.double(), dim=-1).gather(1, torch.tensor(x["score_ids"])[:, None])[:, 0]
            greedy, margins = [], []
            last = first[0]
            while len(greedy) < args.max:
                top = torch.topk(torch.log_softmax(last.double(), dim=-1), 2).values
                margins.append(float(top[0] - top[1]))
                y = int(torch.argmax(last))
                greedy.append(y)
                if y in eog:
                    break
                step = model.model(torch.tensor([[y]]), past_key_values=cache, use_cache=True)
                cache = step.past_key_values
                last = logits(step.last_hidden_state[0, -1:])[0]
            out.append({"id": x["id"], "greedy_ids": greedy, "margins": margins, "score_lps": lps.tolist(),
                        "score_top1": torch.argmax(lg, dim=-1).tolist()})
            print(f"[{k + 1}/{len(items)}] {x['id']}  {len(greedy)} greedy tokens (HF)", file=sys.stderr)
    return out


def ppl(lps):
    flat = [v for x in lps for v in x]
    return math.exp(-sum(flat) / len(flat))


def top1(gguf, hf):
    pairs = [(a, b) for g, h in zip(gguf, hf) for a, b in zip(g["score_top1"], h["score_top1"])]
    return sum(a == b for a, b in pairs) / len(pairs)


def compare(items, gguf, hf):
    per = []
    for x, g, h in zip(items, gguf, hf):
        a, b = g["greedy_ids"], h["greedy_ids"]
        same = 0
        while same < min(len(a), len(b)) and a[same] == b[same]:
            same += 1
        gap = h["margins"][same] if a != b and same < len(h.get("margins", [])) else None
        per.append({"id": x["id"], "identical": a == b, "first_diff": None if a == b else same,
                    "prefix_share": same / max(len(a), len(b), 1), "hf_margin_at_diff": gap, "gguf_ids": a, "hf_ids": b})
    gaps = [p["hf_margin_at_diff"] for p in per if p["hf_margin_at_diff"] is not None]
    every = [m for h in hf for m in h.get("margins", [])]
    return per, {
        "prompts": len(per),
        "identical": sum(p["identical"] for p in per),
        "agreement_rate": sum(p["identical"] for p in per) / len(per),
        "mean_prefix_share": sum(p["prefix_share"] for p in per) / len(per),
        "ppl_gguf": ppl([g["score_lps"] for g in gguf]),
        "ppl_hf": ppl([h["score_lps"] for h in hf]),
        "top1_agreement": top1(gguf, hf),
        "sample_tokens": sum(len(x["score_ids"]) for x in items),
        "hf_median_margin": statistics.median(every) if every else None,
        "hf_median_margin_at_diff": statistics.median(gaps) if gaps else None,
        "hf_steps_below_margin_0.1": sum(m < 0.1 for m in every) / len(every) if every else None,
    }


def hf_outputs(items, adapter, key):
    cache = Path(args.hf_cache) if args.hf_cache else None
    if cache and cache.exists():
        saved = json.loads(cache.read_text())
        if saved["key"] == key:
            print(f"Hugging Face outputs reused from {cache}", file=sys.stderr)
            return saved["outputs"]
    out = run_hf(items, adapter)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"key": key, "outputs": out}) + "\n")
    return out


items = pick_rows()
check_lock(base_gguf)
adapter_dir = root / "adapters" / args.name
weights = adapter_dir / "adapter_model.safetensors"
if not weights.exists():
    fail(f"missing {weights}")
diag_base = Path(args.base_gguf).resolve() != base_gguf.resolve()
if diag_base and (args.route != "lora" or Path(args.out_dir).resolve() == (root / "results" / "c5").resolve()):
    fail("--base-gguf is a diagnostic of the --lora route and needs its own --out-dir")
if args.route == "lora":
    model, lora = Path(args.base_gguf).resolve(), root / "adapters" / f"{args.name}.gguf"
else:
    model, lora = root / "models" / f"{args.name}-merged-Q4_K_M.gguf", None
gguf_file = lora or model
gguf_sha = check_lock(gguf_file)
weights_sha = sha256(weights)
config_sha = sha256(adapter_dir / "adapter_config.json")
ledger = root / "models" / "conversions.csv"
records = [r for r in csv.DictReader(open(ledger)) if r["name"] == args.name and r["route"] == args.route] \
    if ledger.exists() else []
if not records or (records[-1]["gguf_sha256"], records[-1]["weights_sha256"], records[-1].get("config_sha256")) != \
        (gguf_sha, weights_sha, config_sha):
    fail(f"{gguf_file.name} is not the latest conversion of the current adapters/{args.name} weights and config "
         f"(models/conversions.csv)")

key = {"adapter": args.name, "weights_sha256": weights_sha, "config_sha256": config_sha, "reference": args.reference,
       "rollouts_sha256": sha256(args.rollouts), "n": args.n, "max": args.max, "threads": args.threads}
per, summary = compare(items, run_gguf(items, model, lora), hf_outputs(items, adapter_dir, key))
result = {
    "check": "C5", "adapter": args.name, "route": args.route, "gguf": str(gguf_file.relative_to(root)),
    "gguf_sha256": gguf_sha, "weights_sha256": weights_sha, "config_sha256": config_sha,
    "base_gguf": os.path.relpath(model if args.route == "lora" else base_gguf, root),
    "base_gguf_sha256": sha256(model if args.route == "lora" else base_gguf), "diagnostic_base": diag_base,
    "reference": args.reference, "hf_dtype": {"merged_bf16": "bfloat16, adapter merged into the bfloat16 weights, float32 logits",
                                              "float32": "bfloat16 weights, float32 compute, adapter unmerged in float32"}[args.reference],
    "rollouts": os.path.relpath(Path(args.rollouts).resolve(), root), "rollouts_sha256": sha256(args.rollouts),
    "sample": "completion 0 of each picked row", "max_new_tokens": args.max, "threads": args.threads,
    "tasks": [x["id"] for x in items],
    **summary,
    "ppl_behavior": ppl([x["behavior_lps"] for x in items]),
}
if args.with_base:
    base_per, base_summary = compare(items, run_gguf(items, model if args.route == "lora" else base_gguf, None), run_hf(items, None))
    result["base"] = base_summary
    for p, b in zip(per, base_per):
        p["base_identical"] = b["identical"]

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
stem = f"{args.name}.{args.reference.replace('_', '-')}" + (f".{model.stem}" if diag_base else "")
(out_dir / f"{stem}.json").write_text(json.dumps(result, indent=1) + "\n")
(out_dir / f"{stem}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in per))
print(json.dumps({k: result[k] for k in ["adapter", "reference", "route", "identical", "prompts", "agreement_rate",
                                         "mean_prefix_share", "top1_agreement", "ppl_gguf", "ppl_hf", "ppl_behavior"]}))
if args.with_base:
    print(json.dumps({"base": base_summary}))
