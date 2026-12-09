# Adapter shift test for C5. On the fixed C5 sample (completion 0 of the same rollout rows as c5.py), it measures how
# much each adapter changes the logprob of every token: in the GGUF (a base GGUF with and without --lora; the Q4_K_M
# base by default, or several bases with --model) and in the Hugging Face model, with and without the adapter. The
# error of each base is common to both of its runs, so it largely cancels in the shift. HF variants (--hf):
#   exact        bfloat16 checkpoint weights, float32 compute, adapter unmerged in float32 (hf_ref.py): W x + s B A x
#   bf16         plain bfloat16, adapter unmerged: every layer output is rounded to bfloat16 after the adapter term
#   merged_bf16  the adapter merged into the bfloat16 weights (merge_loss.py)
# If the GGUF applies the trained adapter correctly, its shift follows the exact HF shift with a slope near 1, and the
# closer its base is to the checkpoint (f16 rather than Q4_K_M), the higher the correlation. It also records the absolute
# difference of each token's logprob between the GGUF and the HF model (mean and maximum). Writes results/c5/shift.json.
# Usage: shift.py NAME [NAME ...] [--model BASE.gguf ...] [--hf exact,bf16,merged_bf16] [--rollouts FILE] [--n 20]
import argparse
import gc
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from hf_ref import float32_compute

root = Path(__file__).resolve().parents[2]
hf_dir = root / "models" / "hf"

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--model", action="append", help="base GGUF, repeatable (default models/llama-3.2-1b-instruct-Q4_K_M.gguf)")
ap.add_argument("--hf", default="exact,bf16,merged_bf16")
ap.add_argument("--rollouts", default=str(root / "data" / "r0" / "rollouts.jsonl"))
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default=str(root / "results" / "c5" / "shift.json"))
args = ap.parse_args()
torch.set_num_threads(args.threads)
bases = [Path(m) for m in (args.model or [root / "models" / "llama-3.2-1b-instruct-Q4_K_M.gguf"])]
variants = args.hf.split(",")
if not set(variants) <= {"exact", "bf16", "merged_bf16"}:
    sys.exit(f"unknown --hf variant in {args.hf}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


rows = [json.loads(line) for line in open(args.rollouts) if line.strip()]
if len(rows) < args.n:
    sys.exit(f"{args.rollouts} has {len(rows)} rows, need {args.n}")
items = []
for i in range(args.n):
    r = rows[i * len(rows) // args.n]
    items.append({"id": r["task_id"], "prompt_ids": r["prompt_ids"], "score_ids": r["token_ids"][0]})


def gguf(model, name):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.jsonl"
        dst = Path(tmp) / "out.jsonl"
        src.write_text("".join(json.dumps(x) + "\n" for x in items))
        cmd = [str(root / "build" / "bin" / "c5_greedy"), "--in", str(src), "--out", str(dst), "--model", str(model),
               "--threads", str(args.threads), "--max", "1"]
        if name:
            cmd += ["--lora", str(root / "adapters" / f"{name}.gguf")]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            sys.exit(done.stderr)
        out = [json.loads(line) for line in dst.read_text().splitlines()]
    return [v for o in out for v in o["score_lps"]], [v for o in out for v in o["score_top1"]]


def hf(model):
    head = model.lm_head.weight

    def logits(hidden):
        h = hidden.float()
        return torch.cat([h @ head[i:i + 16384].float().T for i in range(0, head.shape[0], 16384)], dim=-1)

    lps, tops = [], []
    with torch.no_grad():
        for x in items:
            run = model.model(torch.tensor([x["prompt_ids"]]), use_cache=True)
            lg = logits(run.last_hidden_state[0, -1:])
            if len(x["score_ids"]) > 1:
                rest = model.model(torch.tensor([x["score_ids"][:-1]]), past_key_values=run.past_key_values,
                                   use_cache=True)
                lg = torch.cat([lg, logits(rest.last_hidden_state[0])])
            lp = torch.log_softmax(lg.double(), dim=-1).gather(1, torch.tensor(x["score_ids"])[:, None])[:, 0]
            lps += lp.tolist()
            tops += torch.argmax(lg, dim=-1).tolist()
    return lps, tops


def load(exact):
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16)
    if exact:
        float32_compute(model)
    model.eval()
    return model


def ppl(lps):
    return math.exp(-sum(lps) / len(lps))


def shift(a, b):
    return torch.tensor(a, dtype=torch.float64) - torch.tensor(b, dtype=torch.float64)


def fit(a, b):
    return {"corr": torch.corrcoef(torch.stack([a, b]))[0, 1].item(), "slope": (a * b).sum().item() / (b * b).sum().item()}


def agree(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a)


def absdiff(a, b):
    d = shift(a, b).abs()
    return {"mean": d.mean().item(), "max": d.max().item()}


g = {}
for base in bases:
    g[base] = {None: gguf(base, None)}
    for name in args.names:
        g[base][name] = gguf(base, name)
        print("gguf", base.name, name, file=sys.stderr)

hb, ha, lora_dtype = {}, {v: {} for v in variants}, {}
for v in [x for x in ["exact", "bf16"] if x in variants]:
    model = load(v == "exact")
    hb[v] = hf(model)
    peft = PeftModel.from_pretrained(model, str(root / "adapters" / args.names[0]), adapter_name=args.names[0])
    for name in args.names[1:]:
        peft.load_adapter(str(root / "adapters" / name), adapter_name=name)
    for name in args.names:
        peft.set_adapter(name)
        lora_dtype[name] = sorted({str(p.dtype) for k, p in peft.named_parameters() if f"lora_A.{name}." in k})
        ha[v][name] = hf(peft.get_base_model())
        print("hf", v, name, lora_dtype[name], file=sys.stderr)
    del peft, model
    gc.collect()
if "merged_bf16" in variants:
    if "bf16" not in hb:
        hb["bf16"] = hf(load(False))
    for name in args.names:
        model = PeftModel.from_pretrained(load(False), str(root / "adapters" / name)).merge_and_unload()
        ha["merged_bf16"][name] = hf(model)
        del model
        gc.collect()
        print("hf merged_bf16", name, file=sys.stderr)
reference = {"exact": "exact", "bf16": "bf16", "merged_bf16": "bf16"}
d = {v: {name: shift(ha[v][name][0], hb[reference[v]][0]) for name in args.names} for v in variants}

result = {"check": "C5 shift", "tasks": [x["id"] for x in items], "tokens": len(g[bases[0]][None][0]),
          "rollouts": args.rollouts, "rollouts_sha256": sha256(args.rollouts), "hf": {}, "gguf": {}}
for v in variants:
    out = {"ppl_base": ppl(hb[reference[v]][0])}
    for name in args.names:
        out[name] = {"ppl": ppl(ha[v][name][0]), "shift_mean": d[v][name].mean().item(), "shift_std": d[v][name].std().item()}
        if v != "exact" and "exact" in variants:
            out[name]["vs_exact"] = fit(d[v][name], d["exact"][name])
    result["hf"][v] = out
for name in args.names:
    result["hf"][name] = {"weights_sha256": sha256(root / "adapters" / name / "adapter_model.safetensors"),
                          "lora_dtype": lora_dtype.get(name)}
for base in bases:
    gb = g[base][None]
    out = {"sha256": sha256(base), "ppl_base": ppl(gb[0]),
           "top1_agreement_base": {v: agree(gb[1], hb[v][1]) for v in hb},
           "lp_absdiff_base": {v: absdiff(gb[0], hb[v][0]) for v in hb}}
    for name in args.names:
        gl = g[base][name]
        dg = shift(gl[0], gb[0])
        out[name] = {"gguf_sha256": sha256(root / "adapters" / f"{name}.gguf"), "ppl": ppl(gl[0]),
                     "shift_mean": dg.mean().item(), "shift_std": dg.std().item(),
                     "vs_hf": {v: fit(dg, d[v][name]) for v in variants},
                     "top1_agreement_vs_hf": {v: agree(gl[1], ha[v][name][1]) for v in variants},
                     "lp_absdiff_vs_hf": {v: absdiff(gl[0], ha[v][name][0]) for v in variants}}
    result["gguf"][base.name] = out
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
