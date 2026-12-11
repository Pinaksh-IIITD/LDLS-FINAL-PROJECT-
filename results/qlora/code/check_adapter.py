# Sanity checks of one trained QLoRA adapter before conversion: weights hash, NF4 flag, data hashes, hyperparameters and
# tensor names and shapes against the bf16 adapter of the same loss, finite values, trained LoRA B. Exit 1 on any problem.
import ast
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def hyper(meta):
    h = meta["hyperparameters"]
    return ast.literal_eval(h) if isinstance(h, str) else h


path, twin = Path(sys.argv[1]), Path(sys.argv[2])
meta, tmeta = (json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in (path, twin))
hp, thp = hyper(meta), hyper(tmeta)
problems = []
weights = path / "adapter_model.safetensors"
if hashlib.sha256(weights.read_bytes()).hexdigest() != meta["weights_sha256"]:
    problems.append("weights_sha256 in meta.json differs from the file")
if hp.get("quantization") != "nf4-qlora":
    problems.append(f"quantization is {hp.get('quantization')}")
if meta["loss"] != tmeta["loss"] or meta["round"] != tmeta["round"]:
    problems.append("loss or round differs from the bf16 adapter")
differ = {k: [hp.get(k), thp.get(k)] for k in sorted(set(hp) | set(thp)) if hp.get(k) != thp.get(k)}
if set(differ) - {"quantization"}:
    problems.append(f"hyperparameters differ from the bf16 adapter: {sorted(set(differ) - {'quantization'})}")
if meta.get("used") != tmeta.get("used"):
    problems.append(f"training data used differs: {meta.get('used')} against {tmeta.get('used')}")
data = {d["path"]: d["sha256"] for d in meta["data"]}
tdata = {d["path"]: d["sha256"] for d in tmeta["data"]}
for p in ("data/r0/rollouts.jsonl", "data/r0/pairs.jsonl"):
    if p in tdata and data.get(p) != tdata[p]:
        problems.append(f"{p} hash differs from the verified input")
if "data/r0/prepass-base-nf4.jsonl" not in data:
    problems.append("the NF4 prepass is not the recorded prepass")
w = load_file(str(weights))
ref = load_file(str(twin / "adapter_model.safetensors"))
if sorted(w) != sorted(ref) or any(w[k].shape != ref[k].shape for k in w):
    problems.append("tensor names or shapes differ from the bf16 adapter")
bad = [k for k, t in w.items() if not torch.isfinite(t).all()]
if bad:
    problems.append(f"{len(bad)} tensors hold NaN or inf")
b = [k for k in w if "lora_B" in k]
zero = [k for k in b if not float(w[k].abs().max()) > 0]
if not b or zero:
    problems.append(f"{len(zero)} of {len(b)} lora_B tensors are still zero")
norm = lambda d, keys: round(sum(float(d[k].float().norm() ** 2) for k in keys) ** 0.5, 6)
print(json.dumps({"adapter": path.name, "twin": twin.name, "tensors": len(w), "lora_B": len(b),
                  "dtypes": sorted({str(t.dtype) for t in w.values()}), "lora_B_norm": norm(w, b), "twin_lora_B_norm": norm(ref, b),
                  "loss": meta["loss"], "round": meta["round"], "steps": hp.get("steps"), "used": meta.get("used"),
                  "differ": differ, "data": data, "problems": problems}))
sys.exit(1 if problems else 0)
