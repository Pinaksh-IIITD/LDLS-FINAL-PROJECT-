# Measures how much of a LoRA update survives a merge into the bfloat16 base weights. For every adapted matrix W, the
# update D = (alpha / r) B A is added to W in float32 and rounded to bfloat16, as a bfloat16 merge does, and the change
# that remains is compared with D. A base weight is already a bfloat16 number, so an update smaller than half its
# rounding step is lost. Writes results/c5/merge_loss.json.
# Usage: merge_loss.py NAME [NAME ...]
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

root = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


base_file = root / "models" / "hf" / "model.safetensors"
base = safe_open(str(base_file), "pt")
out = {"base_safetensors_sha256": sha256(base_file)}
for name in sys.argv[1:]:
    folder = root / "adapters" / name
    cfg = json.loads((folder / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = safe_open(str(folder / "adapter_model.safetensors"), "pt")
    keys = sorted(k for k in lora.keys() if k.endswith("lora_A.weight"))
    total = kept = err = changed = count = 0.0
    dtypes = set()
    for ka in keys:
        a = lora.get_tensor(ka).float()
        b = lora.get_tensor(ka.replace("lora_A", "lora_B")).float()
        w = base.get_tensor(ka.replace("base_model.model.", "").replace(".lora_A.weight", ".weight"))
        dtypes.add(str(w.dtype))
        d = scale * (b @ a)
        got = (w.float() + d).to(torch.bfloat16).float() - w.float()
        total += (d * d).sum().item()
        kept += (got * d).sum().item()
        err += ((got - d) ** 2).sum().item()
        changed += (got != 0).sum().item()
        count += d.numel()
    out[name] = {"weights_sha256": sha256(folder / "adapter_model.safetensors"), "matrices": len(keys), "scale": scale,
                 "base_dtypes": sorted(dtypes), "update_norm": total ** 0.5, "changed_share": changed / count,
                 "kept_share": kept / total, "relative_error": (err / total) ** 0.5}
    print(name, json.dumps(out[name]))
dst = root / "results" / "c5" / "merge_loss.json"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, indent=1) + "\n")
