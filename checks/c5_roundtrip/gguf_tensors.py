# Compares every LoRA tensor in adapters/NAME.gguf with the trained adapter in adapters/NAME/adapter_model.safetensors.
# lora_a must equal lora_A. lora_b must equal lora_B, with the rows of q_proj and k_proj in llama.cpp's rotary order
# (the same permutation convert_hf_to_gguf.py applies to the base q and k weights). Also reads the adapter metadata.
# llama.cpp applies the adapter with scale alpha / rank. Writes results/c5/gguf_tensors.json.
# Usage: gguf_tensors.py NAME [NAME ...]
import json
import re
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "third_party" / "llama.cpp" / "gguf-py"))
from gguf import GGUFReader

hf_cfg = json.loads((root / "models" / "hf" / "config.json").read_text())
n_head, n_kv = hf_cfg["num_attention_heads"], hf_cfg["num_key_value_heads"]
names = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
         "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}


def permute(w, heads):
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def field(reader, key):
    f = reader.fields[key]
    v = f.parts[f.data[0]]
    return v.tobytes().decode() if v.dtype == np.uint8 else v.tolist()[0]


out = {}
for name in sys.argv[1:]:
    reader = GGUFReader(str(root / "adapters" / f"{name}.gguf"))
    gg = {t.name: np.asarray(t.data) for t in reader.tensors}
    types = sorted({t.tensor_type.name for t in reader.tensors})
    st = load_file(str(root / "adapters" / name / "adapter_model.safetensors"))
    cfg = json.loads((root / "adapters" / name / "adapter_config.json").read_text())
    worst, unpermuted, seen = 0.0, 0.0, set()
    for key, a in st.items():
        m = re.search(r"layers\.(\d+)\.\w+\.(\w+)\.lora_(A|B)\.weight$", key)
        layer, module, side = m.groups()
        g = f"blk.{layer}.{names[module]}.weight.lora_{side.lower()}"
        seen.add(g)
        want = a.astype(np.float32)
        if side == "B" and module in ("q_proj", "k_proj"):
            unpermuted = max(unpermuted, float(np.abs(gg[g] - want).max()))
            want = permute(want, n_head if module == "q_proj" else n_kv)
        if gg[g].shape != want.shape:
            sys.exit(f"{name}: {g} has shape {gg[g].shape}, expected {want.shape}")
        worst = max(worst, float(np.abs(gg[g] - want).max()))
    out[name] = {"gguf_tensors": len(gg), "safetensors_tensors": len(st), "unmatched_gguf": sorted(set(gg) - seen),
                 "tensor_types": types, "general_type": field(reader, "general.type"),
                 "adapter_type": field(reader, "adapter.type"), "alpha": field(reader, "adapter.lora.alpha"),
                 "config_alpha": cfg["lora_alpha"], "config_r": cfg["r"], "use_rslora": cfg.get("use_rslora"),
                 "max_abs_diff": worst, "max_abs_diff_qk_b_without_permutation": unpermuted}
    print(name, json.dumps(out[name]))
dst = root / "results" / "c5" / "gguf_tensors.json"
dst.write_text(json.dumps(out, indent=1) + "\n")
