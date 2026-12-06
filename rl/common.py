# Shared helpers for prepass.py and train.py: one model loader on top of Bhaskera, one teacher-forced logprob pass, file IO.
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import torch
from bhaskera.config import Config
from bhaskera.models import build_model
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA = {"r": 16, "alpha": 32, "dropout": 0.0}
DTYPE = "bfloat16"
VOCAB = 128256


def bhaskera_config(base, dropout=LORA["dropout"]):
    return Config.from_dict({
        "model": {"name": str(base), "dtype": DTYPE, "attn_impl": "sdpa",
                  "fused_linear_ce": False, "use_liger_kernel": False},
        "lora": {"enabled": True, "r": LORA["r"], "alpha": LORA["alpha"], "dropout": dropout,
                 "target_modules": TARGETS},
        "training": {"distributed": {"strategy": "ddp"}},
    })


def load_policy(base, adapter=None, device="cpu", dropout=LORA["dropout"]):
    model, _ = build_model(bhaskera_config(base, dropout), torch.device(device))
    if adapter:
        saved = json.loads((Path(adapter) / "adapter_config.json").read_text(encoding="utf-8"))
        if saved["r"] != LORA["r"] or saved["lora_alpha"] != LORA["alpha"] or sorted(saved["target_modules"]) != sorted(TARGETS):
            raise SystemExit(f"{adapter}: LoRA rank, alpha or targets differ from rl/common.py")
        weights = load_file(str(Path(adapter) / "adapter_model.safetensors"))
        result = set_peft_model_state_dict(model, weights)
        if result.unexpected_keys:
            raise SystemExit(f"{adapter}: unexpected adapter keys {result.unexpected_keys[:3]}")
    return model


def tiny_model():
    path = Path(tempfile.gettempdir()) / "rl-tiny-llama"
    if (path / "config.json").exists():
        return path
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                         tie_word_embeddings=True, bos_token_id=128000, eos_token_id=128009)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(path)
    return path


def completion_logprobs(model, prompt_ids, completions):
    device = next(model.parameters()).device
    p, n = len(prompt_ids), max(len(c) for c in completions)
    ids = torch.zeros(len(completions), p + n, dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros(len(completions), n, dtype=torch.bool)
    for i, c in enumerate(completions):
        ids[i, :p + len(c)] = torch.tensor(list(prompt_ids) + list(c))
        attention[i, :p + len(c)] = 1
        mask[i, :len(c)] = True
    ids, attention, mask = ids.to(device), attention.to(device), mask.to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=attention, logits_to_keep=n + 1).logits[:, :n]
    logits = logits.float()
    targets = ids[:, p:p + n]
    logp = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)
    return torch.where(mask, logp, 0.0), mask


def pad(lists, n, device):
    out = torch.zeros(len(lists), n, device=device)
    for i, x in enumerate(lists):
        out[i, :len(x)] = torch.tensor(x, dtype=torch.float32)
    return out


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent,
                              check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD") + ("+dirty" if git("status", "--porcelain", "--", ".") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def revision_of(base):
    parts = Path(str(base)).parts
    return parts[-1] if len(parts) > 1 and parts[-2] == "snapshots" else None
