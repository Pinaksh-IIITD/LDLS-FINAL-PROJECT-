# CPU test of the float32 reference of C5 (checks/c5_roundtrip/hf_ref.py) on a tiny random Llama with a small random
# LoRA adapter, loaded the way c5.py loads it: every module computes in float32, and the logits and logprobs equal those
# of the same model in float32 with the adapter merged in float32, the exact merged function.
import sys
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "checks" / "c5_roundtrip"))
from hf_ref import float32_compute

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def make(tmp_path):
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path / "base")
    model = LlamaForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.bfloat16)
    peft = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS, lora_dropout=0.0))
    with torch.no_grad():
        for name, p in peft.named_parameters():
            if "lora_A" in name:
                p.copy_(torch.randn_like(p) * 0.02)
            if "lora_B" in name:
                p.copy_(torch.randn_like(p) * 0.001)
    peft.save_pretrained(tmp_path / "adapter")


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits.double()


def test_float32_reference_is_the_float32_merge(tmp_path):
    make(tmp_path)
    ids = torch.randint(0, 256, (1, 24), generator=torch.Generator().manual_seed(2))

    exact = float32_compute(LlamaForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.bfloat16))
    exact = PeftModel.from_pretrained(exact, tmp_path / "adapter").get_base_model().eval()
    seen = []

    def record(module, inputs, output):
        for x in output if isinstance(output, tuple) else (output,):
            if torch.is_tensor(x) and x.is_floating_point():
                seen.append((type(module).__name__, x.dtype))

    hooks = [m.register_forward_hook(record) for m in exact.modules()]
    a = logits(exact, ids)
    for h in hooks:
        h.remove()
    assert len(seen) > 50 and {d for _, d in seen} == {torch.float32}, sorted({x for x in seen if x[1] != torch.float32})

    base = LlamaForCausalLM.from_pretrained(tmp_path / "base", dtype=torch.float32).eval()
    plain = logits(base, ids)
    merged = PeftModel.from_pretrained(base, tmp_path / "adapter").merge_and_unload().eval()
    b = logits(merged, ids)

    error = (a - b).abs().max().item()
    effect = (b - plain).abs().max().item()
    assert error < 1e-5 and effect > 1000 * error, (error, effect)
    lp = (torch.log_softmax(a, -1) - torch.log_softmax(b, -1)).abs().max().item()
    assert lp < 1e-5, lp
