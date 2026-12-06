# Makes a random PEFT LoRA adapter with the settings of rl/common.py (rank 16, alpha 32, seven projections),
# to test scripts/convert_adapter.sh and C5 before the real adapters exist. Usage: random_adapter.py HF_DIR OUT_DIR
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

base, out = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=targets, init_lora_weights="gaussian")
model = get_peft_model(model, cfg)
with torch.no_grad():
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.normal_(0.0, 0.001)
model.save_pretrained(out)
print(f"random adapter -> {out}")
