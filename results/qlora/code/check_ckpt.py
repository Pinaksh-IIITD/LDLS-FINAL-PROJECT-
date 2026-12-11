# Checkpoint check of one QLoRA round-1 adapter: checkpoints/last.pt must be at the last training step and hold the
# same LoRA tensors as the saved adapter_model.safetensors (bitwise), with finite optimizer state. Prints JSON; exits
# 1 on any problem.
#   python check_ckpt.py ADAPTER_DIR
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

d = Path(sys.argv[1])
state = torch.load(d / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
saved = load_file(d / "adapter_model.safetensors")
steps = sum(1 for _ in open(d / "train_log.csv")) - 1
lora = {k.replace(".default", ""): v for k, v in state["lora"].items()}
problems = []
if state["step"] != steps:
    problems.append(f"checkpoint step {state['step']} but {steps} logged steps")
if set(lora) != set(saved):
    problems.append(f"tensor names differ: {len(set(lora) ^ set(saved))}")
unequal = [k for k in saved if k in lora and not torch.equal(lora[k].to(saved[k].dtype), saved[k])]
if unequal:
    problems.append(f"{len(unequal)} tensors differ from the saved adapter")
opt = [v for s in state["optimizer"]["state"].values() for v in s.values() if torch.is_tensor(v)]
if not all(bool(torch.isfinite(v).all()) for v in opt):
    problems.append("non-finite optimizer state")
out = {"adapter": d.name, "checkpoint_step": state["step"], "logged_steps": steps, "lora_tensors": len(lora),
       "equal_to_saved": len(saved) - len(unequal), "optimizer_tensors": len(opt),
       "last_lr": state["scheduler"].get("_last_lr"), "problems": problems}
print(json.dumps(out))
sys.exit(1 if problems else 0)
