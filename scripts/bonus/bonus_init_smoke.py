# Gate D: the round-3 initialisation path with the real base model on CPU. (1) load_policy puts every dpo-r2 LoRA
# tensor into the model unchanged (no missing or extra keys); (2) one rl/train.py step from --init-adapter dpo-r2 runs
# on real pairs with the base reference, records round 3 and the init adapter, and changes the weights.
# Usage: bonus_init_smoke.py REPO OUTDIR ROLLOUTS PREPASS PAIRS [BASE]  (BASE: the HF snapshot folder; default REPO/models/hf)
import json
import sys
from pathlib import Path

root, outdir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
rollouts, prepass, pairs = sys.argv[3:6]
sys.path.insert(0, str(root))
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from rl.common import load_policy  # noqa: E402
from rl import train  # noqa: E402

base = Path(sys.argv[6]) if len(sys.argv) > 6 else root / "models" / "hf"
rev = "9213176726f574b556790deb65791e0c5aa438b6"
adapter = root / "adapters" / "dpo-r2"
saved = load_file(str(adapter / "adapter_model.safetensors"))
model = load_policy(str(base), str(adapter), "cpu")
state = {k: v for k, v in model.state_dict().items() if "lora_" in k}


def norm(k):
    return k.replace(".default", "").replace("base_model.model.", "")


loaded = {norm(k): v for k, v in state.items()}
want = {norm(k): v for k, v in saved.items()}
missing = sorted(set(want) - set(loaded))
extra = sorted(set(loaded) - set(want))
diff = max((loaded[k].float() - want[k].float()).abs().max().item() for k in want if k in loaded)
nonzero_b = sum(1 for k, v in loaded.items() if "lora_B" in k and v.abs().max().item() > 0)
result = {"saved_tensors": len(want), "model_lora_tensors": len(loaded), "missing": missing[:5], "extra": extra[:5],
          "max_abs_diff": diff, "nonzero_lora_B": nonzero_b,
          "dtypes": sorted({str(v.dtype) for v in state.values()})}
del model
print(json.dumps(result), flush=True)
ok = not missing and not extra and diff == 0.0 and nonzero_b == sum(1 for k in want if "lora_B" in k)

outdir.mkdir(parents=True, exist_ok=True)
argv = ["--loss", "dpo", "--round", "3", "--base", str(base), "--revision", rev, "--init-adapter", str(adapter),
        "--out", str(outdir / "dpo-r3-smoke"), "--rollouts", rollouts, "--prepass", prepass, "--pairs", pairs,
        "--max-steps", "1", "--batch", "1", "--device", "cpu"]
train.main(argv)
log = (outdir / "dpo-r3-smoke" / "train_log.csv").read_text().splitlines()
meta = json.loads((outdir / "dpo-r3-smoke" / "meta.json").read_text())
step1 = dict(zip(log[0].split(","), log[1].split(",")))
result.update({"step1": step1, "meta_round": meta["round"], "meta_init": meta["hyperparameters"]["init_adapter"],
               "meta_reference": meta["hyperparameters"]["dpo_reference"], "meta_data": meta["data"]})
result["weights_changed"] = meta["weights_sha256"] != json.loads((adapter / "meta.json").read_text())["weights_sha256"]
ok = ok and meta["round"] == 3 and meta["hyperparameters"]["init_adapter"] == str(adapter) and result["weights_changed"]
result["pass"] = ok
(outdir / "init-smoke.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
sys.exit(0 if ok else 1)
