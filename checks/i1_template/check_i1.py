# I1 check (PLAN.md I1): the GGUF tokenizer (llama-tokenize, special tokens parsed, no BOS added) must give exactly the HF token IDs.
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent.parent
model = sys.argv[1] if len(sys.argv) > 1 else "models/llama-3.2-1b-instruct-Q4_K_M.gguf"
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "checks" / "i1_template" / "result.json"
prompts = [json.loads(line) for line in open(root / "sampler" / "prompts.jsonl", encoding="utf-8")]

h = hashlib.sha256()
with open(root / model, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
        h.update(block)

bad = []
with tempfile.TemporaryDirectory() as tmp:
    text_file = Path(tmp) / "prompt.txt"
    for p in prompts:
        text_file.write_text(p["text"], encoding="utf-8")
        out = subprocess.run([str(root / "build" / "bin" / "llama-tokenize"), "-m", str(root / model), "-f", str(text_file),
                              "--ids", "--no-bos", "--log-disable"], capture_output=True, text=True, check=True).stdout
        ids = json.loads(out.strip().splitlines()[-1])
        if ids != p["hf_ids"]:
            bad.append(p["task_id"])

result = {
    "model_file": Path(model).name,
    "model_sha256": h.hexdigest(),
    "date_string": "26 Jul 2024",
    "prompts": len(prompts),
    "identical": len(prompts) - len(bad),
    "different": bad,
    "examples": [{"task_id": p["task_id"], "tokens": len(p["hf_ids"])} for p in prompts[:5]],
}
out_path.write_text(json.dumps(result, indent=1) + "\n")
print(f"I1: {result['identical']}/{len(prompts)} prompts give identical token IDs")
sys.exit(1 if bad else 0)
