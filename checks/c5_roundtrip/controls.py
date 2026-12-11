# Controls for C5: where the greedy disagreement between the GGUF and the Hugging Face model comes from. Reads the two
# diagnostic runs of c5.py with --reference float32 in results/c5/diag-greedy (the adapter on the f16 base and on the
# Q4_K_M base, one Hugging Face run shared through --hf-cache), the C5 run in results/c5 (Q4_K_M base against the
# adapter merged into the bfloat16 model) and the base-only comparison of results/c5/dpo-r1.merged-bf16.6780622.json.
# All compare the same 20 prompts as token IDs. Writes results/c5/diag-greedy/NAME.controls.json.
# Usage: controls.py [NAME]   (default b2-r1, the adapter that sampled round 1)
import json
import statistics
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
c5 = root / "results" / "c5"
diag = c5 / "diag-greedy"
name = sys.argv[1] if len(sys.argv) > 1 else "b2-r1"


def lines(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def fail(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def greedy(xs, ys):
    firsts = []
    for a, b in zip(xs, ys):
        same = 0
        while same < min(len(a), len(b)) and a[same] == b[same]:
            same += 1
        firsts.append(None if a == b else same)
    diffs = [f for f in firsts if f is not None]
    return {"identical": firsts.count(None), "prompts": len(firsts), "first_diff": firsts,
            "median_first_diff": statistics.median(diffs) if diffs else None}


def summary(run):
    keys = ["identical", "prompts", "agreement_rate", "mean_prefix_share", "top1_agreement", "ppl_gguf", "ppl_hf",
            "sample_tokens", "hf_median_margin", "hf_median_margin_at_diff", "hf_steps_below_margin_0.1"]
    return {k: run.get(k) for k in keys}


f16 = json.loads((diag / f"{name}.float32.llama-3.2-1b-instruct-f16.json").read_text())
q4 = json.loads((diag / f"{name}.float32.json").read_text())
spec = json.loads((c5 / f"{name}.merged-bf16.json").read_text())
base = json.loads((c5 / "dpo-r1.merged-bf16.6780622.json").read_text())
f16_rows = lines(diag / f"{name}.float32.llama-3.2-1b-instruct-f16.jsonl")
q4_rows = lines(diag / f"{name}.float32.jsonl")
spec_rows = lines(c5 / f"{name}.merged-bf16.jsonl")
hf = json.loads((diag / f"hf-{name}.float32.json").read_text())

ids = [x["id"] for x in spec_rows]
if not ([x["id"] for x in f16_rows] == [x["id"] for x in q4_rows] == [x["id"] for x in hf["outputs"]] == ids
        == f16["tasks"] == q4["tasks"] == spec["tasks"] == base["tasks"]):
    fail("the runs do not use the same 20 prompts")
same = ["gguf_sha256", "weights_sha256", "config_sha256", "rollouts_sha256", "max_new_tokens"]
if any(f16[k] != spec[k] or q4[k] != spec[k] for k in same):
    fail("the runs do not use the same adapter files, sample and settings")
if f16["reference"] != "float32" or q4["reference"] != "float32" or spec["reference"] != "merged_bf16":
    fail("unexpected references")
if q4["base_gguf_sha256"] != spec["base_gguf_sha256"] or f16["base_gguf_sha256"] == spec["base_gguf_sha256"]:
    fail("unexpected base GGUF files")

result = {
    "check": "C5 controls",
    "adapter": name,
    "tasks": ids,
    "files": {"adapter_gguf_sha256": spec["gguf_sha256"], "weights_sha256": spec["weights_sha256"],
              "q4_k_m_base_sha256": spec["base_gguf_sha256"], "f16_base": f16.get("base_gguf"),
              "f16_base_sha256": f16["base_gguf_sha256"], "rollouts_sha256": spec["rollouts_sha256"]},
    "spec_check_q4_lora_vs_merged_bf16": summary(spec),
    "q4_lora_vs_exact": summary(q4),
    "f16_lora_vs_exact": summary(f16),
    "merged_bf16_vs_exact_hf_only": greedy([x["hf_ids"] for x in spec_rows], [x["greedy_ids"] for x in hf["outputs"]]),
    "q4_lora_repeat": greedy([x["gguf_ids"] for x in spec_rows], [x["gguf_ids"] for x in q4_rows]),
    "q4_base_vs_bf16_base_no_adapter": {k: base["base"].get(k) for k in
                                        ["identical", "prompts", "mean_prefix_share", "top1_agreement", "ppl_gguf", "ppl_hf"]},
}
out = diag / f"{name}.controls.json"
out.write_text(json.dumps(result, indent=1) + "\n")
for k, v in result.items():
    if isinstance(v, dict) and "identical" in v:
        print(f"{k}: {v['identical']}/{v['prompts']} identical" + (f", top-1 {v['top1_agreement']:.4f}" if v.get("top1_agreement") else ""))
print(f"wrote {out.relative_to(root)}")
