# CPU test of checks/c5_roundtrip/controls.py on made-up C5 runs of two prompts: it counts identical greedy outputs
# for each comparison and refuses runs that do not share the same prompts.
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def made_up(tmp, tasks=("T1", "T2")):
    (tmp / "checks" / "c5_roundtrip").mkdir(parents=True)
    shutil.copy(ROOT / "checks" / "c5_roundtrip" / "controls.py", tmp / "checks" / "c5_roundtrip")
    c5 = tmp / "results" / "c5"
    diag = c5 / "diag-greedy"
    same = {"gguf_sha256": "g", "weights_sha256": "w", "config_sha256": "c", "rollouts_sha256": "r", "max_new_tokens": 384}
    write(c5 / "b2-r1.merged-bf16.json", {**same, "tasks": ["T1", "T2"], "reference": "merged_bf16",
                                          "base_gguf_sha256": "q4", "identical": 0, "prompts": 2, "top1_agreement": 0.9})
    write(diag / "b2-r1.float32.json", {**same, "tasks": ["T1", "T2"], "reference": "float32", "base_gguf_sha256": "q4",
                                        "identical": 0, "prompts": 2, "top1_agreement": 0.9})
    write(diag / "b2-r1.float32.llama-3.2-1b-instruct-f16.json",
          {**same, "tasks": ["T1", "T2"], "reference": "float32", "base_gguf_sha256": "f16",
           "base_gguf": "models/f16.gguf", "identical": 2, "prompts": 2, "top1_agreement": 1.0})
    write(c5 / "dpo-r1.merged-bf16.6780622.json", {"tasks": ["T1", "T2"], "base": {"identical": 0, "prompts": 2,
                                                                                    "top1_agreement": 0.9}})
    lines(c5 / "b2-r1.merged-bf16.jsonl", [{"id": "T1", "gguf_ids": [1, 2, 9], "hf_ids": [1, 2, 3]},
                                           {"id": "T2", "gguf_ids": [4, 8], "hf_ids": [4, 5]}])
    lines(diag / "b2-r1.float32.jsonl", [{"id": "T1", "gguf_ids": [1, 2, 9]}, {"id": "T2", "gguf_ids": [4, 8]}])
    lines(diag / "b2-r1.float32.llama-3.2-1b-instruct-f16.jsonl", [{"id": t} for t in tasks])
    write(diag / "hf-b2-r1.float32.json", {"key": {}, "outputs": [{"id": "T1", "greedy_ids": [1, 2, 3]},
                                                                 {"id": "T2", "greedy_ids": [4, 6]}]})
    return tmp / "checks" / "c5_roundtrip" / "controls.py"


def test_controls_count_each_comparison(tmp_path):
    done = subprocess.run([sys.executable, made_up(tmp_path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    out = json.loads((tmp_path / "results" / "c5" / "diag-greedy" / "b2-r1.controls.json").read_text())
    assert out["f16_lora_vs_exact"]["identical"] == 2
    assert out["merged_bf16_vs_exact_hf_only"]["identical"] == 1
    assert out["merged_bf16_vs_exact_hf_only"]["first_diff"] == [None, 1]
    assert out["q4_lora_repeat"]["identical"] == 2
    assert out["files"]["f16_base_sha256"] == "f16"


def test_controls_refuse_other_prompts(tmp_path):
    done = subprocess.run([sys.executable, made_up(tmp_path, tasks=("T1", "T3"))], capture_output=True, text=True)
    assert done.returncode == 1
    assert "same 20 prompts" in done.stderr
