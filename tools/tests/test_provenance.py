import hashlib
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "provenance.py"


def made_up_repo(root):
    sampler = {"model_sha256": "a" * 64, "hf_repo": "m", "hf_revision": "r" * 40, "llama_cpp": "b1", "temperature": 1.0,
               "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "max_tokens": 384, "git_commit": "c" * 40,
               "host": "h", "adapter_sha256": "g" * 64}
    (root / "data" / "r0").mkdir(parents=True)
    rollouts = root / "data" / "r0" / "rollouts.jsonl"
    rollouts.write_text(json.dumps({"sampler": sampler, "rewards": [1, 0]}) + "\n")
    (root / "models").mkdir()
    (root / "models" / "models.lock").write_text(f"{'a' * 64}  models/llama-3.2-1b-instruct-Q4_K_M.gguf\n"
                                                 f"{'g' * 64}  adapters/x-r1.gguf\n")
    (root / "gpu_budget.csv").write_text("date,purpose,minutes,outcome,gpu_type,job_id\n"
                                         "2026-12-07,x-r1: made-up run,1,completed,A100,42\n")
    (root / "adapters" / "x-r1").mkdir(parents=True)
    meta = {"round": 1, "loss": "dpo", "hyperparameters": {"steps": 2, "seed": 0}, "git_commit": "d" * 40,
            "weights_sha256": "w" * 64,
            "data": [{"path": "data/r0/rollouts.jsonl", "sha256": hashlib.sha256(rollouts.read_bytes()).hexdigest()}]}
    (root / "adapters" / "x-r1" / "meta.json").write_text(json.dumps(meta))
    (root / "data" / "eval" / "x-r1").mkdir(parents=True)
    (root / "data" / "eval" / "x-r1" / "rollouts.jsonl").write_text(json.dumps({"sampler": sampler, "rewards": [1] * 16}) + "\n")
    (root / "data" / "eval" / "base").mkdir(parents=True)
    base = dict(sampler, adapter_sha256=None)
    (root / "data" / "eval" / "base" / "rollouts.jsonl").write_text(json.dumps({"sampler": base, "rewards": [0] * 16}) + "\n")
    (root / "results" / "eval").mkdir(parents=True)
    return meta


def run(root):
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)], capture_output=True, text=True)


def test_provenance_lists_the_run(tmp_path):
    made_up_repo(tmp_path)
    p = run(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    text = (tmp_path / "results" / "eval" / "provenance.md").read_text()
    assert "| x-r1 | 1 | dpo | base |" in text and "| 42 |" in text and "| 1.0000 | 1.0000 |" in text


def test_provenance_fails_on_a_changed_data_file(tmp_path):
    made_up_repo(tmp_path)
    path = tmp_path / "data" / "r0" / "rollouts.jsonl"
    path.write_text(path.read_text() + "{}\n")
    p = run(tmp_path)
    assert p.returncode == 1 and "differs from the hash in meta.json" in p.stdout


def test_provenance_fails_on_a_changed_gguf(tmp_path):
    made_up_repo(tmp_path)
    (tmp_path / "adapters" / "x-r1.gguf").write_bytes(b"not the locked file")
    p = run(tmp_path)
    assert p.returncode == 1 and "adapters/x-r1.gguf differs from its hash" in p.stdout


def test_provenance_fails_when_an_evaluation_is_missing(tmp_path):
    made_up_repo(tmp_path)
    (tmp_path / "data" / "eval" / "x-r1" / "rollouts.jsonl").unlink()
    p = run(tmp_path)
    assert p.returncode == 1 and "x-r1: no held-out evaluation" in p.stdout
