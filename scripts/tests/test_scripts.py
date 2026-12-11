# Smoke tests of the scripts: the llama.cpp build, the adapter conversion (LoRA route, on a random adapter made on CPU, then C5 on two
# prompts, the tensor and merge-loss checks and the shift test) and the timing harness.
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "llama-3.2-1b-instruct-Q4_K_M.gguf"
HF = ROOT / "models" / "hf"
FIXTURE = ROOT / "fixtures" / "rollouts_small.jsonl"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(args, cwd=ROOT, **env):
    return subprocess.run([str(a) for a in args], cwd=cwd, env=dict(os.environ, **env), capture_output=True, text=True)


def test_build_is_at_the_pinned_commit():
    done = run(["scripts/build_llamacpp.sh"])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "llama.cpp b12286 77e2db8cabdb83f8da59d8584a381b2299d8a171" in done.stdout.splitlines()
    for name in ["sampler", "c5_greedy", "llama-quantize", "llama-tokenize"]:
        assert (ROOT / "build" / "bin" / name).exists()


@pytest.mark.skipif(not ((HF / "model.safetensors").exists() and MODEL.exists()),
                    reason="needs models/hf (scripts/make_model.sh) and the GGUF")
def test_lora_route_on_a_random_adapter(tmp_path):
    for name in ["build", "third_party", "tools", "env"]:
        (tmp_path / name).symlink_to(ROOT / name)
    for name in ["scripts", "sampler", "checks"]:
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "hf").symlink_to(HF)
    (tmp_path / "models" / MODEL.name).symlink_to(MODEL)
    lock = tmp_path / "models" / "models.lock"
    shutil.copy(ROOT / "models" / "models.lock", lock)

    done = run([sys.executable, "checks/c5_roundtrip/random_adapter.py", "models/hf", "adapters/test-random"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    done = run(["scripts/convert_adapter.sh", "test-random"], cwd=tmp_path, PY=sys.executable)
    assert done.returncode == 0, done.stdout + done.stderr
    gguf = tmp_path / "adapters" / "test-random.gguf"
    digest = sha256(gguf)
    assert f"{digest}  adapters/test-random.gguf" in lock.read_text().splitlines()
    row = list(csv.DictReader(open(tmp_path / "models" / "conversions.csv")))[-1]
    assert (row["name"], row["route"], row["gguf_sha256"]) == ("test-random", "lora", digest)
    assert row["weights_sha256"] == sha256(tmp_path / "adapters" / "test-random" / "adapter_model.safetensors")
    assert row["config_sha256"] == sha256(tmp_path / "adapters" / "test-random" / "adapter_config.json")

    out = tmp_path / "lora.jsonl"
    done = run(["build/bin/sampler", "--split", "train", "--shard", "1/212", "--n", "8", "--lora", gguf, "--out", out],
               cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    done = run([sys.executable, "tools/validate.py", out, "--lock", lock, "--split", "train", "--shard", "1/212"])
    assert done.returncode == 0, done.stdout + done.stderr
    s = json.loads(out.read_text().splitlines()[0])["sampler"]
    assert (s["adapter"], s["adapter_sha256"]) == ("test-random", digest)
    done = run(["build/bin/sampler", "--rescore", out, "--lora", gguf, "--out", tmp_path / "c1.csv"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1])["pass_1e-3"]

    done = run([sys.executable, "checks/c5_roundtrip/c5.py", "test-random", "--rollouts", FIXTURE, "--n", "2", "--max", "8"],
               cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    result = json.loads((tmp_path / "results" / "c5" / "test-random.merged-bf16.json").read_text())
    assert (result["prompts"], result["gguf_sha256"], result["route"], result["reference"]) == (2, digest, "lora", "merged_bf16")
    assert result["tasks"] == ["T01-01", "T09-02"] and result["top1_agreement"] > 0.5
    assert len((tmp_path / "results" / "c5" / "test-random.merged-bf16.jsonl").read_text().splitlines()) == 2
    done = run([sys.executable, "checks/c5_roundtrip/c5.py", "test-random", "--reference", "float32", "--rollouts", FIXTURE,
                "--n", "2", "--max", "8"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    exact = json.loads((tmp_path / "results" / "c5" / "test-random.float32.json").read_text())
    assert exact["reference"] == "float32" and exact["tasks"] == result["tasks"] and exact["top1_agreement"] > 0.5

    for script in ["gguf_tensors.py", "merge_loss.py"]:
        done = run([sys.executable, f"checks/c5_roundtrip/{script}", "test-random"], cwd=tmp_path)
        assert done.returncode == 0, done.stderr
    tensors = json.loads((tmp_path / "results" / "c5" / "gguf_tensors.json").read_text())["test-random"]
    assert tensors["max_abs_diff"] == 0 and tensors["unmatched_gguf"] == [] and tensors["gguf_tensors"] == 224
    assert tensors["alpha"] == tensors["config_alpha"] and tensors["max_abs_diff_qk_b_without_permutation"] > 0
    loss = json.loads((tmp_path / "results" / "c5" / "merge_loss.json").read_text())["test-random"]
    assert loss["matrices"] == 112 and loss["kept_share"] > 0
    done = run([sys.executable, "third_party/llama.cpp/convert_hf_to_gguf.py", "models/hf", "--outtype", "f16",
                "--outfile", "models/base-f16.gguf"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    done = run([sys.executable, "checks/c5_roundtrip/shift.py", "test-random", "--rollouts", FIXTURE, "--n", "2",
                "--hf", "exact", "--model", f"models/{MODEL.name}", "--model", "models/base-f16.gguf"], cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    shift = json.loads((tmp_path / "results" / "c5" / "shift.json").read_text())
    q4, f16 = shift["gguf"][MODEL.name]["test-random"], shift["gguf"]["base-f16.gguf"]["test-random"]
    assert shift["tasks"] == ["T01-01", "T09-02"] and q4["gguf_sha256"] == digest
    fit = f16["vs_hf"]["exact"]
    assert fit["corr"] > 0.99 and abs(fit["slope"] - 1) < 0.03, fit
    fit = q4["vs_hf"]["exact"]
    assert fit["corr"] > 0.5 and 0.5 < fit["slope"] < 1.5, fit

    c5 = [sys.executable, "checks/c5_roundtrip/c5.py", "test-random", "--rollouts", FIXTURE, "--n", "2", "--max", "8"]
    config = tmp_path / "adapters" / "test-random" / "adapter_config.json"
    weights = tmp_path / "adapters" / "test-random" / "adapter_model.safetensors"
    for path, change in [(config, lambda b: json.dumps(dict(json.loads(b), lora_alpha=2 * json.loads(b)["lora_alpha"])).encode()),
                         (weights, lambda b: b + b" ")]:
        saved = path.read_bytes()
        path.write_bytes(change(saved))
        done = run(c5, cwd=tmp_path)
        assert done.returncode != 0 and "not the latest conversion" in done.stderr, path.name
        path.write_bytes(saved)
    with open(tmp_path / "models" / "conversions.csv", "a") as f:
        f.write(f"test-random,lora,adapters/test-random.gguf,{'0' * 64},{row['weights_sha256']},{row['config_sha256']},2026-12-07\n")
    done = run(c5, cwd=tmp_path)
    assert done.returncode != 0 and "not the latest conversion" in done.stderr


@pytest.mark.skipif(not MODEL.exists(), reason="needs the GGUF")
def test_timing_rerun_needs_a_suffix_and_never_overwrites(tmp_path):
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "timing_rerun.sh", tmp_path / "scripts")
    runs = tmp_path / "results" / "sampler" / "runs"
    runs.mkdir(parents=True)
    (runs / "a1-old.health").write_text("kept\n")
    done = run(["bash", tmp_path / "scripts" / "timing_rerun.sh"], cwd=tmp_path)
    assert done.returncode == 2 and "usage" in done.stdout
    done = run(["bash", tmp_path / "scripts" / "timing_rerun.sh", "old"], cwd=tmp_path)
    assert done.returncode == 2 and "exists" in done.stdout
    assert (runs / "a1-old.health").read_text() == "kept\n"
    assert sorted(p.name for p in runs.iterdir()) == ["a1-old.health"]


def test_timing_harness_writes_one_i7_row_per_mode(tmp_path):
    out = tmp_path / "timing.csv"
    for mode in ["a1", "a1+a2"]:
        done = run(["scripts/timing.sh", mode, "1/212"], TIMING_CSV=str(out), ALLOW_SWAP="1")
        assert done.returncode == 0, done.stderr
    done = run([sys.executable, "tools/validate.py", "--kind", "timing", out])
    assert done.returncode == 0, done.stdout + done.stderr
    rows = list(csv.DictReader(open(out)))
    assert [(r["mode"], r["tasks"], r["rollouts"]) for r in rows] == [("a1", "1", "8"), ("a1+a2", "1", "8")]
    assert all(float(r["peak_rss_mb"]) > 0 for r in rows)
