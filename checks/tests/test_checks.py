# Smoke tests of the checks: I1 on every prompt, and C1 on the fixture (on the laptop that sampled it); both must repeat the saved results.
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "llama-3.2-1b-instruct-Q4_K_M.gguf"
FIXTURE = ROOT / "fixtures" / "rollouts_small.jsonl"

pytestmark = pytest.mark.skipif(not ((ROOT / "build" / "bin" / "sampler").exists() and MODEL.exists()),
                                reason="needs scripts/build_llamacpp.sh and the GGUF in models/")


def test_i1_every_prompt_gives_the_hf_ids(tmp_path):
    out = tmp_path / "result.json"
    done = subprocess.run([sys.executable, "checks/i1_template/check_i1.py", str(MODEL), str(out)],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(out.read_text())
    assert result["prompts"] == result["identical"] == 252 and result["different"] == []
    assert result == json.loads((ROOT / "checks" / "i1_template" / "result.json").read_text())


def test_c1_on_the_fixture(tmp_path):
    host = json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])["sampler"]["host"]
    if host != socket.gethostname():
        pytest.skip(f"C1 runs on the laptop that sampled the fixture ({host})")
    done = subprocess.run(["checks/c1_rescore/run_c1.sh", str(FIXTURE), "fixture"], cwd=ROOT,
                          env=dict(os.environ, C1_DIR=str(tmp_path)), capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    for name in ["fixture.json", "fixture-full-layout.json"]:
        assert json.loads((tmp_path / name).read_text()) == json.loads((ROOT / "results" / "c1" / name).read_text())
    same = json.loads((tmp_path / "fixture.json").read_text())
    assert same["pass_1e-3"] and same["completions"] >= 20
