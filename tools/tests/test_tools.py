# Smoke tests of tools/validate.py (good and broken rollouts) and tools/chain_check.sh (the M1 gate; it needs rl/ from main).
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "rollouts_small.jsonl"


def validate(*args):
    return subprocess.run([sys.executable, "tools/validate.py", *[str(a) for a in args]],
                          cwd=ROOT, capture_output=True, text=True)


def break_row(r, change):
    if change == "positive logprob":
        r["behavior_logprobs"][0][-1] = 0.5
    elif change == "missing logprob":
        r["behavior_logprobs"][0].pop()
    elif change == "short length":
        r["finish"][r["finish"].index("stop")] = "length"
    elif change == "wrong G":
        r["sampler"]["G"] = 4
    elif change == "top_k":
        r["sampler"]["top_k"] = 40
    elif change == "base labelled b2-r1":
        r["sampler"]["adapter"] = "b2-r1"
    elif change == "a2 outside a1+a2":
        r["sampler"]["a2"] = "on"


def test_fixtures_pass():
    done = validate(ROOT / "fixtures" / "synthetic_rollouts.jsonl")
    assert done.returncode == 0, done.stdout + done.stderr
    done = validate(FIXTURE, "--lock", "models/models.lock", "--split", "train", "--shard", "1/71")
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("change, message", [("positive logprob", "positive logprob"),
                                             ("missing logprob", "logprobs"),
                                             ("short length", "finish is 'length'"),
                                             ("wrong G", "sampler.G"),
                                             ("top_k", "sampler.top_k"),
                                             ("base labelled b2-r1", "the base model labelled as an adapter"),
                                             ("a2 outside a1+a2", "sampler.a2")])
def test_broken_rows_fail(tmp_path, change, message):
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    break_row(rows[0], change)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    done = validate(bad)
    assert done.returncode != 0 and message in done.stdout + done.stderr


def test_mixed_prompt_variants_fail(tmp_path):
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r["sampler"]["prompt_variant"] = "fewshot"
    other = tmp_path / "fewshot.jsonl"
    other.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert validate(other).returncode == 0
    done = validate(FIXTURE, other)
    assert done.returncode != 0 and "one prompt_variant" in done.stdout


def test_mixed_modes_fail(tmp_path):
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        r["sampler"]["mode"], r["sampler"]["a2"] = "a1+a2", "on"
    other = tmp_path / "a2.jsonl"
    other.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert validate(other).returncode == 0
    done = validate(FIXTURE, other)
    assert done.returncode != 0 and "one mode" in done.stdout


def test_timing_modes_are_refused_under_data(tmp_path):
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    for mode, a2 in (("a1+a2", "grammar:sql-block.gbnf:000000000000"), ("naive", None)):
        for r in rows:
            r["sampler"]["mode"], r["sampler"]["a2"] = mode, a2
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (tmp_path / "timing").mkdir(exist_ok=True)
        (tmp_path / "data" / "r9").mkdir(parents=True, exist_ok=True)
        (tmp_path / "timing" / "rollouts.jsonl").write_text(text, encoding="utf-8")
        (tmp_path / "data" / "r9" / "rollouts.jsonl").write_text(text, encoding="utf-8")
        assert validate(tmp_path / "timing" / "rollouts.jsonl").returncode == 0
        done = validate(tmp_path / "data" / "r9" / "rollouts.jsonl")
        assert done.returncode != 0 and "not kept under data/" in done.stdout, mode


def test_policy():
    assert validate(FIXTURE, "--policy", "base").returncode == 0
    done = validate(FIXTURE, "--policy", "b2-r1")
    assert done.returncode != 0 and "--policy is b2-r1" in done.stdout


def test_all_fixtures_together_pass():
    assert validate(*sorted((ROOT / "fixtures").glob("*.jsonl"))).returncode == 0


def test_wrong_shard_fails():
    assert validate(FIXTURE, "--split", "train", "--shard", "2/71").returncode != 0


@pytest.mark.skipif(not (ROOT / "rl" / "train.py").exists(), reason="needs rl/ (on main after the M1 merges)")
def test_chain_check():
    done = subprocess.run(["tools/chain_check.sh"], cwd=ROOT, env=dict(os.environ, PY=sys.executable),
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
