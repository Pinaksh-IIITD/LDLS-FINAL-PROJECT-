import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "checks" / "replay" / "replay_eval.py"


def run(out, *extra):
    cmd = [sys.executable, str(SCRIPT), "--root", str(ROOT), "--policies", "base", "--limit", "2", "--no-decode",
           "--out", str(out), *extra]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def test_replay_passes_on_stored_rows(tmp_path):
    out = tmp_path / "eval.json"
    r = run(out)
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.loads(out.read_text())
    assert d["pass"] and d["policies"]["base"]["completions"] == 32
    assert d["policies"]["base"]["rescore_mismatches"] == 0


def test_replay_fails_on_a_changed_reward(tmp_path):
    lines = (ROOT / "data" / "eval" / "base" / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()[:2]
    row = json.loads(lines[0])
    row["rewards"][0] = 1 - row["rewards"][0]
    fake = tmp_path / "eval" / "base"
    fake.mkdir(parents=True)
    (fake / "rollouts.jsonl").write_text(json.dumps(row) + "\n" + lines[1] + "\n", encoding="utf-8")
    out = tmp_path / "eval.json"
    r = run(out, "--eval-dir", str(tmp_path / "eval"))
    assert r.returncode == 1
    assert not json.loads(out.read_text())["pass"]
    shutil.rmtree(fake)


def fake_eval(tmp_path, change=None):
    lines = (ROOT / "data" / "eval" / "base" / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()[:2]
    row = json.loads(lines[0])
    if change:
        change(row)
    fake = tmp_path / "eval" / "base"
    fake.mkdir(parents=True)
    (fake / "rollouts.jsonl").write_text(json.dumps(row) + "\n" + lines[1] + "\n", encoding="utf-8")
    return tmp_path / "eval"


def test_replay_fails_on_a_stop_completion_over_the_cap(tmp_path):
    def long(row):
        row["token_ids"][0] = [1] * 384 + [128009]
        row["behavior_logprobs"][0] = [-0.1] * 385
        row["finish"][0] = "stop"
    out = tmp_path / "eval.json"
    r = run(out, "--eval-dir", str(fake_eval(tmp_path, long)))
    assert r.returncode == 1
    assert any("more than the cap" in f for f in json.loads(out.read_text())["failures"])


def test_full_replay_fails_when_a_locked_policy_is_missing(tmp_path):
    out = tmp_path / "eval.json"
    cmd = [sys.executable, str(SCRIPT), "--root", str(ROOT), "--eval-dir", str(fake_eval(tmp_path)), "--limit", "2",
           "--no-decode", "--out", str(out)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 1
    assert any("in models/models.lock but no" in f for f in json.loads(out.read_text())["failures"])
