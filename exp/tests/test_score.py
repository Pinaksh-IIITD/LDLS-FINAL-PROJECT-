# exp/score.py on the synthetic fixture: rewards, the part checks, and the validator on its output.
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "synthetic_rollouts.jsonl"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)


def rows_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_rewards_match_fixture(tmp_path):
    out = tmp_path / "rollouts.jsonl"
    done = run("exp/score.py", FIXTURE, "--out", out)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "WARNING: no --split" in done.stdout
    for r in rows_of(out):
        assert r["rewards"] == r["_expected_rewards"], r["task_id"]
    check = run("tools/validate.py", out)
    assert check.returncode == 0, check.stdout


def test_parts_are_joined_in_task_order(tmp_path):
    rows = rows_of(FIXTURE)
    write(tmp_path / "a.jsonl", rows[2:])
    write(tmp_path / "b.jsonl", rows[:2])
    out = tmp_path / "rollouts.jsonl"
    done = run("exp/score.py", tmp_path / "a.jsonl", tmp_path / "b.jsonl", "--out", out)
    assert done.returncode == 0, done.stdout
    assert [r["task_id"] for r in rows_of(out)] == [r["task_id"] for r in rows]


def test_rejects_duplicates_mixed_samplers_and_wrong_g(tmp_path):
    rows = rows_of(FIXTURE)
    write(tmp_path / "a.jsonl", rows)
    bad = [dict(rows[0]), dict(rows[1]), dict(rows[2])]
    bad[1]["sampler"] = dict(rows[1]["sampler"], top_k=40)
    bad[2]["completions"] = rows[2]["completions"][:7]
    write(tmp_path / "b.jsonl", bad[1:])
    write(tmp_path / "c.jsonl", bad[:1])
    out = tmp_path / "rollouts.jsonl"
    done = run("exp/score.py", tmp_path / "b.jsonl", tmp_path / "c.jsonl", tmp_path / "a.jsonl", "--out", out)
    assert done.returncode == 1
    assert "top_k" in done.stdout and "7 completions" in done.stdout and "already in" in done.stdout
    assert not out.exists()


def test_rejects_parts_from_another_mode_or_a2(tmp_path):
    rows = rows_of(FIXTURE)
    out = tmp_path / "rollouts.jsonl"
    for key, value in (("mode", "naive"), ("a2", {"draft": 4})):
        write(tmp_path / "a.jsonl", rows[:2])
        write(tmp_path / "b.jsonl", [dict(rows[2], sampler=dict(rows[2]["sampler"], **{key: value}))])
        done = run("exp/score.py", tmp_path / "a.jsonl", tmp_path / "b.jsonl", "--out", out)
        assert done.returncode == 1, key
        assert "sampler differs" in done.stdout and repr(key) in done.stdout, done.stdout
        assert not out.exists()

def test_split_and_shard_must_match(tmp_path):
    out = tmp_path / "rollouts.jsonl"
    done = run("exp/score.py", FIXTURE, "--out", out, "--split", "train", "--shard", "1/71")
    assert done.returncode == 1
    assert "tasks missing" in done.stdout and "do not belong" in done.stdout
    rows = rows_of(FIXTURE)
    for r, tid in zip(rows, ["T01-01", "T09-02", "T18-03"]):
        r["task_id"] = tid
    write(tmp_path / "shard.jsonl", rows)
    done = run("exp/score.py", tmp_path / "shard.jsonl", "--out", out, "--split", "train", "--shard", "1/71")
    assert done.returncode == 0, done.stdout
    assert "WARNING" not in done.stdout
    check = run("tools/validate.py", out, "--split", "train", "--shard", "1/71")
    assert check.returncode == 0, check.stdout
