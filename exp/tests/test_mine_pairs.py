# exp/mine_pairs.py on the scored synthetic fixture: pairs, indices, length matching and the validator.
import json
import subprocess
import sys
from pathlib import Path

from mine_pairs import first_index

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "synthetic_rollouts.jsonl"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)


def test_first_index_keeps_first_of_repeated_texts():
    row = {"completions": ["a", "b", "a", "c", "b"], "rewards": [0.0, 1.0, 0.0, 0.0, 0.0]}
    assert first_index(row, 0) == {"a": 0, "c": 3, "b": 4}
    assert first_index(row, 1) == {"b": 1}


def test_fixture_gives_no_pair_like_the_lab(tmp_path):
    scored, pairs = tmp_path / "rollouts.jsonl", tmp_path / "pairs.jsonl"
    assert run("exp/score.py", FIXTURE, "--out", scored).returncode == 0
    done = run("exp/mine_pairs.py", scored, "--out", pairs)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "pairs written: 0" in done.stdout and "dropped for length mismatch: 3" in done.stdout


def test_pairs_on_length_matched_rows(tmp_path):
    rows = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
    wrong = "```sql\nSELECT name FROM students WHERE program = 'MTech' AND batch_year = 2023\n```"
    rows[0]["completions"][4:] = [wrong, wrong, "Here:\n" + wrong, wrong + "\nDone."]
    raw, scored, pairs = tmp_path / "raw.jsonl", tmp_path / "rollouts.jsonl", tmp_path / "pairs.jsonl"
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert run("exp/score.py", raw, "--out", scored).returncode == 0
    done = run("exp/mine_pairs.py", scored, "--out", pairs)
    assert done.returncode == 0, done.stdout + done.stderr
    scored_rows = {r["task_id"]: r for r in map(json.loads, scored.read_text().splitlines())}
    got = [json.loads(line) for line in pairs.read_text().splitlines()]
    assert [p["task_id"] for p in got] == ["T01-01", "T01-01"]
    assert got[0]["rejected_idx"] != got[1]["rejected_idx"]
    for p in got:
        r = scored_rows[p["task_id"]]
        assert r["rewards"][p["chosen_idx"]] == 1 and r["rewards"][p["rejected_idx"]] == 0
        assert r["completions"].index(p["rejected"][0]["content"]) == p["rejected_idx"]
        a, b = len(p["chosen"][0]["content"]), len(p["rejected"][0]["content"])
        assert max(a, b) <= 1.5 * max(1, min(a, b))
    check = run("tools/validate.py", pairs, "--rollouts", scored)
    assert check.returncode == 0, check.stdout


def test_refuses_unscored_rollouts(tmp_path):
    done = run("exp/mine_pairs.py", FIXTURE, "--out", tmp_path / "pairs.jsonl")
    assert done.returncode == 1 and "not scored" in done.stderr
