# Tests of sampler/keep_rows.py on the fixture: one task of the list is replaced by a new task ID.
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "rollouts_small.jsonl"
SCRIPT = ROOT / "sampler" / "keep_rows.py"


def keep(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def make_case(tmp_path):
    lines = {json.loads(line)["task_id"]: line + "\n" for line in FIXTURE.read_text().splitlines()}
    prompts = [json.loads(line) for line in (ROOT / "sampler" / "prompts.jsonl").read_text().splitlines()]
    train = [p for p in prompts if p["split"] == "train" and p["task_id"] in lines]
    new = dict(train[0], task_id=train[0]["task_id"] + "-N")
    fake = tmp_path / "prompts.jsonl"
    fake.write_text("".join(json.dumps(p) + "\n" for p in [new] + train[1:]))
    return lines, train, new, fake


def test_kept_rows_are_the_old_lines_and_only_the_new_task_is_left(tmp_path):
    lines, train, new, fake = make_case(tmp_path)
    kept = tmp_path / "kept.jsonl"
    done = keep("--expect", new["task_id"], "--prompts", fake, "--out", kept, FIXTURE)
    assert done.returncode == 0, done.stderr
    assert "kept: 2  new: 1  dropped: 1  train tasks: 3" in done.stdout
    assert kept.read_text() == "".join(lines[p["task_id"]] for p in train[1:])

    row = json.loads(lines[train[0]["task_id"]])
    full = tmp_path / "full.jsonl"
    full.write_text(kept.read_text() + json.dumps(dict(row, task_id=new["task_id"])) + "\n")
    picked = tmp_path / "new.jsonl"
    done = keep("--expect", new["task_id"], "--new", "--prompts", fake, "--out", picked, full, FIXTURE)
    assert done.returncode == 0, done.stderr
    assert [json.loads(line)["task_id"] for line in picked.read_text().splitlines()] == [new["task_id"]]


def test_a_changed_prompt_stops_it_and_writes_nothing(tmp_path):
    lines, train, new, fake = make_case(tmp_path)
    prompts = [json.loads(line) for line in fake.read_text().splitlines()]
    prompts[1]["hf_ids"] = prompts[1]["hf_ids"][:-1]
    fake.write_text("".join(json.dumps(p) + "\n" for p in prompts))
    kept = tmp_path / "kept.jsonl"
    done = keep("--expect", new["task_id"], "--prompts", fake, "--out", kept, FIXTURE)
    assert done.returncode != 0 and "prompt_ids differ" in done.stderr
    assert not kept.exists()


def test_new_stops_when_a_new_task_is_not_sampled(tmp_path):
    lines, train, new, fake = make_case(tmp_path)
    done = keep("--expect", new["task_id"], "--new", "--prompts", fake, "--out", tmp_path / "new.jsonl", FIXTURE, FIXTURE)
    assert done.returncode != 0



def test_a_missing_or_relabelled_old_row_is_refused_and_writes_nothing(tmp_path):
    lines, train, new, fake = make_case(tmp_path)
    part = tmp_path / "part.jsonl"
    part.write_text(lines[train[1]["task_id"]])
    wrong = tmp_path / "wrong.jsonl"
    wrong.write_text("".join(lines[p["task_id"]] for p in train[:2]) +
                     json.dumps(dict(json.loads(lines[train[2]["task_id"]]), task_id=new["task_id"])) + "\n")
    kept = tmp_path / "kept.jsonl"
    for old in [part, wrong]:
        done = keep("--expect", new["task_id"], "--prompts", fake, "--out", kept, old)
        assert done.returncode != 0 and "differ from --expect" in done.stderr
        done = keep("--expect", new["task_id"], "--new", "--prompts", fake, "--out", kept, FIXTURE, old)
        assert done.returncode != 0 and "differ from --expect" in done.stderr
    assert not kept.exists()
    done = keep("--expect", train[1]["task_id"], "--prompts", fake, "--out", kept, FIXTURE)
    assert done.returncode != 0 and "differ from --expect" in done.stderr and not kept.exists()
