# exp/eval.py on made-up scored held-out rollouts for the seven models; tools/validate.py recomputes the table.
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "env" / "lab" / "data" / "tasks.jsonl"
MODELS = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)


def make_eval(root, skip_task=False):
    ids = [t["task_id"] for t in map(json.loads, TASKS.read_text().splitlines()) if t["split"] == "heldout"]
    rng = random.Random(0)
    for model in MODELS:
        folder = root / "data" / "eval" / model
        folder.mkdir(parents=True)
        rows = [{"task_id": t, "rewards": [float(rng.random() < 0.3) for _ in range(16)],
                 "sampler": {"adapter": None if model == "base" else model}} for t in ids]
        if skip_task and model == "b2-r2":
            rows = rows[1:]
        (folder / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_summary_passes_validator(tmp_path):
    make_eval(tmp_path)
    done = run("exp/eval.py", "--root", tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    files = sorted((tmp_path / "results" / "eval").glob("*.jsonl"))
    assert len(files) == 7
    check = run("tools/validate.py", *files, tmp_path / "results" / "eval" / "summary.csv", "--root", tmp_path)
    assert check.returncode == 0, check.stdout
    rows = (tmp_path / "results" / "eval" / "summary.csv").read_text().splitlines()
    assert [r.split(",")[0] for r in rows[1:]] == MODELS
    assert all(len(v.split(".")[1]) >= 3 for r in rows[1:] for v in r.split(",")[1:])


def test_refuses_missing_task(tmp_path):
    make_eval(tmp_path, skip_task=True)
    done = run("exp/eval.py", "--root", tmp_path)
    assert done.returncode == 1 and "b2-r2: has 39 of the 40" in done.stdout
    assert not (tmp_path / "results").exists()
