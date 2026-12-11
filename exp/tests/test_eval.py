# exp/eval.py on made-up scored held-out rollouts for the seven models and the bonus model; tools/validate.py recomputes the tables.
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "env" / "lab" / "data" / "tasks.jsonl"
MODELS = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]
BONUS = "dpo-r3"


def run(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)


def make_eval(root, skip_task=False, models=MODELS):
    ids = [t["task_id"] for t in map(json.loads, TASKS.read_text().splitlines()) if t["split"] == "heldout"]
    rng = random.Random(0)
    for model in models:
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


def test_bonus_has_its_own_file(tmp_path):
    make_eval(tmp_path, models=MODELS + [BONUS])
    done = run("exp/eval.py", "--root", tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    out = tmp_path / "results" / "eval"
    summary = (out / "summary.csv").read_text()
    assert [r.split(",")[0] for r in summary.splitlines()[1:]] == MODELS
    assert not (out / "bonus.csv").exists() and not (out / f"{BONUS}.jsonl").exists()
    done = run("exp/eval.py", "--bonus", "--root", tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    rows = (out / "bonus.csv").read_text().splitlines()
    assert rows[0] == "model,pass@1,pass@8" and [r.split(",")[0] for r in rows[1:]] == [BONUS]
    assert (out / "summary.csv").read_text() == summary
    assert len(list(out.glob("*.jsonl"))) == 8
    files = sorted(out.glob("*.jsonl")) + [out / "summary.csv", out / "bonus.csv"]
    check = run("tools/validate.py", *files, "--root", tmp_path)
    assert check.returncode == 0, check.stdout


def test_bonus_needs_its_own_data(tmp_path):
    make_eval(tmp_path)
    done = run("exp/eval.py", "--bonus", "--root", tmp_path)
    assert done.returncode == 1 and f"{BONUS}:" in done.stdout and "not found" in done.stdout
    assert not (tmp_path / "results").exists()


def test_summary_still_refuses_the_bonus_row(tmp_path):
    make_eval(tmp_path, models=MODELS + [BONUS])
    assert run("exp/eval.py", "--root", tmp_path).returncode == 0
    assert run("exp/eval.py", "--bonus", "--root", tmp_path).returncode == 0
    summary = tmp_path / "results" / "eval" / "summary.csv"
    summary.write_text(summary.read_text() + (tmp_path / "results" / "eval" / "bonus.csv").read_text().splitlines()[1] + "\n")
    check = run("tools/validate.py", summary, "--root", tmp_path)
    assert check.returncode == 1 and "models must be exactly" in check.stdout


def test_bonus_table_must_match_its_rollouts(tmp_path):
    make_eval(tmp_path, models=MODELS + [BONUS])
    assert run("exp/eval.py", "--bonus", "--root", tmp_path).returncode == 0
    bonus = tmp_path / "results" / "eval" / "bonus.csv"
    bonus.write_text("model,pass@1,pass@8\n" + f"{BONUS},0.9000,0.9500\n")
    check = run("tools/validate.py", bonus, "--root", tmp_path)
    assert check.returncode == 1 and "the scored rollouts give" in check.stdout
