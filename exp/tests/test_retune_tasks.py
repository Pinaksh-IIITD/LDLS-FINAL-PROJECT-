# Tests of exp/retune_tasks.py: the lab generator plus the retune rebuild the committed task list byte for byte.
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "env" / "lab" / "data" / "tasks.jsonl"


def generate(out):
    spec = importlib.util.spec_from_file_location("make_tasks", ROOT / "env" / "lab" / "data" / "make_tasks.py")
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    lab.OUT = out
    lab.main()


def retune(path):
    return subprocess.run([sys.executable, str(ROOT / "exp" / "retune_tasks.py"), "--tasks", str(path)],
                          capture_output=True, text=True)


def test_generator_and_retune_give_the_committed_list(tmp_path):
    out = tmp_path / "tasks.jsonl"
    generate(out)
    before = out.read_bytes()
    done = retune(out)
    assert done.returncode == 0, done.stderr
    assert out.read_bytes() == TASKS.read_bytes()
    held = [x for x in before.decode().splitlines() if '"split": "heldout"' in x]
    assert held == [x for x in TASKS.read_text().splitlines() if '"split": "heldout"' in x] and len(held) == 40


def test_the_list_keeps_212_train_tasks_and_every_template(tmp_path):
    tasks = [json.loads(x) for x in TASKS.read_text().splitlines()]
    train = [t for t in tasks if t["split"] == "train"]
    assert len(train) == 212 and len({t["task_id"] for t in tasks}) == len(tasks)
    templates = {t["template_id"] for t in train}
    assert templates == {f"T{i:02d}" for i in range(1, 28)} - {"T05", "T10", "T17", "T23"}
    assert sum(t["task_id"] in {"T04-11", "T11-11", "T12-11", "T13-11"} for t in train) == 4
    assert [train[i]["task_id"] for i in (0, 71, 142)] == ["T01-01", "T09-02", "T18-03"]


def test_a_second_retune_is_refused(tmp_path):
    copy = tmp_path / "tasks.jsonl"
    copy.write_bytes(TASKS.read_bytes())
    done = retune(copy)
    assert done.returncode != 0 and "already retuned" in done.stderr
    assert copy.read_bytes() == TASKS.read_bytes()
