# exp/calibrate.sh on the synthetic fixture: the k histogram must agree with the fixture's expected rewards.
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "synthetic_rollouts.jsonl"


def test_calibrate_on_fixture(tmp_path):
    env = {"PYTHON": sys.executable, "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(["sh", "exp/calibrate.sh", str(FIXTURE), str(tmp_path)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    for name in ["report.txt", "passrate_train.csv", "passrate_hist_train.csv", "keep_train.jsonl"]:
        assert (tmp_path / name).exists(), name
    expected = {}
    for line in FIXTURE.read_text().splitlines():
        r = json.loads(line)
        expected[r["task_id"]] = int(sum(r["_expected_rewards"]))
    with open(tmp_path / "passrate_train.csv") as f:
        got = {r["task_id"]: int(r["k"]) for r in csv.DictReader(f)}
    assert got == expected
    keep = [json.loads(line)["task_id"] for line in (tmp_path / "keep_train.jsonl").read_text().splitlines()]
    assert keep == [t for t, k in expected.items() if 0 < k < 8]


def test_calibrate_refuses_a_task_missing_from_the_task_list(tmp_path):
    rows = FIXTURE.read_text().splitlines()
    bad = tmp_path / "rollouts.jsonl"
    bad.write_text("\n".join(rows + [json.dumps(dict(json.loads(rows[0]), task_id="T99-99"))]) + "\n")
    env = {"PYTHON": sys.executable, "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(["sh", "exp/calibrate.sh", str(bad), str(tmp_path / "out")], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode != 0 and "T99-99" in done.stderr
    assert not (tmp_path / "out" / "report.txt").exists()
