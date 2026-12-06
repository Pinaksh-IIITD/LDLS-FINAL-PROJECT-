# Smoke test for rl/job.sh: runs prepass.py and train.py --dry-run through it on CPU, with every cache in a temporary folder.
import os
import subprocess

from rl.tests.conftest import ROOT, validate


def run_job(tmp_path, *args):
    env = dict(os.environ, GROUP_DIR=str(tmp_path / "group"), MASTER_DIR=str(tmp_path / "none"))
    result = subprocess.run(["bash", "rl/job.sh", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_job_runs_prepass_and_train_with_caches_in_the_group_folder(data, tmp_path):
    rollouts = str(data["rollouts"])
    out = run_job(tmp_path, "rl/prepass.py", "--rollouts", rollouts, "--dry-run")
    assert "job local" in out and "done at" in out
    prepass = data["rollouts"].parent / "prepass-base.jsonl"
    print(validate(prepass, "--rollouts", rollouts, "--root", data["root"]))
    adapter = data["root"] / "adapters" / "b2-r1"
    run_job(tmp_path, "rl/train.py", "--loss", "b2", "--round", "1", "--dry-run", "--out", str(adapter),
            "--rollouts", rollouts, "--prepass", str(prepass))
    print(validate(adapter, "--root", data["root"]))
    assert (tmp_path / "group" / "cache" / "triton").is_dir() and (tmp_path / "group" / "tmp").is_dir()
