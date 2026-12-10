# Smoke tests for rl/train.py --dry-run: all three losses, --max-steps, resume, and the errors when there is no data.
import csv
import json

import pytest

from rl import prepass, train
from rl.tests.conftest import validate, write_rows


@pytest.fixture
def prepared(data):
    data["prepass"] = prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run"])
    return data


def run(data, loss, name, *extra):
    args = ["--loss", loss, "--out", str(data["root"] / "adapters" / name), "--round", "1", "--dry-run",
            "--rollouts", str(data["rollouts"]), "--prepass", str(data["prepass"]), *extra]
    if loss == "dpo":
        args += ["--pairs", str(data["pairs"])]
    return train.main(args)


def log_rows(out):
    with open(out / "train_log.csv", newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


@pytest.mark.parametrize("loss,name,cols", [("dpo", "dpo-r1", train.DPO_COLS), ("b2", "b2-r1", train.B2_COLS),
                                            ("naive_b2", "naive-r1", train.B2_COLS)])
def test_dry_run_trains_and_validates(prepared, loss, name, cols):
    out = run(prepared, loss, name)
    print(validate(out, "--root", prepared["root"]))
    rows = log_rows(out)
    assert rows[0] == cols and [r[0] for r in rows[1:]] == ["1", "2"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["loss"] == loss and meta["hyperparameters"]["steps"] == 2
    assert meta["hyperparameters"]["C"] == (2.0 if loss == "b2" else None)
    assert meta["hyperparameters"]["lora_dropout"] == 0.0
    assert (out / "adapter_config.json").exists() and (out / "adapter_model.safetensors").exists()
    assert not (out / "README.md").exists()
    if loss == "dpo":
        assert meta["used"]["pairs"] > 0 and abs(float(rows[1][1]) - 0.693147) < 1e-3
    else:
        assert meta["used"] == {"groups": 2, "completions": 16}
        assert float(rows[1][5]) > 0


def test_b2_first_step_ratio_is_one(prepared, capsys):
    run(prepared, "b2", "b2-r1", "--max-steps", "1")
    assert "clip_frac=0 " in capsys.readouterr().out


def test_max_steps_cycles_the_data(prepared):
    out = run(prepared, "b2", "b2-r2-fresh", "--max-steps", "5", "--batch", "1")
    assert log_rows(out)[-1][0] == "5"


def test_resume_continues_from_checkpoint(prepared):
    out = run(prepared, "b2", "b2-resume", "--max-steps", "2", "--save-every", "1")
    first = log_rows(out)
    out = run(prepared, "b2", "b2-resume", "--max-steps", "4", "--resume")
    rows = log_rows(out)
    assert rows[:3] == first and [r[0] for r in rows[1:]] == ["1", "2", "3", "4"]


def test_round_two_continues_from_an_adapter(prepared):
    first = run(prepared, "b2", "b2-r1")
    out = run(prepared, "b2", "b2-r2", "--init-adapter", str(first))
    assert json.loads((out / "meta.json").read_text())["hyperparameters"]["init_adapter"] == str(first)


def test_no_mixed_group_is_an_error(prepared):
    rows = [r for r in prepared["rows"] if r["task_id"] == "T12-01"]
    write_rows(prepared["rollouts"], rows)
    prepared["prepass"] = prepass.main(["--rollouts", str(prepared["rollouts"]), "--dry-run"])
    with pytest.raises(SystemExit, match="nothing to learn from"):
        run(prepared, "b2", "b2-empty")


def test_no_pair_is_an_error(prepared):
    write_rows(prepared["pairs"], [])
    with pytest.raises(SystemExit, match="nothing to learn from"):
        run(prepared, "dpo", "dpo-empty")


def test_prepass_from_another_rollout_file_is_an_error(prepared):
    write_rows(prepared["rollouts"], prepared["rows"][:2])
    with pytest.raises(SystemExit, match="another rollout file"):
        run(prepared, "b2", "b2-stale")


def test_resume_refuses_a_checkpoint_from_other_inputs(prepared):
    run(prepared, "b2", "b2-bound", "--max-steps", "2", "--save-every", "1")
    write_rows(prepared["rollouts"], prepared["rows"][::-1])
    prepared["prepass"] = prepass.main(["--rollouts", str(prepared["rollouts"]), "--dry-run"])
    with pytest.raises(SystemExit, match="other input files"):
        run(prepared, "b2", "b2-bound", "--max-steps", "4", "--resume")


def test_identical_fresh_and_stale_files_are_an_error(prepared):
    copy = write_rows(prepared["root"] / "data" / "r1" / "rollouts.jsonl", prepared["rows"])
    with pytest.raises(SystemExit, match="identical"):
        train.main(["--loss", "b2", "--round", "2", "--dry-run", "--out", str(prepared["root"] / "adapters" / "b2-r2"),
                    "--rollouts", str(copy), str(prepared["rollouts"]),
                    "--prepass", str(prepared["prepass"]), str(prepared["prepass"])])
