# Smoke test for rl/prepass.py --dry-run on the synthetic fixture with the tiny random Llama.
import json

import pytest

from rl import prepass
from rl.tests.conftest import validate, write_rows


def test_prepass_dry_run_writes_valid_aligned_file(data):
    out = prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run"])
    assert out == data["rollouts"].parent / "prepass-base.jsonl"
    print(validate(out, "--rollouts", data["rollouts"], "--root", data["root"]))
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in rows] == [r["task_id"] for r in data["rows"]]
    for r, src in zip(rows, data["rows"]):
        assert [len(x) for x in r["old_logprobs"]] == [len(x) for x in src["token_ids"]]
        assert r["old_logprobs"] == r["ref_logprobs"]
        assert all(v < 0 for x in r["old_logprobs"] for v in x)
        assert r["meta"]["policy"] == "base" and r["meta"]["weights_sha256"] is None
        assert r["meta"]["dtype"] == "bfloat16" and r["meta"]["job_id"] == "dry-run"


def test_prepass_is_deterministic(data, tmp_path):
    a = prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run", "--out", str(tmp_path / "a.jsonl")])
    b = prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run", "--out", str(tmp_path / "b.jsonl")])
    assert a.read_bytes() == b.read_bytes()


def test_round_two_prepass_and_training_on_fresh_and_stale_data(data):
    from rl import train
    base_pp = prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run"])
    adapter = train.main(["--loss", "b2", "--round", "1", "--dry-run", "--out", str(data["root"] / "adapters" / "b2-r1"),
                          "--rollouts", str(data["rollouts"]), "--prepass", str(base_pp)])
    out = prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run", "--policy", "b2-r1", "--adapter", str(adapter)])
    print(validate(out, "--rollouts", data["rollouts"], "--root", data["root"]))
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    base_rows = [json.loads(line) for line in base_pp.read_text(encoding="utf-8").splitlines()]
    assert all(r["ref_logprobs"] == b["old_logprobs"] for r, b in zip(rows, base_rows))
    assert any(r["old_logprobs"] != r["ref_logprobs"] for r in rows)
    assert rows[0]["meta"]["policy"] == "b2-r1" and rows[0]["meta"]["weights_sha256"]
    stale = write_rows(data["root"] / "data" / "r0s" / "rollouts.jsonl", data["rows"][::-1])
    stale_pp = prepass.main(["--rollouts", str(stale), "--dry-run", "--policy", "b2-r1", "--adapter", str(adapter)])
    r2 = train.main(["--loss", "b2", "--round", "2", "--dry-run", "--out", str(data["root"] / "adapters" / "b2-r2"),
                     "--init-adapter", str(adapter),
                     "--rollouts", str(data["rollouts"]), str(stale), "--prepass", str(out), str(stale_pp)])
    print(validate(r2, "--root", data["root"]))
    assert json.loads((r2 / "meta.json").read_text())["used"] == {"groups": 4, "completions": 32}


def test_base_policy_with_an_adapter_is_an_error(data):
    from rl import train
    base_pp = prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run"])
    adapter = train.main(["--loss", "b2", "--round", "1", "--dry-run", "--out", str(data["root"] / "adapters" / "b2-r1"),
                          "--rollouts", str(data["rollouts"]), "--prepass", str(base_pp)])
    with pytest.raises(SystemExit):
        prepass.main(["--rollouts", str(data["rollouts"]), "--dry-run", "--adapter", str(adapter)])
