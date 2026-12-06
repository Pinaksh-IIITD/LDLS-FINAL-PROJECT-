# Test inputs: the synthetic fixture scored with its expected rewards, and an I4 pairs file built from it.
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "synthetic_rollouts.jsonl"


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return path


def scored_rows():
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        r["rewards"] = r.pop("_expected_rewards")
    return rows


def pair_rows(rows):
    out = []
    for r in rows:
        good = [i for i, x in enumerate(r["rewards"]) if x == 1]
        bad = [i for i, x in enumerate(r["rewards"]) if x == 0]
        for c, j in zip(good, bad):
            out.append({"task_id": r["task_id"], "prompt": [{"role": "user", "content": "q"}],
                        "chosen": [{"role": "assistant", "content": r["completions"][c]}],
                        "rejected": [{"role": "assistant", "content": r["completions"][j]}],
                        "chosen_idx": c, "rejected_idx": j})
    return out


def validate(*args):
    result = subprocess.run([sys.executable, str(ROOT / "tools" / "validate.py"), *map(str, args)],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture
def data(tmp_path):
    rows = scored_rows()
    rollouts = write_rows(tmp_path / "data" / "r0" / "rollouts.jsonl", rows)
    pairs = write_rows(tmp_path / "data" / "r0" / "pairs.jsonl", pair_rows(rows))
    return {"root": tmp_path, "rows": rows, "rollouts": rollouts, "pairs": pairs}
