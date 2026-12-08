# Smoke tests of build/bin/sampler on train tasks (G = 8): format I2, prompt IDs, exact text, the fixture repeated, C1, --resume, naive mode.
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SAMPLER = ROOT / "build" / "bin" / "sampler"
MODEL = ROOT / "models" / "llama-3.2-1b-instruct-Q4_K_M.gguf"
HF_TOKENIZER = ROOT / "models" / "hf" / "tokenizer.json"
FIXTURE = ROOT / "fixtures" / "rollouts_small.jsonl"

pytestmark = pytest.mark.skipif(not (SAMPLER.exists() and MODEL.exists()),
                                reason="needs scripts/build_llamacpp.sh and the GGUF in models/")


def sample(out, *args):
    return subprocess.run([str(SAMPLER), "--split", "train", "--n", "8", "--out", str(out), *args],
                          cwd=ROOT, capture_output=True, text=True)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def validate(path, shard):
    done = subprocess.run([sys.executable, "tools/validate.py", str(path), "--lock", "models/models.lock",
                           "--split", "train", "--shard", shard], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def rescore(path, out):
    done = subprocess.run([str(SAMPLER), "--rescore", str(path), "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def a1(tmp_path_factory):
    out = tmp_path_factory.mktemp("a1") / "rollouts.jsonl"
    done = sample(out, "--shard", "1/106")
    assert done.returncode == 0, done.stderr
    return out


def test_a1_output_passes_the_validator(a1):
    validate(a1, "1/106")
    got = rows(a1)
    assert len(got) == 2
    assert all(r["sampler"]["mode"] == "a1" and r["sampler"]["G"] == 8 for r in got)


def test_prompt_ids_are_the_hf_ids(a1):
    hf = {p["task_id"]: p["hf_ids"] for p in rows(ROOT / "sampler" / "prompts.jsonl")}
    for r in rows(a1):
        assert r["prompt_ids"] == hf[r["task_id"]]


def test_text_is_the_exact_text_of_the_tokens(a1):
    if not HF_TOKENIZER.exists():
        pytest.skip("needs models/hf/tokenizer.json (scripts/make_model.sh)")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(HF_TOKENIZER))
    for r in rows(a1):
        for ids, text, finish in zip(r["token_ids"], r["completions"], r["finish"]):
            assert tok.decode(ids[:-1] if finish == "stop" else ids, skip_special_tokens=False) == text


def test_first_task_repeats_the_fixture_on_its_laptop(a1):
    fixture = rows(FIXTURE)
    if fixture[0]["sampler"]["host"] != socket.gethostname():
        pytest.skip("the fixture repeats exactly only on the laptop that sampled it")
    got = rows(a1)[0]
    for r in (got, fixture[0]):
        r["sampler"].pop("git_commit")
    assert got == fixture[0]


def test_c1_rescore_gives_the_stored_logprobs(a1, tmp_path):
    summary = rescore(a1, tmp_path / "c1.csv")
    assert summary["completions"] == 16 and summary["pass_1e-3"]


def test_resume_samples_only_the_missing_task(a1, tmp_path):
    part = tmp_path / "part.jsonl"
    part.write_text(a1.read_text(encoding="utf-8").splitlines(keepends=True)[0], encoding="utf-8")
    assert sample(part, "--shard", "1/106").returncode != 0
    done = sample(part, "--shard", "1/106", "--resume")
    assert done.returncode == 0, done.stderr
    assert part.read_text(encoding="utf-8") == a1.read_text(encoding="utf-8")


def test_naive_mode(tmp_path):
    out = tmp_path / "naive.jsonl"
    done = sample(out, "--shard", "1/212", "--mode", "naive")
    assert done.returncode == 0, done.stderr
    validate(out, "1/212")
    assert rows(out)[0]["sampler"]["mode"] == "naive"


@pytest.mark.parametrize("args", [["--adapter", "b2-r1"],
                                  ["--lora", "adapters/dpo-r1.gguf", "--adapter", "b2-r1"],
                                  ["--model", "models/b2-r1-merged-Q4_K_M.gguf", "--adapter", "dpo-r1"]])
def test_adapter_name_must_match_the_weights(tmp_path, args):
    out = tmp_path / "rollouts.jsonl"
    done = sample(out, "--shard", "1/106", *args)
    assert done.returncode != 0 and "does not match the weights" in done.stderr and not out.exists()


def test_prompts_must_match_the_task_list(tmp_path):
    tasks = (ROOT / "env" / "lab" / "data" / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(tasks[0])
    first["question"] = first["question"].replace("students", "faculty")
    changed = tmp_path / "tasks.jsonl"
    changed.write_text("\n".join([json.dumps(first)] + tasks[1:]) + "\n", encoding="utf-8")
    out = tmp_path / "rollouts.jsonl"
    done = sample(out, "--shard", "1/106", "--tasks", str(changed))
    assert done.returncode != 0 and "does not hold the question" in done.stderr and not out.exists()


def test_compare_prompts(tmp_path):
    sys.path.insert(0, str(ROOT / "sampler"))
    import compare_prompts
    base, variant = rows(FIXTURE), rows(FIXTURE)
    for r in base:
        r["rewards"] = [1.0] + [0.0] * 7
    for r in variant:
        r["rewards"] = [0.0] * 8
        r["completions"][0] = "```sql\nSELECT 1;\nSELECT 2;\n```"
    paths = []
    for name, data in [("base", base), ("variant", variant)]:
        p = tmp_path / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
        paths.append(str(p))
    result = compare_prompts.main([*paths, "--out", str(tmp_path / "out.json")])
    n = len(base)
    assert result["common_tasks"] == n
    assert result["base_on_common"]["flat"] == 0 and result["base_on_common"]["correct"] == n
    assert result["variant_on_common"]["flat"] == n and result["variant_on_common"]["multi_sql"] == n
