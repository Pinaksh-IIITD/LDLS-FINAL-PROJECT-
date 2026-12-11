# exp/plots.py on a made-up project built from the synthetic fixture; ESS checked on known weights.
import json
import math
import random
import subprocess
import sys
from pathlib import Path

from plots import ess_fraction

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "synthetic_rollouts.jsonl"


def test_ess_fraction():
    assert abs(ess_fraction([0.0] * 10) - 1.0) < 1e-12
    assert abs(ess_fraction([0.0] + [-1000.0] * 9) - 0.1) < 1e-12
    assert abs(ess_fraction([math.log(1), math.log(3)]) - (4 ** 2 / 10) / 2) < 1e-12


def write_counts(root, model, counts):
    (root / "results" / "eval" / f"{model}.jsonl").write_text(
        "".join(json.dumps({"task_id": f"T{i:02d}", "n": 16, "c": c}) + "\n" for i, c in enumerate(counts)))


def exact(counts, k):
    return sum(1 - math.comb(16 - c, k) / math.comb(16, k) for c in counts) / len(counts)


def make_project(root):
    rng = random.Random(0)
    (root / "data" / "r0").mkdir(parents=True)
    scored = root / "data" / "r0" / "rollouts.jsonl"
    assert subprocess.run([sys.executable, "exp/score.py", str(FIXTURE), "--out", str(scored)], cwd=ROOT).returncode == 0
    rows = [json.loads(line) for line in scored.read_text().splitlines()]
    for policy, noise in [("base", 0.05), ("b2-r1", 0.3)]:
        pre = [{"task_id": r["task_id"],
                "old_logprobs": [[min(0.0, v + rng.gauss(0, noise)) for v in s] for s in r["behavior_logprobs"]],
                "ref_logprobs": r["behavior_logprobs"]} for r in rows]
        (root / "data" / "r0" / f"prepass-{policy}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pre))
    (root / "results" / "eval").mkdir(parents=True)
    (root / "results" / "timing.csv").write_text(
        "mode,tasks,rollouts,wall_s,rollouts_per_hour,prefill_tokens_per_task,decode_tok_s,peak_rss_mb,threads,host,date\n"
        "naive,3,24,600,144,4000,20,900,4,x,2026-12-04\na1,3,24,150,576,40,80,950,4,x,2026-12-04\n")
    models = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]
    (root / "results" / "eval" / "summary.csv").write_text(
        "model,pass@1,pass@8\n" + "".join(f"{m},0.2500,0.9615\n" for m in models))
    for m in models:
        write_counts(root, m, [4] * 40)
    for name, cols in [("dpo-r1", "step,loss,margin,accuracy,lr"), ("b2-r1", "step,loss,pg_loss,kl,clip_frac,mean_w,trunc_frac,lr"),
                       ("naive-r1", "step,loss,pg_loss,kl,clip_frac,mean_w,trunc_frac,lr")]:
        (root / "adapters" / name).mkdir(parents=True)
        n = len(cols.split(",")) - 1
        lines = [f"{s}," + ",".join(f"{rng.random():.4f}" for _ in range(n)) for s in range(1, 11)]
        (root / "adapters" / name / "train_log.csv").write_text(cols + "\n" + "\n".join(lines) + "\n")
    (root / "adapters" / "b2-r1" / "meta.json").write_text(json.dumps({"hyperparameters": {"C": 3.0, "epsilon": 0.2}}))


def test_plots_on_made_up_project(tmp_path):
    make_project(tmp_path)
    done = subprocess.run([sys.executable, "exp/plots.py", "--root", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    out = tmp_path / "plots"
    for name in ["timing.png", "q1_log_ratio.png", "curves_dpo.png", "curves_b2.png", "rounds.png", "q2_ess.png",
                 "pass_table.tex", "numbers.json"]:
        assert (out / name).stat().st_size > 0, name
    numbers = json.loads((out / "numbers.json").read_text())
    assert numbers["q1"]["tokens"] == sum(len(s) for r in map(json.loads, FIXTURE.read_text().splitlines())
                                          for s in r["token_ids"])
    assert 0 < numbers["q2"]["ess_fraction_sequence"] < numbers["q2"]["ess_fraction_token_truncated"] <= 1
    assert abs(numbers["rounds"]["round 0"]["mean_reward"] - 5 / 24) < 1e-12
    assert numbers["q1"]["C"] == 3.0 and numbers["q1"]["C_from"] == "adapters/b2-r1/meta.json"
    assert numbers["q2"]["C"] == 2.0 and numbers["q2"]["C_from"] == "spec starting value"
    assert "C not found in" in done.stdout
    assert "b2-r2-fresh (control)" in (out / "pass_table.tex").read_text()
    assert "base & 0.250 & 0.962" in (out / "pass_table.tex").read_text()


def test_table_rounds_once_from_counts(tmp_path):
    make_project(tmp_path)
    counts = [0] * 26 + [1] * 5 + [2] * 3 + [3] * 3 + [5, 6, 7]
    write_counts(tmp_path, "base", counts)
    assert run_plots(tmp_path).returncode == 0
    p8 = exact(counts, 8)
    assert f"base & {exact(counts, 1):.3f} & {p8:.3f}" in (tmp_path / "plots" / "pass_table.tex").read_text()
    assert json.loads((tmp_path / "plots" / "numbers.json").read_text())["pass"]["base"]["pass@8"] == p8


def test_refuses_prepass_that_does_not_match_the_rollouts(tmp_path):
    make_project(tmp_path)
    path = tmp_path / "data" / "r0" / "prepass-base.jsonl"
    good = [json.loads(line) for line in path.read_text().splitlines()]
    cuts = {"a token": lambda rows: rows[0]["old_logprobs"][0].pop(),
            "a completion": lambda rows: rows[0]["old_logprobs"].pop(),
            "a task": lambda rows: rows.pop(),
            "a duplicate": lambda rows: rows.append(rows[0])}
    for name, cut in cuts.items():
        rows = json.loads(json.dumps(good))
        cut(rows)
        path.write_text("".join(json.dumps(x) + "\n" for x in rows))
        done = subprocess.run([sys.executable, "exp/plots.py", "--root", str(tmp_path)], cwd=ROOT, capture_output=True,
                              text=True)
        assert done.returncode == 1, name
        assert "prepass-base.jsonl" in done.stderr, name
        assert not (tmp_path / "plots" / "q1_log_ratio.png").exists(), name

def test_skips_missing_inputs(tmp_path):
    done = subprocess.run([sys.executable, "exp/plots.py", "--root", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("skipped") == 10


def write_bonus(root, counts):
    write_counts(root, "dpo-r3", counts)
    (root / "results" / "eval" / "bonus.csv").write_text(
        f"model,pass@1,pass@8\ndpo-r3,{exact(counts, 1):.4f},{exact(counts, 8):.4f}\n")


def run_plots(root):
    return subprocess.run([sys.executable, "exp/plots.py", "--root", str(root)], cwd=ROOT, capture_output=True, text=True)


def test_bonus_plot_has_four_points(tmp_path):
    make_project(tmp_path)
    counts = [5] * 40
    write_bonus(tmp_path, counts)
    done = run_plots(tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "plots" / "bonus_rounds.png").stat().st_size > 0
    bonus = json.loads((tmp_path / "plots" / "numbers.json").read_text())["bonus"]
    assert [(r["round"], r["model"]) for r in bonus["rounds"]] == [(0, "base"), (1, "dpo-r1"), (2, "dpo-r2"), (3, "dpo-r3")]
    assert [r["pass@1"] for r in bonus["rounds"]] == [0.25, 0.25, 0.25, 5 / 16]
    assert abs(bonus["change_round_2_to_3"]["pass@1"] - (5 / 16 - 0.25)) < 1e-12
    assert abs(bonus["change_round_2_to_3"]["pass@8"] - (exact(counts, 8) - exact([4] * 40, 8))) < 1e-12


def test_bonus_plot_keeps_a_negative_change(tmp_path):
    make_project(tmp_path)
    write_bonus(tmp_path, [3] * 40)
    assert run_plots(tmp_path).returncode == 0
    bonus = json.loads((tmp_path / "plots" / "numbers.json").read_text())["bonus"]
    assert abs(bonus["change_round_2_to_3"]["pass@1"] + 1 / 16) < 1e-12
    assert bonus["change_round_2_to_3"]["pass@8"] < 0


def test_no_bonus_plot_without_the_bonus_file(tmp_path):
    make_project(tmp_path)
    done = run_plots(tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "skipped bonus" in done.stdout
    assert not (tmp_path / "plots" / "bonus_rounds.png").exists()
    assert json.loads((tmp_path / "plots" / "numbers.json").read_text())["bonus"] is None
