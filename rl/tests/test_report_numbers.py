# Smoke test for rl/report_numbers.py on a tiny tree: one B2 run, one DPO run, one scored round with its prepass, two scored held-out files, a GPU budget and a slide template.
import json

from rl.report_numbers import main


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def meta(used, data, **extra):
    h = {"lr": 1e-05, "beta": 0.02, "passes": 2, "batch": 4, "warmup_steps": 10, "lora_r": 16, "lora_alpha": 32}
    h.update(extra)
    return json.dumps({"used": used, "data": [{"path": p, "sha256": "0" * 64} for p in data],
                       "hyperparameters": h, "gpu": "NVIDIA A100 80GB PCIe"})


def tiny_tree(root):
    write(root / "adapters" / "b2-r1" / "train_log.csv",
          "step,loss,pg_loss,kl,clip_frac,mean_w,trunc_frac,lr\n1,0.3,0.3,0,0,0.99,0.0125,1e-06\n2,0.2,0.2,0.0018,0.0216,0.991,0.0099,2e-06\n")
    write(root / "adapters" / "b2-r1" / "meta.json",
          meta({"groups": 1, "completions": 2}, ["data/r0/rollouts.jsonl"], epsilon=0.2, C=2.0))
    write(root / "adapters" / "dpo-r1" / "train_log.csv",
          "step,loss,margin,accuracy,lr\n1,0.6925,0.0013,0.125,5e-07\n2,0.6711,0.045,0.667,1e-06\n")
    write(root / "adapters" / "dpo-r1" / "meta.json",
          meta({"pairs": 1, "completions": 2}, ["data/r0/pairs.jsonl", "data/r0/rollouts.jsonl"], lr=5e-06, beta=0.1))
    rows = [{"task_id": "T1", "completions": ["a", "b"], "rewards": [1, 0], "behavior_logprobs": [[-1.0, -0.2], [-0.5]]},
            {"task_id": "T2", "completions": ["c", "d"], "rewards": [0, 0], "behavior_logprobs": [[-3.0], [-3.0]]}]
    old = [{"task_id": "T1", "old_logprobs": [[-0.1, -0.2], [-0.5]]},
           {"task_id": "T2", "old_logprobs": [[-0.1], [-0.1]]}]
    write(root / "data" / "r0" / "rollouts.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    write(root / "data" / "r0" / "prepass-b2-r1.jsonl", "".join(json.dumps(r) + "\n" for r in old))
    held = [{"task_id": "H1", "rewards": [1] * 4 + [0] * 12}, {"task_id": "H2", "rewards": [0] * 16}]
    write(root / "data" / "eval" / "b2-r1" / "rollouts.jsonl", "".join(json.dumps(r) + "\n" for r in held))
    naive = [{"task_id": "H1", "rewards": [1] * 8 + [0] * 8}, {"task_id": "H2", "rewards": [0] * 16}]
    write(root / "data" / "eval" / "naive-r1" / "rollouts.jsonl", "".join(json.dumps(r) + "\n" for r in naive))
    write(root / "data" / "eval" / "dpo-r1" / "rollouts.jsonl", json.dumps({"task_id": "H1", "rewards": [1, 0]}) + "\n")
    write(root / "rl" / "slides.in.md", "KL {{b2-r1.kl.last}}, pass@1 {{eval.b2-r1.pass1}} and {{eval.dpo-r1.pass1}}.\n")
    write(root / "gpu_budget.csv",
          "date,purpose,minutes,outcome,gpu_type,job_id\n"
          "2026-12-05,GPU smoke test: rl/train.py on the fixture,2,completed: 2 steps,A100,1\n"
          "2026-12-07,b2-r1: B2 round 1 from base,4,completed: rho check passed; 3:13 incl. start-up,A100,2\n"
          "2026-12-09,b2-r2-c5 (Q5): C = 5,6,failed: out of time,A100,3\n")


def test_numbers_from_a_tiny_tree(tmp_path):
    tiny_tree(tmp_path)
    main(["--root", str(tmp_path)])
    n = json.loads((tmp_path / "rl" / "numbers.json").read_text(encoding="utf-8"))
    assert n["b2-r1.steps"] == "2" and n["b2-r1.kl.last"] == "0.0018" and n["b2-r1.clip.max"] == "2.2"
    assert n["b2-r1.trunc.first"] == "1.25" and n["b2-r1.meanw.min"] == "0.990"
    assert n["b2-r1.groups"] == "1" and n["b2-r1.available"] == "4" and n["b2-r1.usedpct"] == "50"
    assert n["b2-r1.C"] == "2" and n["b2-r1.lr"] == "$1\\times10^{-5}$" and n["b2-r1.gpu"] == "A100 80GB PCIe"
    assert n["dpo-r1.loss.first"] == "0.6925" and n["dpo-r1.margin.last"] == "0.045" and n["dpo-r1.beta"] == "0.1"
    assert "dpo-r1.C" not in n and "b2-r2.steps" not in n
    assert n["r0.tasks"] == "2" and n["r0.mixed"] == "1" and n["r0.zeropct"] == "50" and n["r0.reward"] == "0.250"
    assert n["share.stale.groups"] == "1" and n["share.stale.tokens"] == "3" and n["share.stale.above2"] == "1"
    assert n["share.stale.c2"] == "33.33" and n["share.stale.c5"] == "0.00" and "share.fresh.c2" not in n
    assert n["budget.jobs"] == "3" and n["budget.failed"] == "1" and n["budget.minutes"] == "12"
    assert n["budget.setup"] == "2" and n["budget.round1"] == "4" and n["budget.ablation"] == "6"
    assert n["budget.b2-r1.wall"] == "3:13" and "budget.b2-r2-c5.wall" not in n
    assert n["eval.b2-r1.pass1"] == "0.125" and n["eval.b2-r1.pass8"] == "0.481" and n["eval.b2-r1.tasks"] == "2"
    assert "eval.dpo-r1.pass1" not in n
    assert n["diff.naive-r1.b2-r1.pass1"] == "+0.125" and n["diff.naive-r1.b2-r1.se"] == "0.125"
    assert "diff.b2-r2-c5.b2-r2.pass1" not in n
    slides = (tmp_path / "rl" / "slides.md").read_text(encoding="utf-8")
    assert slides == "KL 0.0018, pass@1 0.125 and [missing: eval.dpo-r1.pass1].\n"
    tex = (tmp_path / "rl" / "numbers.tex").read_text(encoding="utf-8")
    assert tex.count("\\expandafter\\def\\csname rl@") == len(n)
    assert "\\csname rl@b2-r1.kl.last\\endcsname{0.0018}" in tex
