# CPU smoke tests of sampler/timing_summary.py and sampler/report_numbers.py on made-up files (no model, no binary).
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = """|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   594 |     64 |    1 |    658 |    1.000 |   594.00 |    2.000 |    32.00 |    3.000 |   219.33 |
|   594 |     64 |    4 |   2632 |    4.000 |   594.00 |    4.000 |    64.00 |    8.000 |   329.00 |
"""


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "sampler" / script), *map(str, args)], capture_output=True, text=True)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_timing_summary_splits_prefill_and_decode(tmp_path):
    rows = [{"task_id": "A", "token_ids": [[1, 2, 3], [4, 5]], "finish": ["stop", "length"], "sampler": {"a2": None}},
            {"task_id": "B", "token_ids": [[6], [7, 8, 9, 10]], "finish": ["stop", "stop"], "sampler": {"a2": None}}]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(tmp_path / "s.json", {"mode": "a1", "tasks": 2, "rollouts": 4, "wall_s": 10.0, "rollouts_per_hour": 1440.0,
                                     "prefill_tokens_per_task": 50.0, "decode_tok_s": 2.0, "host": "h"})
    (tmp_path / "t.txt").write_text("\tMaximum resident set size (kbytes): 2048\n")
    out = tmp_path / "runs.json"
    p = run("timing_summary.py", "--run", "x", tmp_path / "r.jsonl", tmp_path / "s.json", tmp_path / "t.txt", "--out", out)
    assert p.returncode == 0, p.stderr
    s = json.loads(out.read_text())["x"]
    assert (s["generated"], s["decoded"], s["steps"]) == (10, 6, 5)
    assert (s["decode_s"], s["prefill_s"], s["peak_rss_mb"]) == (3.0, 7.0, 2.0)
    assert (s["tokens_per_rollout"], s["truncated"]) == (2.5, 0.25)


def made_up_results(root):
    res = root / "results"
    (res / "sampler").mkdir(parents=True)
    (res / "timing.csv").write_text(
        "mode,tasks,rollouts,wall_s,rollouts_per_hour,prefill_tokens_per_task,decode_tok_s,peak_rss_mb,threads,host,date\n"
        "naive,2,16,100.0,576.0,400.0,10.0,1000,4,h,2026-12-07\n"
        "a1,2,16,40.0,1440.0,20.0,20.0,1000,4,h,2026-12-07\n"
        "a1,2,16,40.0,1431.5,20.0,20.0,1000,4,h,2026-12-09\n"
        "a1+a2,2,16,20.0,2880.5,20.0,19.0,1010,4,h,2026-12-09\n"
        "a1,2,16,45.0,1280.0,20.0,18.0,1000,4,h,2026-12-09\n")
    naive = {"tasks": 2, "wall_s": 100.0, "prefill_s": 60.0, "decode_s": 40.0, "rollouts_per_hour": 576.0, "prefill_tokens_per_task": 400.0,
             "decode_tok_s": 10.0, "decoded": 400, "steps": 400, "tokens_per_rollout": 26.0, "truncated": 0.0, "peak_rss_mb": 1000}
    a1 = dict(naive, wall_s=40.0, prefill_s=10.0, decode_s=30.0, rollouts_per_hour=1440.0, prefill_tokens_per_task=20.0,
              decode_tok_s=20.0, decoded=600, steps=200)
    a2 = dict(a1, rollouts_per_hour=2880.0, tokens_per_rollout=13.0, steps=100)
    write_json(res / "sampler" / "timing-runs.json", {"naive-7dec": naive, "a1-7dec": a1, "a1-base": a1, "a2-main": a2, "a1-after": a1})
    write_json(res / "sampler" / "roofline.json", {"read_gbs": 20.0})
    (res / "sampler" / "batched-bench-1.txt").write_text(BENCH)
    run_a1 = {"format_ok": 0.9, "mean_reward": 0.2, "format_fail": 2, "format_fail_at_limit": 2}
    run_a2 = {"format_ok": 1.0, "mean_reward": 0.25, "mask_ms_per_token": 0.5, "grammar_states": 7, "format_fail": 0,
              "format_fail_at_limit": 0}
    log_z = {"masked_share": 0.1, "mean_per_token": -0.05, "min": -9.0, "mean_per_rollout": -2.0, "median_per_rollout": -1.5,
             "rollouts_below_log_0_1": 0.3, "mean_first_token": 0.0, "mean_stop_token": -1.2, "stop_share": 0.6}
    same = {"completions": 16, "a2_is_a1_prefix": 10, "parted_same_batch": 2, "parted_batch_changed": 4, "same_reward": 15}
    write_json(res / "sampler" / "a2-summary.json", {"a1": run_a1, "a2": run_a2, "reward_a2_minus_a1": {"mean": 0.05, "se": 0.02},
                                                     "log_z": log_z, "same_tokens": same})
    write_json(res / "c1" / "f.json", {"mode": "a1", "layout": "same", "tokens": 100, "max_abs_diff": 0.0})
    write_json(res / "c1" / "f-full-layout.json", {"mode": "a1", "layout": "full", "tokens": 100, "max_abs_diff": 0.5,
                                                   "mean_abs_diff": 0.01})
    write_json(res / "c1" / "a2-main.json", {"mode": "a1+a2", "layout": "same", "tokens": 50, "max_abs_diff": 0.0})
    write_json(res / "c5" / "m.merged-bf16.json", {"prompts": 20, "identical": 1, "top1_agreement": 0.9, "ppl_gguf": 3.6,
                                                   "ppl_hf": 3.7, "base": {"identical": 2, "top1_agreement": 0.91,
                                                                           "ppl_gguf": 3.5, "ppl_hf": 3.6}})
    write_json(res / "c5" / "gguf_tensors.json", {"m": {"max_abs_diff": 0.0, "gguf_tensors": 224}})
    (root / "models").mkdir()
    (root / "models" / "llama-3.2-1b-instruct-Q4_K_M.gguf").write_bytes(bytes(1_000_000))


def test_report_numbers_from_made_up_results(tmp_path):
    made_up_results(tmp_path)
    p = run("report_numbers.py", "--root", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    n = json.loads((tmp_path / "sampler" / "numbers.json").read_text())
    assert (n["q4.speedup"], n["q4.saved"], n["q4.prefill.saved"], n["q4.prefill.share"]) == ("2.50", "60", "50", "83")
    assert (n["model.mb"], n["roof.tps"], n["roof.naive.share"]) == ("1.0", "20{,}000", "0")
    assert (n["bench.t1"], n["bench.t4"], n["bench.pp"], n["q4.naive.pp"]) == ("32", "64", "594", "13")
    assert (n["a2.speedup"], n["a2.token.cut"], n["a2.steps.cut"], n["a2.dreward"]) == ("2.00", "50", "50", "+0.050")
    assert (n["a2.rph"], n["a2.base.rph"], n["a2.after.rph"], n["a2.rss"], n["a1.rph"]) == ("2{,}880", "1{,}432", "1{,}280", "1{,}010", "1{,}440")
    assert (n["a2.n"], n["a2.prefix"], n["a2.parted.mask"], n["a2.parted.batch"], n["a2.same.reward"]) == ("16", "10", "2", "4", "15")
    assert (n["a2.fail"], n["a2.base.fail"], n["a2.format"], n["logz.stop.share"]) == ("0", "2", "100.0", "60.0")
    assert (n["c1.same.max"], n["c1.full.max"], n["c1.a2.max"], n["c1.a2.tokens"]) == ("0", "0.50", "0", "50")
    assert (n["c5.top1.min"], n["c5.base.top1"], n["c5.tensor.count"]) == ("90.0", "91.0", "224")
    tex = (tmp_path / "sampler" / "numbers.tex").read_text()
    assert "\\csname sm@q4.speedup\\endcsname{2.50}" in tex


def test_report_numbers_names_keys_the_section_uses_but_lacks(tmp_path):
    made_up_results(tmp_path)
    section = tmp_path / "report" / "sections" / "sampler.tex"
    section.parent.mkdir(parents=True)
    section.write_text("% \\sm{in.a.comment}\nA1 gives \\sm{q4.speedup} and \\sm{no.such.key}.\n")
    p = run("report_numbers.py", "--root", tmp_path)
    assert p.returncode == 1
    assert "no.such.key" in p.stdout and "in.a.comment" not in p.stdout
