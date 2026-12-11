# CPU smoke tests of sampler/timing_summary.py, sampler/report_numbers.py and the parts of sampler/a2_summary.py that need
# no model, on made-up files (no model, no binary).
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sampler"))
import a2_summary  # noqa: E402
BENCH = """|    PP |     TG |    B |   N_KV |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |      T s |    S t/s |
|-------|--------|------|--------|----------|----------|----------|----------|----------|----------|
|   594 |     64 |    1 |    658 |    1.000 |   594.00 |    2.000 |    32.00 |    3.000 |   219.33 |
|   594 |     64 |    4 |   2632 |    4.000 |   594.00 |    4.000 |    64.00 |    8.000 |   329.00 |
|   594 |     64 |   16 |   9568 |    4.000 |   594.00 |   21.333 |    48.00 |   25.333 |   415.79 |
|   594 |     64 |   32 |  19136 |    4.000 |   594.00 |   32.000 |    64.00 |   36.000 |   584.89 |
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
                                     "prefill_tokens_per_task": 50.0, "decode_tok_s": 2.0, "host": "h", "shared_prefix": 30})
    (tmp_path / "t.txt").write_text("\tMaximum resident set size (kbytes): 2048\n")
    out = tmp_path / "runs.json"
    p = run("timing_summary.py", "--run", "x", tmp_path / "r.jsonl", tmp_path / "s.json", tmp_path / "t.txt", "--out", out)
    assert p.returncode == 0, p.stderr
    s = json.loads(out.read_text())["x"]
    assert (s["generated"], s["decoded"], s["steps"]) == (10, 6, 5)
    assert (s["decode_s"], s["prefill_s"], s["peak_rss_mb"]) == (3.0, 7.0, 2.0)
    assert (s["tokens_per_rollout"], s["truncated"], s["shared_prefix"]) == (2.5, 0.25, 30)


def made_up_results(root):
    res = root / "results"
    (res / "sampler").mkdir(parents=True)
    (res / "timing.csv").write_text(
        "mode,tasks,rollouts,wall_s,rollouts_per_hour,prefill_tokens_per_task,decode_tok_s,peak_rss_mb,threads,host,date\n"
        "naive,2,16,100.0,576.0,400.0,10.0,1000,4,h,2026-12-07\n"
        "a1,2,16,40.0,1440.0,20.0,20.0,1000,4,h,2026-12-07\n"
        "a1,2,16,40.25,1431.1,20.0,20.0,1000,4,h,2026-12-09\n"
        "a1+a2,2,120,235.88,1831.5,20.0,19.0,1010,4,h,2026-12-09\n"
        "a1,2,16,45.0,1280.0,20.0,18.0,1000,4,h,2026-12-09\n")
    naive = {"tasks": 2, "rollouts": 16, "shared_prefix": 0, "wall_s": 100.0, "prefill_s": 60.0, "decode_s": 40.0, "rollouts_per_hour": 576.0, "prefill_tokens_per_task": 400.0,
             "decode_tok_s": 10.0, "decoded": 400, "steps": 400, "tokens_per_rollout": 26.0, "truncated": 0.0, "peak_rss_mb": 1000}
    a1 = dict(naive, wall_s=40.0, prefill_s=10.0, decode_s=30.0, rollouts_per_hour=1440.0, prefill_tokens_per_task=20.0,
              decode_tok_s=20.0, decoded=600, steps=200, shared_prefix=40)
    a2 = dict(a1, rollouts_per_hour=2880.0, tokens_per_rollout=13.0, steps=100)
    repeat = dict(a1, rollouts_per_hour=1152.0)
    write_json(res / "sampler" / "timing-runs.json", {"naive-7dec": naive, "a1-7dec": a1, "a1-7dec-repeat": repeat,
                                                      "a1-base": a1, "a2-main": a2, "a1-after": a1})
    write_json(res / "sampler" / "roofline.json", {"read_gbs": 20.0, "fma_gflops": 400.0})
    write_json(root / "models" / "hf" / "config.json", {"hidden_size": 1000, "num_hidden_layers": 1, "num_attention_heads": 2,
                                                        "num_key_value_heads": 2, "intermediate_size": 1000,
                                                        "vocab_size": 1000})
    (res / "sampler" / "runs").mkdir()
    (res / "sampler" / "runs" / "x.time").write_text("\tMajor (requiring I/O) page faults: 3\n")
    (res / "sampler" / "runs" / "y.time").write_text("\tMajor (requiring I/O) page faults: 0\n")
    (res / "sampler" / "runs" / "a1-7dec.health").write_text(
        "before: temp_c=54 pswp_in_out=100,300\n"
        "after: temp_c=71 pswp_in_out=200,1534\n")
    (res / "sampler" / "batched-bench-1.txt").write_text(BENCH)
    run_a1 = {"format_ok": 0.9, "mean_reward": 0.2, "format_fail": 2, "format_fail_at_limit": 2, "format_fail_in_block": 2}
    run_a2 = {"format_ok": 1.0, "mean_reward": 0.25, "mask_ms_per_token": 0.5, "grammar_states": 7, "format_fail": 0,
              "format_fail_at_limit": 0, "format_fail_in_block": 0}
    log_z = {"masked_share": 0.1, "mean_per_token": -0.05, "min": -9.0, "mean_per_rollout": -2.0, "median_per_rollout": -1.5,
             "rollouts_below_log_0_1": 0.3, "mean_first_token": 0.0, "mean_stop_token": -1.2, "stop_share": 0.6}
    same = {"completions": 16, "a2_is_a1_prefix": 10, "parted_same_batch": 2, "parted_batch_changed": 4, "same_reward": 15,
            "same_batch_max_a1_logprob": -7.04}
    write_json(res / "sampler" / "a2-summary.json", {"a1": run_a1, "a2": run_a2, "reward_a2_minus_a1": {"mean": 0.05, "se": 0.02},
                                                     "log_z": log_z, "same_tokens": same})
    write_json(res / "c1" / "f.json", {"mode": "a1", "layout": "same", "tokens": 100, "max_abs_diff": 0.0})
    write_json(res / "c1" / "f-full-layout.json", {"mode": "a1", "layout": "full", "tokens": 100, "max_abs_diff": 0.5,
                                                   "mean_abs_diff": 0.01})
    write_json(res / "c1" / "a2-main.json", {"mode": "a1+a2", "layout": "same", "tokens": 50, "completions": 3,
                                             "max_abs_diff": 0.0})
    write_json(res / "c5" / "m.merged-bf16.json",
               {"adapter": "b2-r1", "prompts": 20, "identical": 1, "top1_agreement": 0.9, "ppl_gguf": 3.6,
                "ppl_hf": 3.7, "base": {"identical": 2, "top1_agreement": 0.91, "ppl_gguf": 3.5, "ppl_hf": 3.6}})
    for name, identical in [("dpo-r1", 0), ("naive-r1", 2)]:
        write_json(res / "c5" / f"{name}.merged-bf16.json",
                   {"adapter": name, "prompts": 20, "identical": identical, "top1_agreement": 0.9,
                    "ppl_gguf": 3.6, "ppl_hf": 3.7})
    write_json(res / "c5" / "shift-5rows-float32-reference.json",
               {"tasks": ["T01-01", "T02-01"], "tokens": 50, "gguf": {"llama-3.2-1b-instruct-f16.gguf": {
                   "dpo-r1": {"vs_hf": {"exact": {"corr": 0.99998}}, "top1_agreement_vs_hf": {"exact": 1.0}},
                   "b2-r1": {"vs_hf": {"exact": {"corr": 0.99985}}, "top1_agreement_vs_hf": {"exact": 1.0}},
               }}})
    write_json(res / "c5" / "merge_loss.json", {"base_safetensors_sha256": "x", "m": {"kept_share": 0.125},
                                                "n": {"kept_share": 0.336}})
    write_json(res / "c5" / "gguf_tensors.json", {"m": {"max_abs_diff": 0.0, "gguf_tensors": 224},
                                                  "n": {"max_abs_diff": 0.0, "gguf_tensors": 224}})
    (root / "models" / "llama-3.2-1b-instruct-Q4_K_M.gguf").write_bytes(bytes(1_000_000))


def test_report_numbers_from_made_up_results(tmp_path):
    made_up_results(tmp_path)
    p = run("report_numbers.py", "--root", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    n = json.loads((tmp_path / "sampler" / "numbers.json").read_text())
    assert (n["q4.speedup"], n["q4.saved"], n["q4.prefill.saved"], n["q4.prefill.share"]) == ("2.50", "60", "50", "83")
    assert (n["model.mb"], n["roof.tps"], n["roof.naive.share"]) == ("1.0", "20{,}000", "0")
    assert (n["bench.t1"], n["bench.lo"], n["bench.hi"], n["bench.pp"], n["q4.naive.pp"]) == ("32", "48", "64", "594", "13")
    assert (n["q4.speedup.repeat"], n["a1.prefix"], n["a1.suffix"]) == ("2.00", "40", "10")
    assert (n["model.gflop"], n["roof.fma.gflops"], n["roof.fma.tps"], n["runs.majflt"]) == ("0.02", "400", "25{,}000", "3")
    assert (n["a2.speedup"], n["a2.token.cut"], n["a2.steps.cut"], n["a2.dreward"]) == ("2.00", "50", "50", "+0.050")
    assert (n["a2.rph"], n["a2.base.rph"], n["a2.after.rph"], n["a2.rss"], n["a1.rph"]) == ("1{,}831", "1{,}431", "1{,}280", "1{,}010", "1{,}440")
    assert (n["a2.n"], n["a2.prefix"], n["a2.parted.mask"], n["a2.parted.batch"], n["a2.same.reward"]) == ("16", "10", "2", "4", "15")
    assert n["a2.parted.lp"] == "-7.0"
    assert (n["a2.fail"], n["a2.base.fail"], n["a2.format"], n["logz.stop.share"]) == ("0", "2", "100.0", "60.0")
    assert (n["c1.same.max"], n["c1.full.max"], n["c1.a2.max"], n["c1.a2.tokens"], n["c1.a2.completions"]) == ("0", "0.50", "0", "50", "3")
    assert (n["c5.top1.min"], n["c5.base.top1"], n["c5.tensor.count"], n["c5.tensor.adapters"]) == ("90.0", "91.0", "224", "2")
    assert (n["c5.merge.kept.min"], n["c5.merge.kept.max"]) == ("12", "34")
    assert (n["a1.system.swapouts"], n["c5.b2-r1.ident"]) == ("1{,}234", "1")
    assert (n["c5.dpo-r1.ident"], n["c5.naive-r1.ident"]) == ("0", "2")
    assert (n["c5.shift.corr.floor"], n["c5.shift.top1.min"]) == ("0.9998", "1.0")
    assert (n["c5.shift.tasks"], n["c5.shift.tokens"]) == ("2", "50")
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


def test_report_numbers_leaves_out_the_failure_counts_unless_every_failure_was_cut_inside_its_block(tmp_path):
    made_up_results(tmp_path)
    path = tmp_path / "results" / "sampler" / "a2-summary.json"
    s = json.loads(path.read_text())
    s["a1"]["format_fail_in_block"] = 1
    write_json(path, s)
    write_json(tmp_path / "results" / "c1" / "f.json", {"mode": "a1", "layout": "same", "tokens": 100, "max_abs_diff": 3e-7})
    p = run("report_numbers.py", "--root", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    n = json.loads((tmp_path / "sampler" / "numbers.json").read_text())
    assert "a2.fail" not in n and "a2.base.fail" not in n and "a2.fail" in p.stdout
    assert n["c1.same.max"] == "3e-07"


def row(task, tokens, logprobs, rewards, finish, mode):
    return {"task_id": task, "prompt_ids": [1, 2], "token_ids": tokens, "behavior_logprobs": logprobs, "rewards": rewards,
            "finish": finish, "sampler": {"mode": mode, "a2": None if mode == "a1" else "grammar", "seed": 1, "G": len(tokens)}}


def test_same_tokens_tells_the_mask_from_a_changed_batch():
    a1 = [row("A", [[1, 2, 3, 9], [4, 5, 6], [7, 8, 10]], [[-0.1] * 4, [-0.1, -8.0, -0.3], [-0.5] * 3], [1, 0, 0],
              ["stop"] * 3, "a1"),
          row("B", [[5, 6]], [[-9.5, -0.1]], [0], ["stop"], "a1")]
    a2 = [row("A", [[1, 2, 3, 99], [4, 50, 99], [7, 8, 11]], [[-0.1] * 4] * 3, [1, 0, 1], ["stop", "stop", "length"], "a1+a2"),
          row("B", [[6, 99]], [[-0.1, -0.1]], [0], ["stop"], "a1+a2")]
    a2_summary.same_tasks(a1, a2)
    m = a2_summary.same_tokens(a1, a2)
    assert (m["completions"], m["a2_is_a1_prefix"], m["parted_same_batch"], m["parted_batch_changed"]) == (4, 1, 2, 1)
    assert (m["same_reward"], m["same_batch_max_a1_logprob"]) == (3, -8.0)
    with pytest.raises(SystemExit):
        a2_summary.same_tasks(a1, a2[::-1])
    other = [dict(r, sampler=dict(r["sampler"], seed=2)) for r in a2]
    with pytest.raises(SystemExit):
        a2_summary.same_tasks(a1, other)


def test_log_z_from_the_unmasked_rescore(tmp_path):
    rows = [{"task_id": "A", "token_ids": [[1, 2], [3]], "finish": ["stop", "length"]}]
    lines = ["task_id,i,stored,rescored", "A,0,-1.0,-1.0", "A,0,-2.0,-2.5", "A,1,-0.5,-0.7"]
    path = tmp_path / "z.csv"
    path.write_text("\n".join(lines) + "\n")
    z = a2_summary.log_z(a2_summary.token_log_z(path, rows), rows)
    assert (z["tokens"], z["masked_share"], z["mean_stop_token"], z["stopped"]) == (3, 2 / 3, -0.5, 1)
    assert z["stop_share"] == pytest.approx(0.5 / 0.7)
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SystemExit):
        a2_summary.token_log_z(path, rows)
    path.write_text("\n".join(lines[:-1] + ["A,1,-0.7,-0.5"]) + "\n")
    with pytest.raises(SystemExit):
        a2_summary.token_log_z(path, rows)


def made_up_rerun(root, rc=0):
    runs = root / "results" / "sampler" / "runs"
    for tag, wall in [("naive-10dec", 1200.0), ("a1-10dec", 400.0), ("a2-10dec", 250.0)]:
        write_json(runs / f"{tag}.stats.json", {"rollouts": 120, "wall_s": wall})
        (runs / f"{tag}.health").write_text("before: temp_c=40 pswp_in_out=10,20 waited_s=0\n"
                                            f"after: temp_c=60 pswp_in_out=15,20 throttle=0 rc={rc}\n")
        (runs / f"{tag}.time").write_text("\tMaximum resident set size (kbytes): 1536000\n"
                                          "\tMajor (requiring I/O) page faults: 1\n")


def test_report_numbers_rerun_keys(tmp_path):
    made_up_results(tmp_path)
    made_up_rerun(tmp_path)
    p = run("report_numbers.py", "--root", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    n = json.loads((tmp_path / "sampler" / "numbers.json").read_text())
    assert (n["rerun.naive.rph"], n["rerun.a1.rph"], n["rerun.a2.rph"]) == ("360", "1{,}080", "1{,}728")
    assert (n["rerun.speedup"], n["rerun.a2.gain"], n["rerun.swapins"], n["rerun.swapouts"]) == ("3.00", "1.60", "15", "0")
    assert (n["rerun.majflt"], n["rerun.rss"]) == ("1", "1{,}500")


def test_report_numbers_leaves_out_the_rerun_if_a_run_failed(tmp_path):
    made_up_results(tmp_path)
    made_up_rerun(tmp_path, rc=1)
    p = run("report_numbers.py", "--root", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    n = json.loads((tmp_path / "sampler" / "numbers.json").read_text())
    assert not [k for k in n if k.startswith("rerun.")]


def test_report_numbers_c5_control_keys(tmp_path):
    made_up_results(tmp_path)
    ctl = {"f16_lora_vs_exact": {"identical": 20, "top1_agreement": 1.0, "sample_tokens": 2252},
           "q4_lora_vs_exact": {"identical": 1, "top1_agreement": 0.9123, "sample_tokens": 2252},
           "merged_bf16_vs_exact_hf_only": {"identical": 7}, "q4_lora_repeat": {"identical": 20}}
    write_json(tmp_path / "results" / "c5" / "diag-greedy" / "b2-r1.controls.json", ctl)
    p = run("report_numbers.py", "--root", tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    n = json.loads((tmp_path / "sampler" / "numbers.json").read_text())
    assert (n["c5.ctl.f16.ident"], n["c5.ctl.f16.top1"], n["c5.ctl.q4.ident"], n["c5.ctl.q4.top1"]) == ("20", "100.0", "1", "91.2")
    assert (n["c5.ctl.merge.ident"], n["c5.ctl.repeat.ident"], n["c5.ctl.tokens"]) == ("7", "20", "2{,}252")
    assert n["c5.b2-r1.ident"] == "1"
