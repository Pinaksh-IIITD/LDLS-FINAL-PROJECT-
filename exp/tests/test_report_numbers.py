# CPU smoke tests of exp/report_numbers.py and the Q3 plot of exp/plots.py on a made-up project.
import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_safetensors(path, shape):
    header = json.dumps({"w": {"dtype": "F32", "shape": shape, "data_offsets": [0, 4 * shape[0] * shape[1]]}}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + bytes(4 * shape[0] * shape[1]))


def made_up_project(root):
    write_rows(root / "env" / "lab" / "data" / "tasks.jsonl",
               [{"task_id": f"T{i}", "split": "train" if i < 3 else "heldout"} for i in range(5)])
    write_rows(root / "data" / "r0" / "parts" / "retune-new.jsonl", [{"task_id": "T2"}])
    write_rows(root / "data" / "r0" / "rollouts.jsonl", [{"task_id": "T0", "rewards": [1, 0, 0, 0]},
                                                         {"task_id": "T1", "rewards": [0, 0, 0, 0]},
                                                         {"task_id": "T2", "rewards": [1, 1, 1, 1]}])
    write_rows(root / "data" / "r0" / "pairs.jsonl", [{"task_id": "T0"}])
    (root / "plots").mkdir()
    (root / "plots" / "numbers.json").write_text(json.dumps({
        "q1": {"tokens": 1000, "mean": -0.05, "std": 0.3, "truncated_fraction": 0.012, "C": 2.0},
        "q2": {"sequences": 12, "ess_fraction_sequence": 0.025, "ess_fraction_token_truncated": 0.94, "C": 2.0}}))
    scores = {"base": (0.1, 0.2), "dpo-r1": (0.2, 0.3), "b2-r1": (0.3, 0.4)}
    (root / "results" / "eval").mkdir(parents=True)
    (root / "results" / "eval" / "summary.csv").write_text(
        "model,pass@1,pass@8\n" + "".join(f"{m},{scores.get(m, (0.1, 0.2))[0]},{scores.get(m, (0.1, 0.2))[1]}\n" for m in MODELS))
    counts = {"base": [0, 8], "dpo-r1": [4, 8], "b2-r1": [8, 8]}
    for m, cs in counts.items():
        write_rows(root / "results" / "eval" / f"{m}.jsonl", [{"task_id": f"T{3 + i}", "n": 16, "c": c} for i, c in enumerate(cs)])
    write_safetensors(root / "adapters" / "b2-r1" / "adapter_model.safetensors", [2, 3])
    write_safetensors(root / "models" / "hf" / "model.safetensors", [10, 100])


def test_report_numbers_on_made_up_project(tmp_path):
    made_up_project(tmp_path)
    p = subprocess.run([sys.executable, str(ROOT / "exp" / "report_numbers.py"), "--root", str(tmp_path)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    n = json.loads((tmp_path / "exp" / "numbers.json").read_text())
    assert (n["tasks.train"], n["tasks.heldout"], n["retune.tasks"]) == ("3", "2", "1")
    assert (n["r0.k0"], n["r0.kg"], n["r0.mixed"]) == ("33", "33", "1")
    assert (n["q1.trunc"], n["q2.ess.seq"], n["q2.ess.tok"]) == ("1.20", "2.5", "94.0")
    assert (n["diff.dpo-r1.base.1"], n["diff.dpo-r1.base.1.se"], n["eval.tasks"], n["eval.n"]) == ("+0.125", "0.125", "2", "16")
    assert n["diff.dpo-r1.base.1.z"] == "1.0"
    assert (n["q3.total"], n["q3.dpo"], n["q3.b2"], n["q3.ratio"]) == ("12", "2", "4", "2.0")
    assert (n["q3.gain.dpo"], n["q3.gain.b2"], n["q3.per1000.dpo"], n["q3.per1000.b2"]) == ("0.100", "0.200", "50.000", "50.000")
    assert n["lora.pct"] == "0.60"
    assert "\\csname ex@q3.dpo\\endcsname{2}" in (tmp_path / "exp" / "numbers.tex").read_text()


def test_q3_plot_counts_the_completions_each_loss_learns_from(tmp_path):
    made_up_project(tmp_path)
    p = subprocess.run([sys.executable, str(ROOT / "exp" / "plots.py"), "--root", str(tmp_path), "--out", str(tmp_path / "out")],
                       capture_output=True, text=True, env={"MPLCONFIGDIR": str(tmp_path / "mpl"), "PATH": "/usr/bin:/bin"})
    assert p.returncode == 0, p.stdout + p.stderr
    q3 = json.loads((tmp_path / "out" / "numbers.json").read_text())["q3"]
    assert (q3["total"], q3["used"]) == (12, {"dpo-r1": 2, "b2-r1": 4})
    assert abs(q3["gain_pass1"]["dpo-r1"]["mean"] - 0.125) < 1e-12
    assert (tmp_path / "out" / "q3_data.png").is_file()
