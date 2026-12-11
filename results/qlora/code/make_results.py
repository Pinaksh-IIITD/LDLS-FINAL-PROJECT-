# Builds the repository candidate results/qlora/ (QLoRA round-1 comparison) from the saved outputs of the runs: the
# cluster jobs (cluster/), the CPU smoke (smoke/), the pre-registration (README.md) and the conversion, C5 and held-out
# evaluation made in the isolated copy (shadow/). Every number in the generated README.md is read from these files or
# recomputed from the scored rollouts with the project's pass@k function and the paired formula of rl/report_numbers.py.
# A stage without its files is reported as not done. Laptop folder prefixes in copied logs are cut to relative paths.
#   python3 make_results.py OUT_REPO_ROOT
import csv
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
S = here / "shadow"
C = here / "cluster"
P = (here.parent.parent / "The Final Project").resolve()
sys.path.insert(0, str(S / "exp"))
from passk import mean_pass_at_k  # noqa: E402

Q = Path(sys.argv[1]).resolve() / "results" / "qlora"
if Q.exists():
    shutil.rmtree(Q)
Q.mkdir(parents=True)
N = 16
MODELS = [("b2-r1-nf4", "b2-r1", "pk-q-b2", "corrected B2"), ("dpo-r1-nf4", "dpo-r1", "pk-q-dpo", "DPO"),
          ("naive-r1-nf4", "naive-r1", "pk-q-naive", "naive B2")]
PREFIXES = [str(S) + "/", str(P) + "/", str(here) + "/"]
CODE = ["qjob.sh", "rl/common.py", "rl/losses.py", "rl/prepass.py", "rl/train.py", "smoke.sh", "chain.sh", "eval_one.sh",
        "check_adapter.py", "check_ckpt.py", "make_results.py", "make_talk.py"]


def text(path):
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def load(path):
    return json.loads(text(path)) if path.is_file() else None


def jl(path):
    return [json.loads(x) for x in text(path).splitlines() if x.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(src, rel, clean=False):
    if not src.is_file():
        return None
    dst = Q / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if clean:
        s = text(src)
        for p in PREFIXES:
            s = s.replace(p, "")
        dst.write_text(s, encoding="utf-8")
    else:
        shutil.copyfile(src, dst)
    return dst


def macros(path, prefix):
    return {m.group(1): m.group(2) for m in
            re.finditer(r"\\csname " + prefix + r"@([^\\]+)\\endcsname\{([^}]*)\}", text(path))}


def rates(path):
    return {r["task_id"]: sum(r["rewards"]) / N for r in jl(path)}


def wall(path):
    m = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", text(path))
    if not m:
        return None
    parts = [float(x) for x in m.group(1).split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def mmss(seconds):
    return f"{int(seconds // 60)}:{int(round(seconds % 60)):02d}"


rl_main = macros(P / "rl" / "numbers.tex", "rl")
status = text(S / "results" / "qlora" / "status.txt")
sacct = {}
for line in text(C / "sacct.txt").splitlines():
    f = line.split("|")
    if len(f) >= 8 and f[0].isdigit():
        sacct[f[1]] = {"job": f[0], "state": f[2], "exit": f[3], "elapsed": f[4], "start": f[5], "end": f[6], "node": f[7]}
logs = {p.name.split("_")[0]: p for p in sorted((C / "logs").glob("*.out"))}
ledger = [r for r in csv.DictReader(open(P / "gpu_budget.csv", encoding="utf-8")) if "qlora" in r["purpose"].lower()]

for rel in CODE:
    put(here / rel, f"code/{rel}")
put(here / "README.md", "preregistration.md")
put(here / "dpo-reference-check.txt", "dpo-reference-check.txt")
put(here / "smoke" / "smoke.log", "smoke/smoke.log", clean=True)
put(C / "sacct.txt", "cluster/sacct.txt")
put(C / "cluster-sha256.txt", "cluster/cluster-sha256.txt")
for name, path in logs.items():
    put(path, f"cluster/logs/{path.name}", clean=True)
put(S / "data" / "r0" / "prepass-base-nf4.jsonl", "data/prepass-base-nf4.jsonl")
put(S / "results" / "qlora" / "status.txt", "status.txt")
put(S / "results" / "eval" / "qlora.csv", "qlora.csv")
put(S / "exp" / "qlora_eval.py", "code/qlora_eval.py")

code_hashes = {}
for line in text(here / "code-sha256.txt").splitlines():
    h, _, rel = line.partition("  ")
    code_hashes[rel] = h
bad_code = [rel for rel, h in code_hashes.items() if (Q / "code" / rel).is_file() and sha(Q / "code" / rel) != h]
job_text = {name: text(path) for name, path in logs.items()}
pre = job_text.get("pk-q-prepass", "")
quant = re.search(r"QUANT (\{.*?\}) Linear4bit layers (\d+)", pre)
pre_t = re.search(r"wrote data/r0/prepass-base-nf4.jsonl: (\d+) tasks, (\d+) tokens", pre)
pre_s = re.search(r"TIMING prepass ([\d.]+) s for \d+ tokens = (\d+) tokens/s", pre)
gap = None
if (S / "data" / "r0" / "prepass-base-nf4.jsonl").is_file():
    bf = {r["task_id"]: r for r in jl(P / "data" / "r0" / "prepass-base.jsonl")}
    n = big = 0
    tot = 0.0
    same = True
    for r in jl(S / "data" / "r0" / "prepass-base-nf4.jsonl"):
        for x, y, z in zip(r["old_logprobs"], bf[r["task_id"]]["old_logprobs"], r["ref_logprobs"]):
            assert len(x) == len(y) == len(z)
            same &= x == z
            for u, v in zip(x, y):
                n, tot, big = n + 1, tot + abs(u - v), big + (abs(u - v) > 0.01)
    gap = {"tokens": n, "share": big / n, "mean": tot / n, "old_is_ref": same}
ref_check = re.search(r"mean \|margin\| ([\d.]+), largest \|margin\| ([\d.]+), mean loss ([\d.]+)", text(here / "dpo-reference-check.txt"))

res = {}
for m, twin, job, label in MODELS:
    r = {"label": label, "twin": twin, "job": sacct.get(job)}
    log = job_text.get(job, "")
    r["checks"] = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"CHECK step (\d+) loss (\S+) grad_norm (\S+)", log)]
    ratio = re.search(r"CHECK step 1 .*max_abs_log_ratio (\S+)", log)
    r["ratio1"] = ratio.group(1) if ratio else None
    peak = re.search(r"MEMORY peak ([\d.]+) GiB", log)
    r["peak"] = peak.group(1) if peak else None
    r["train"] = list(csv.DictReader(open(S / "adapters" / m / "train_log.csv"))) if (S / "adapters" / m / "train_log.csv").is_file() else []
    r["twin_train"] = list(csv.DictReader(open(P / "adapters" / twin / "train_log.csv")))
    for f in ("adapter_config.json", "meta.json", "train_log.csv"):
        put(S / "adapters" / m / f, f"adapters/{m}/{f}")
    r["meta"] = load(S / "adapters" / m / "meta.json")
    r["check"] = load(S / "results" / "qlora" / f"check-{m}.json")
    put(S / "results" / "qlora" / f"check-{m}.json", f"checks/{m}.json")
    r["ckpt"] = load(S / "results" / "qlora" / f"ckpt-{m}.json")
    put(S / "results" / "qlora" / f"ckpt-{m}.json", f"checks/checkpoint-{m}.json")
    g = load(S / "results" / "qlora" / f"gguf_tensors-{m}.json")
    r["tensors"] = g.get(m) if g else None
    if r["tensors"]:
        (Q / "checks" / f"gguf_tensors-{m}.json").write_text(json.dumps({m: r["tensors"]}, indent=1) + "\n", encoding="utf-8")
    put(S / "results" / "qlora" / f"{m}.log", f"checks/{m}.log", clean=True)
    lock = [x for x in text(S / "models" / "models.lock").splitlines() if x.endswith(f"  adapters/{m}.gguf")]
    conv = [x for x in text(S / "models" / "conversions.csv").splitlines() if x.startswith(f"{m},")]
    r["gguf_sha"] = lock[0].split()[0] if lock else None
    if lock or conv:
        (Q / "checks" / f"conversion-{m}.txt").write_text(
            "models/models.lock line:\n" + "\n".join(lock) + "\nmodels/conversions.csv line:\n" + "\n".join(conv) + "\n",
            encoding="utf-8")
    found = [x for x in sorted((S / "results" / "c5").glob(f"{m}.merged-bf16*.json")) if (load(x) or {}).get("prompts")]
    r["c5"] = load(found[-1]) if found else None
    if found:
        put(found[-1], f"c5/{found[-1].name}")
        put(found[-1].with_suffix(".jsonl"), f"c5/{found[-1].with_suffix('.jsonl').name}")
    put(S / "results" / "qlora" / "c5" / f"{m}.run.log", f"c5/{m}.run.log", clean=True)
    tfound = [x for x in sorted((P / "results" / "c5").glob(f"{twin}.merged-bf16*.json")) if (load(x) or {}).get("prompts")]
    r["twin_c5"] = load(tfound[-1]) if tfound else None
    ev = S / "data" / "eval" / m / "rollouts.jsonl"
    r["eval"] = None
    if ev.is_file() and (S / "results" / "eval" / f"{m}.jsonl").is_file():
        put(ev, f"eval/{m}/rollouts.jsonl")
        put(S / "results" / "eval" / f"{m}.jsonl", f"eval/{m}.jsonl")
        put(S / "results" / "qlora" / "eval" / f"{m}-sha256.txt", f"eval/{m}-sha256.txt")
        put(S / "results" / "qlora" / "eval" / f"score-{m}.log", f"eval/score-{m}.log", clean=True)
        secs, rss = 0.0, []
        for k in (1, 2, 3):
            for ext in ("time", "times", "validate"):
                put(S / "data" / "eval" / m / "parts" / f"shard-{k}.{ext}", f"eval/{m}/shard-{k}.{ext}", clean=True)
            secs += wall(S / "data" / "eval" / m / "parts" / f"shard-{k}.time") or 0
            mr = re.search(r"Maximum resident set size \(kbytes\): (\d+)", text(S / "data" / "eval" / m / "parts" / f"shard-{k}.time"))
            if mr:
                rss.append(int(mr.group(1)))
        counts = {x["task_id"]: x["c"] for x in jl(S / "results" / "eval" / f"{m}.jsonl")}
        tcounts = {}
        for row in jl(P / "data" / "eval" / twin / "rollouts.jsonl"):
            tcounts[row["task_id"]] = sum(1 for v in row["rewards"] if v == 1)
        ids = list(counts)
        a, b = rates(ev), rates(P / "data" / "eval" / twin / "rollouts.jsonl")
        assert set(a) == set(b) == set(ids), m
        d = [a[t] - b[t] for t in sorted(a)]
        mean = sum(d) / len(d)
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1)) / math.sqrt(len(d))
        e = {"tasks": len(d), "pass1": mean_pass_at_k(N, [counts[t] for t in ids], 1),
             "pass8": mean_pass_at_k(N, [counts[t] for t in ids], 8),
             "twin_pass1": mean_pass_at_k(N, [tcounts[t] for t in ids], 1),
             "twin_pass8": mean_pass_at_k(N, [tcounts[t] for t in ids], 8), "diff": mean, "se": se,
             "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d), "same": sum(x == 0 for x in d),
             "wall": secs, "rss_gb": max(rss) / 1024 ** 2 if rss else None}
        e["measurable"] = abs(mean) > 2 * se
        if f"{e['twin_pass1']:.3f}" != rl_main.get(f"eval.{twin}.pass1"):
            sys.exit(f"{twin}: bf16 pass@1 {e['twin_pass1']:.3f} differs from rl/numbers.tex {rl_main.get(f'eval.{twin}.pass1')}")
        if f"{e['twin_pass8']:.3f}" != rl_main.get(f"eval.{twin}.pass8"):
            sys.exit(f"{twin}: bf16 pass@8 differs from rl/numbers.tex")
        row = [x for x in csv.DictReader(open(S / "results" / "eval" / "qlora.csv")) if x["model"] == m]
        if not row or f"{e['pass1']:.4f}" != row[0]["pass@1"] or f"{mean:+.4f}" != row[0]["diff_pass@1"] or f"{se:.4f}" != row[0]["se"]:
            sys.exit(f"{m}: recomputed numbers differ from results/eval/qlora.csv")
        r["eval"] = e
    links = []
    if r["eval"] and r["meta"] and r["gguf_sha"]:
        hs = {line.split()[1]: line.split()[0] for line in text(S / "results" / "qlora" / "eval" / f"{m}-sha256.txt").splitlines() if line.strip()}
        sampled = {x["sampler"]["adapter_sha256"] for x in jl(ev)}
        links = [hs.get(f"adapters/{m}/adapter_model.safetensors") == r["meta"]["weights_sha256"],
                 hs.get(f"adapters/{m}.gguf") == r["gguf_sha"], sampled == {r["gguf_sha"]},
                 (r["c5"] or {}).get("gguf_sha256") in (None, r["gguf_sha"]),
                 (r["c5"] or {}).get("weights_sha256") in (None, r["meta"]["weights_sha256"]),
                 hs.get(f"data/eval/{m}/rollouts.jsonl") == sha(ev)]
        if not all(links):
            sys.exit(f"{m}: hash links broken {links}")
    r["links"] = links
    lc = S / "results" / "qlora" / "eval" / f"loadcheck-{m}.jsonl"
    if lc.is_file() and ev.is_file():
        put(lc, f"eval/loadcheck-{m}.jsonl")
        stored = {x["task_id"]: x for x in jl(ev)}
        r["repeat"] = [(x["task_id"], sum(a == b for a, b in zip(x["token_ids"], stored[x["task_id"]]["token_ids"])),
                        len(x["token_ids"])) for x in jl(lc)]
    res[m] = r

replay = []
for path in sorted((S / "results" / "qlora" / "replay").glob("*.jsonl")):
    put(path, f"replay/{path.name}")
    put(path.with_suffix(".log"), f"replay/{path.with_suffix('.log').name}", clean=True)
    for x in jl(path):
        name = x["sampler"]["adapter"]
        stored = {y["task_id"]: y for y in jl(P / "data" / "eval" / name / "rollouts.jsonl")}[x["task_id"]]
        replay.append((name, x["task_id"], sum(a == b for a, b in zip(x["token_ids"], stored["token_ids"])),
                       len(x["token_ids"]), x["behavior_logprobs"] == stored["behavior_logprobs"]))


def stage(m, word):
    lines = [x for x in status.splitlines() if x[9:].startswith(f"{m}: {word}")]
    return lines[-1] if lines else None


def t(line):
    return line[:8] if line else None


L = []
w = L.append
w("# QLoRA round-1 comparison (separate from the main results)")
w("")
w("This folder holds an additional comparison made on 11 December 2026, after the main project was complete. The three "
  "round-1 runs of the project (DPO, corrected B2 and naive B2) were trained again on a 4-bit NF4 base (QLoRA) with the "
  "same data, settings and code path, and compared with the round-1 adapters of the main pipeline, which train LoRA on a "
  "bf16 base. Page 4 of the specification asks for three short QLoRA runs in round 1, while page 1 allows LoRA or QLoRA; "
  "the main pipeline chose bf16 LoRA (see the report). This comparison does not replace any main result: rounds 2 and 3 "
  "(the bonus round) and every number in the report come from the bf16 lineage, and no QLoRA adapter was used to sample "
  "later rounds.")
w("")
w("The plan, the checks and the comparison rule were fixed before the first production job and are kept unchanged in "
  "`preregistration.md` (file time 04:02 IST; its heading says 04:05; the first production job started at 04:23). "
  "Nothing in the plan was changed. Three checks were added afterwards and are marked as added: the checkpoint "
  "check, the sampler-build reruns and, for context only, the base model's pass rates.")
w("")
w("## Setup")
w("")
if quant:
    q = json.loads(quant.group(1))
    w(f"- Base: Llama-3.2-1B-Instruct at the main pipeline's revision, loaded with Bhaskera's QLoRA path: 4-bit "
      f"{q['bnb_4bit_quant_type'].upper()} with double quantization "
      f"{'on' if q['bnb_4bit_use_double_quant'] == 'True' else 'off'} and compute dtype {q['bnb_4bit_compute_dtype']}, "
      f"{quant.group(2)} 4-bit linear layers (the `QUANT` line of every job; bitsandbytes 0.50.2).")
w("- LoRA and training settings: exactly those of the bf16 round-1 runs (r 16, alpha 32, dropout 0, the seven projection "
  "matrices, float32 adapter weights, the same learning rates, batches, steps and seed). `checks/<model>.json` compares "
  "each `meta.json` with its main counterpart (bf16 base): the hyperparameters differ only in `quantization` (`nf4-qlora`).")
w("- Data: the round-0 rollouts and pairs of the main pipeline, unchanged (SHA-256 in `adapters/*/meta.json` and "
  "`cluster/cluster-sha256.txt`, equal to those of the main round-1 adapters).")
if pre_t and pre_s:
    w(f"- References: a new NF4 prepass of round 0 under the adapter-free NF4 base (`data/prepass-base-nf4.jsonl`, "
      f"{pre_t.group(1)} tasks, {pre_t.group(2)} tokens, {pre_s.group(2)} tokens/s). It gives the B2 old policy "
      "(in round 1 the policy at the start of the update is the base) and the reference for DPO and for the KL terms. "
      "No bf16 prepass value is reused"
      + (f": over all {gap['tokens']} round-0 tokens, the NF4 and bf16 base log-probabilities (`data/r0/prepass-base.jsonl`) "
         f"differ by more than 0.01 on {100 * gap['share']:.1f}% of tokens (mean absolute difference {gap['mean']:.3f}). "
         + (f"The prepass stores identical old and reference log-probabilities in every row, as expected in round 1."
            if gap['old_is_ref'] else "THE PREPASS OLD AND REFERENCE LOG-PROBABILITIES DIFFER.") if gap else "."))
w("- Behaviour policy: the sampler's log-probabilities µ (Q4_K_M base on the CPU) stay in the rollout file and are never "
  "replaced. Corrected B2 uses w = π_old/µ truncated at C = 2; naive B2 uses w = 1 with π_old = µ, as in the main "
  "naive run.")
w("- Code: `code/` holds the files exactly as run. `code/rl/` is a copy of the project's `rl/common.py`, `losses.py`, "
  "`prepass.py` and `train.py` with a `--qlora` switch, a printed record of the quantization settings, timing lines and a "
  "per-step check that stops the job on a non-finite loss or gradient norm; the project's own `rl/` is not changed. "
  "`code/qjob.sh` is the project's `rl/job.sh` with bitsandbytes taken from a separate folder in the group directory. "
  f"SHA-256 of the files as uploaded: `code/code-sha256.txt`{' (all copies match)' if not bad_code else ' (MISMATCH: ' + ', '.join(bad_code) + ')'}.")
w("")
w("Commands (in the cluster run folder, after `sha256sum -c` of the uploaded files):")
w("")
w("```")
w("sbatch --job-name=pk-q-prepass qjob.sh rl/prepass.py --qlora --rollouts data/r0/rollouts.jsonl --out data/r0/prepass-base-nf4.jsonl")
w("sbatch --job-name=pk-q-b2 --dependency=afterok:<prepass> --kill-on-invalid-dep=yes qjob.sh rl/train.py --qlora --loss b2 --round 1 --out adapters/b2-r1-nf4 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base-nf4.jsonl")
w("sbatch --job-name=pk-q-dpo --dependency=afterok:<prepass> --kill-on-invalid-dep=yes qjob.sh rl/train.py --qlora --loss dpo --round 1 --out adapters/dpo-r1-nf4 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base-nf4.jsonl --pairs data/r0/pairs.jsonl")
w("sbatch --job-name=pk-q-naive --dependency=afterok:<prepass> --kill-on-invalid-dep=yes qjob.sh rl/train.py --qlora --loss naive_b2 --round 1 --out adapters/naive-r1-nf4 --rollouts data/r0/rollouts.jsonl --prepass data/r0/prepass-base-nf4.jsonl")
w("```")
w("")
w("These are the round-1 commands of the main runs in `rl/README.md` with `--qlora`, the NF4 prepass and new output names. On the "
  "laptop, in a copy of the repository: `tools/validate.py` and `check_adapter.py` on each adapter, "
  "`scripts/convert_adapter.sh`, `checks/c5_roundtrip/gguf_tensors.py`, `checks/c5_roundtrip/c5.py`, then `eval_one.sh` "
  "(the project's held-out protocol) and `qlora_eval.py`, in the fixed order B2, DPO, naive B2 (`code/chain.sh`).")
w("")
w("## Checks before and during training")
w("")
smoke = text(here / "smoke" / "smoke.log")
sp = re.search(r"SMOKE PASSED (\S+)", smoke)
w(f"- CPU smoke of the same job script and entry points with `--dry-run --qlora` (tiny random Llama, 2 steps, prepass "
  f"and all three objectives): {'passed at ' + sp.group(1)[11:19] + ' IST' if sp else 'NOT FOUND'} (`smoke/smoke.log`).")
w("- GPU jobs (SLURM, one A100 each, `cluster/sacct.txt`):")
for name in ("pk-q-prepass", "pk-q-b2", "pk-q-dpo", "pk-q-naive"):
    j = sacct.get(name)
    w(f"  - `{name}` job {j['job']}: {j['state']}, exit code {j['exit'].split(':')[0]}, {j['elapsed']} on {j['node']}" if j else f"  - `{name}`: no record")
for m, r in res.items():
    if not r["checks"]:
        continue
    finite = all(math.isfinite(x[1]) and math.isfinite(x[2]) for x in r["checks"])
    gn = [x[2] for x in r["checks"]]
    w(f"- `{m}`: {len(r['checks'])} steps, loss and gradient norm finite at every step: {'yes' if finite else 'NO'} "
      f"(gradient norm before clipping {min(gn):.3g} to {max(gn):.3g}); peak GPU memory {r['peak']} GiB"
      + (f"; step-1 max |log(π/π_old)| = {r['ratio1']} (the job stops above 0.01)" if m.startswith("b2") else "") + ".")
for m, r in res.items():
    c, k = r["check"], r["ckpt"]
    if c:
        w(f"- `{m}` adapter (`checks/{m}.json`; checkpoint check added after the pre-registration, `checks/checkpoint-{m}.json`): "
          + (f"all checks passed ({c['tensors']} tensors of type {', '.join(x.replace('torch.', '') for x in c['dtypes'])}, all "
             f"finite, every LoRA B trained; norm of LoRA B {c['lora_B_norm']}, main counterpart {c['twin_lora_B_norm']})"
             if not c["problems"] else "PROBLEMS: " + "; ".join(c["problems"]))
          + (f"; the checkpoint of step {k['checkpoint_step']} holds the same {k['equal_to_saved']} LoRA tensors as the "
             f"saved adapter, bitwise, with finite optimizer state" if k and not k["problems"] else "; CHECKPOINT CHECK FAILED" if k else "")
          + ".")
dp = res["dpo-r1-nf4"]
if dp["train"]:
    a, b = dp["train"][0], dp["twin_train"][0]
    w(f"- DPO reference: the step-1 loss is {float(a['loss']):.4f} with margin {float(a['margin']):.4f} "
      f"(`dpo-r1` on the bf16 base: {float(b['loss']):.4f} and {float(b['margin']):.4f}), close to ln 2 as expected when the reference "
      "equals the starting policy."
      + (f" Had the bf16 prepass been used as the reference for the NF4 policy, the step-0 margins of a 25-pair test "
         f"subset would have had mean |margin| {ref_check.group(1)} (largest {ref_check.group(2)}) and mean loss "
         f"{ref_check.group(3)} (`dpo-reference-check.txt`)." if ref_check else ""))
w("")
w("## Results")
w("")
w("Held-out evaluation with the project's protocol: the converted GGUF adapter with `--lora` on the Q4_K_M base, the "
  "three held-out shards, 16 samples per task, the same sampler settings and seed, the same scoring (`exp/score.py`), pass@k with "
  "`exp/eval.py`. NF4 minus bf16 pass@1 is paired over the held-out tasks with the formula of `rl/report_numbers.py`. "
  "Pre-registered rule: a difference is called measurable only if it is larger than 2 standard errors; pass@8 is "
  "reported without a test. One seed per model.")
w("")
w("| Model | NF4 pass@1 | bf16 pass@1 | Paired difference (SE) | Verdict | Tasks up / down / same | NF4 pass@8 | bf16 pass@8 |")
w("|---|---|---|---|---|---|---|---|")
for m, r in res.items():
    e = r["eval"]
    if e:
        w(f"| `{m}` ({r['label']}) | {e['pass1']:.3f} | {e['twin_pass1']:.3f} | {e['diff']:+.3f} ({e['se']:.3f}) | "
          f"{'measurable' if e['measurable'] else 'no measurable difference'} | {e['up']} / {e['down']} / {e['same']} | "
          f"{e['pass8']:.3f} | {e['twin_pass8']:.3f} |")
    else:
        w(f"| `{m}` ({r['label']}) | not evaluated | | | | | | |")
w("")
base_c = [x["c"] for x in jl(P / "results" / "eval" / "base.jsonl")]
if base_c:
    w(f"For context, not part of the comparison: the base model without an adapter has pass@1 "
      f"{mean_pass_at_k(N, base_c, 1):.3f} and pass@8 {mean_pass_at_k(N, base_c, 8):.3f} on the same tasks "
      "(main results, `results/eval/base.jsonl`).")
    w("")
if replay:
    ok = all(c == n and lp for _, _, c, n, lp in replay)
    reps = [x for r in res.values() for x in r.get("repeat", [])]
    w("Sampler build (check added after the pre-registration): the main adapters (bf16 base) were evaluated on 9 December with an "
      "earlier build of the sampler, and the QLoRA adapters with the current one (built later that day; "
      "`sampler/sampler.cpp` changed in between). Rerunning the main adapters "
      + ", ".join(f"`{a}`" for a, *_ in replay) + f" with the current build on held-out task "
      + ", ".join(sorted({t for _, t, *_ in replay})) + " gave "
      + ", ".join(f"{c} of {n}" for _, _, c, n, _ in replay) + " completions identical to the stored evaluations"
      + (", with identical log-probabilities" if all(lp for *_, lp in replay) else "")
      + (f", and the load check of each QLoRA adapter repeated its evaluation's completions ("
         + ", ".join(f"{c} of {n}" for _, c, n in reps) + ")" if reps else "")
      + (". Sampling is seeded, and these reruns found no effect of the build change on the evaluation path (`replay/`)." if ok
         else ". THE BUILD CHANGE ALTERS SAMPLING: the comparison is confounded (`replay/`)."))
    w("")
linked = [m for m, r in res.items() if r.get("links")]
if linked:
    w("Hash links checked for " + ", ".join(f"`{m}`" for m in linked) + ": the weights hash in `meta.json` equals the "
      "evaluated `adapter_model.safetensors`; the GGUF hash in the conversion record equals the evaluated GGUF, the "
      "`adapter_sha256` of every evaluation row and the GGUF of the C5 run; the scored rollouts equal their recorded hash.")
    w("")
w("Training logs at the last step (`adapters/<model>/train_log.csv`; the main counterpart on the bf16 base in brackets):")
w("")
for m, r in res.items():
    if not r["train"]:
        continue
    a, b = r["train"][-1], r["twin_train"][-1]
    keys = ["loss", "margin", "accuracy"] if m.startswith("dpo") else ["loss", "kl", "clip_frac", "mean_w", "trunc_frac"]
    w(f"- `{m}` step {a['step']}: " + ", ".join(f"{k} {float(a[k]):.4g} ({float(b[k]):.4g})" for k in keys))
w("")
w("## Conversion and C5")
w("")
w("Each adapter was converted with the project's LoRA route (`scripts/convert_adapter.sh`, `convert_lora_to_gguf.py`) and "
  "checked like the main adapters. C5 uses the same definition as for the main adapters: greedy outputs on 20 prompts of "
  "the GGUF adapter with `--lora` on the Q4_K_M base against the Hugging Face bf16 base with the adapter merged in bf16, "
  "with the agreement rate and both perplexities on a fixed sample. Exact GGUF tensors are not a C5 pass.")
w("")
w("| Model | GGUF tensors equal to the trained ones | C5 identical outputs | Agreement rate | Top-1 agreement | Perplexity GGUF / HF | Main counterpart (bf16 base): identical, top-1 |")
w("|---|---|---|---|---|---|---|")
for m, r in res.items():
    g, c, tc = r["tensors"], r["c5"], r["twin_c5"]
    gt = f"{g['gguf_tensors']} of {g['safetensors_tensors']}, max abs diff {g['max_abs_diff']}" if g else "not checked"
    ct = (f"{c['identical']} of {c['prompts']} | {c['agreement_rate']:.2f} | {c['top1_agreement']:.3f} | "
          f"{c['ppl_gguf']:.3f} / {c['ppl_hf']:.3f}") if c else "not run | | |"
    tt = f"{tc['identical']} of {tc['prompts']}, {tc['top1_agreement']:.3f}" if tc else ""
    w(f"| `{m}` | {gt} | {ct} | {tt} |")
w("")
done_c5 = [r["c5"] for r in res.values() if r["c5"]]
if done_c5:
    best = max(c["identical"] for c in done_c5)
    if 2 * best >= done_c5[0]["prompts"]:
        sys.exit("a QLoRA adapter matches at least half of the C5 prompts: decide the C5 wording before generating")
    w(f"C5 requires near-identical greedy outputs; no QLoRA adapter has more than {best} of {done_c5[0]['prompts']} identical outputs, so C5 "
      "is not met for any QLoRA adapter that was checked, as for the main adapters (report, C5). The tensor check "
      "shows that the conversion itself is exact.")
    w("")
w("## Compute")
w("")
w("GPU time, from `gpu_budget.csv` (minutes rounded up per job, start-up included):")
w("")
for r in ledger:
    w(f"- job {r['job_id']}: {r['minutes']} min, {r['outcome']}")
w(f"- total for QLoRA: {sum(int(r['minutes']) for r in ledger)} min in {len(ledger)} jobs, no failed job. The feasibility "
  "job 820680 (a short NF4 load, prepass and step-time test before this comparison) is counted but is not a result.")
for m, r in res.items():
    e = r["eval"]
    if e:
        w(f"- laptop held-out evaluation of `{m}`: {mmss(e['wall'])} over the three shards"
          + (f", peak memory {e['rss_gb']:.1f} GB" if e["rss_gb"] else "") + ".")
w("")
w("## Limitations")
w("")
w("- One run per model (seed 0) and 40 held-out tasks; the standard errors are of the paired task-level differences only.")
drops = [r["label"] for r in res.values() if r["eval"] and r["eval"]["measurable"]]
if drops:
    w(f"- With one run per model, the measurable difference{'s' if len(drops) > 1 else ''} for {' and '.join(drops)} cannot "
      "be attributed to a cause (for example, a different gradient path on the NF4 base, or run-to-run variation); this was "
      "not tested.")
b2e, nve = res["b2-r1-nf4"]["eval"], res["naive-r1-nf4"]["eval"]
if b2e and nve and (b2e["pass1"] > nve["pass1"]) != (b2e["twin_pass1"] > nve["twin_pass1"]):
    w(f"- Corrected and naive B2 are in opposite order on the two bases: pass@1 {b2e['pass1']:.3f} and {nve['pass1']:.3f} on "
      f"NF4, against {b2e['twin_pass1']:.3f} and {nve['twin_pass1']:.3f} on bf16. This comparison within each base was not "
      "pre-registered and is not tested here. With one run per model, neither order should be read as a general property "
      "of the two objectives, including the bf16 difference between them in the main report.")
w("- The evaluation, like the main one, applies each adapter to the Q4_K_M base on the CPU. It measures the adapter as "
  "served by the sampler, not the NF4 model on the GPU.")
w("- C5 is not met where it was run (see above). Its reference is the bf16 base with the adapter merged, as for the main "
  "adapters, not the NF4 base used in training.")
w("- QLoRA is compared in round 1 only. Rounds 2 and 3 were not repeated from the QLoRA adapters, so this folder says "
  "nothing about later rounds.")
for m, r in res.items():
    missing = [s for s, ok in (("C5", r["c5"]), ("held-out evaluation", r["eval"])) if not ok]
    if missing:
        why = [x[9:] for x in status.splitlines() if x[9:].startswith(f"{m}:") and ("not started" in x or "FAILED" in x or "exit" in x and not x.endswith("exit 0"))]
        w(f"- `{m}`: {' and '.join(missing)} not completed by the content freeze (09:05 IST)"
          + (f"; laptop record: {'; '.join(why)}" if why else "; see `status.txt`") + ". The checks reported above still hold.")
w("")
w("## Files")
w("")
w("- `preregistration.md`, `dpo-reference-check.txt`: the plan and the reference check made before training.")
w("- `code/`: the code as run (see Setup). `smoke/smoke.log`: the CPU smoke.")
w("- `cluster/`: `sacct` records, job logs and the SHA-256 of the files fetched from the cluster.")
w("- `data/prepass-base-nf4.jsonl`: the NF4 prepass.")
w("- `adapters/<model>/`: `adapter_config.json`, `meta.json` and `train_log.csv` of each adapter. The weights "
  "(`adapter_model.safetensors`) and the GGUF files are not in the repository, as for the main adapters; their SHA-256 "
  "are in `meta.json` (`weights_sha256`), `checks/conversion-<model>.txt` and `sha256-outside.txt`.")
w("- `checks/`: adapter checks, conversion records, GGUF tensor comparison and the laptop log of each model.")
w("- `c5/`: C5 results and logs. `eval/`: scored held-out rollouts, per-task counts, shard timings and validation. "
  "`qlora.csv`: the comparison table. `status.txt`: the time of each laptop stage.")
w("- `sha256.txt`: SHA-256 of every file here (`sha256sum -c sha256.txt` in this folder). `sha256-outside.txt`: SHA-256 "
  "of the weights and GGUF files kept outside the repository, under the paths they have in the repository layout.")
w("")
w("Absolute laptop folder names in the copied logs are shortened to paths relative to the repository; nothing else in "
  "the logs is changed.")
(Q / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")

lines = []
for path in sorted(p for p in Q.rglob("*") if p.is_file() and p.name not in ("sha256.txt", "sha256-outside.txt")):
    lines.append(f"{sha(path)}  {path.relative_to(Q)}")
(Q / "sha256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
lines = []
for m, r in res.items():
    if r["meta"]:
        lines.append(f"{r['meta']['weights_sha256']}  adapters/{m}/adapter_model.safetensors")
    if r["gguf_sha"]:
        lines.append(f"{r['gguf_sha']}  adapters/{m}.gguf")
(Q / "sha256-outside.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {Q}: {sum(1 for p in Q.rglob('*') if p.is_file())} files; code copies {'OK' if not bad_code else 'MISMATCH ' + str(bad_code)}")
for m, r in res.items():
    e = r["eval"]
    print(m, "c5", r["c5"] and r["c5"]["identical"], "eval", e and f"{e['pass1']:.3f} vs {e['twin_pass1']:.3f} diff {e['diff']:+.3f} se {e['se']:.3f}")
