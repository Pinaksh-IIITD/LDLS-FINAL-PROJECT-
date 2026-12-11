# Writes results/eval/provenance.md: for every evaluated policy, the code revision, start, training data, prepass and
# GPU jobs, the adapter and GGUF hashes, and the held-out rollouts and scores, all read from the files named in it.
# Exit 1 if a hash recorded in one file differs from the file it names. Usage: python tools/provenance.py [--root DIR]
import argparse
import csv
import hashlib
import json
import re
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "models/llama-3.2-1b-instruct-Q4_K_M.gguf"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def first_row(path):
    with open(path, encoding="utf-8") as f:
        return json.loads(f.readline())


def pass_at(n, c, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    root = Path(ap.parse_args().root)
    bad, absent = [], []
    lock = {}
    for line in open(root / "models" / "models.lock", encoding="utf-8"):
        if line.strip():
            h, p = line.split()
            lock[p] = h
    for p, h in lock.items():
        if not (root / p).is_file():
            absent.append(p)
        elif sha(root / p) != h:
            bad.append(f"{p} differs from its hash in models/models.lock")
    budget = list(csv.DictReader(open(root / "gpu_budget.csv", encoding="utf-8")))
    names = sorted((p.parent.name for p in (root / "adapters").glob("*/meta.json")),
                   key=lambda n: (int(re.search(r"-r(\d)", n).group(1)), n))
    train_rows, eval_rows = [], []
    for name in names:
        meta = json.loads((root / "adapters" / name / "meta.json").read_text())
        h = meta["hyperparameters"]
        weights = root / "adapters" / name / "adapter_model.safetensors"
        if not weights.is_file():
            absent.append(str(weights.relative_to(root)))
        elif sha(weights) != meta["weights_sha256"]:
            bad.append(f"{name}: adapter weights differ from meta.json")
        data, prepass_jobs = [], []
        for d in meta["data"]:
            path = root / d["path"]
            if not path.is_file():
                bad.append(f"{name}: training data {d['path']} is missing")
            elif sha(path) != d["sha256"]:
                bad.append(f"{name}: {d['path']} differs from the hash in meta.json")
            data.append(f"`{d['path']}` {d['sha256'][:12]}")
            if "/prepass-" in d["path"] and path.is_file():
                job = first_row(path).get("meta", {}).get("job_id")
                if job:
                    prepass_jobs.append(str(job))
        jobs = [r["job_id"] for r in budget if re.match(rf"{re.escape(name)}(:| \()", r["purpose"])]
        gguf = lock.get(f"adapters/{name}.gguf", "")
        settings = ", ".join(f"{k} {h[k]}" for k in ["lr", "batch", "passes", "beta", "epsilon", "C", "naive",
                                                      "lora_r", "lora_alpha"] if h.get(k) is not None)
        train_rows.append([name, str(meta["round"]), meta["loss"], h.get("init_adapter") or "base", settings,
                           "<br>".join(data), ", ".join(prepass_jobs), ", ".join(jobs), str(h["steps"]), str(h["seed"]),
                           meta["git_commit"][:7], meta["weights_sha256"][:12], gguf[:12]])
    for name in ["base"] + names:
        rollouts = root / "data" / "eval" / name / "rollouts.jsonl"
        if not rollouts.is_file():
            bad.append(f"{name}: no held-out evaluation (data/eval/{name}/rollouts.jsonl)")
            continue
        rows = [json.loads(line) for line in open(rollouts, encoding="utf-8") if line.strip()]
        want = None if name == "base" else lock.get(f"adapters/{name}.gguf")
        if any(r["sampler"].get("adapter_sha256") != want or r["sampler"].get("model_sha256") != lock[BASE] for r in rows):
            bad.append(f"{name}: a held-out row names another GGUF hash than models/models.lock")
        counts = [(len(r["rewards"]), sum(1 for x in r["rewards"] if x == 1)) for r in rows]
        p1 = sum(pass_at(n, c, 1) for n, c in counts) / len(counts)
        p8 = sum(pass_at(n, c, 8) for n, c in counts) / len(counts)
        result = root / "results" / "eval" / f"{name}.jsonl"
        commits = ", ".join(sorted({r["sampler"]["git_commit"][:7] for r in rows}))
        hosts = ", ".join(sorted({r["sampler"]["host"] for r in rows}))
        eval_rows.append([name, f"`data/eval/{name}/rollouts.jsonl` {sha(rollouts)[:12]}", commits, hosts,
                          f"`results/eval/{name}.jsonl`" if result.is_file() else "(from the rollouts)",
                          f"{p1:.4f}", f"{p8:.4f}"])
    s = first_row(root / "data" / "r0" / "rollouts.jsonl")["sampler"]
    if s["model_sha256"] != lock[BASE]:
        bad.append("round-0 rollouts name another base GGUF than models/models.lock")
    lines = [
        "# Provenance of the trained and evaluated policies",
        "",
        "Generated by `python tools/provenance.py` from `adapters/*/meta.json`, `models/models.lock`, `gpu_budget.csv`, "
        "the prepass and rollout files they name and `results/eval/`. Do not edit by hand. Hashes are the first 12 hex "
        "digits of SHA-256. The script checks every hash it prints, and every line of `models/models.lock`, against "
        "the file when the file is present (files over 20 MB are not in git; see the README), and checks that every "
        "held-out row names the locked GGUF hashes.",
        "",
        f"Base: `{s['hf_repo']}` at revision `{s['hf_revision'][:12]}`; Q4_K_M GGUF `{BASE}` {lock[BASE][:12]}; "
        f"llama.cpp `{s['llama_cpp']}`. Sampling settings (every row is checked by `checks/replay/` and the round "
        f"audits in `results/bonus/gate/`): temperature {s['temperature']}, top_k "
        f"{s['top_k']}, top_p {s['top_p']}, min_p {s['min_p']}, repeat penalty {s['repeat_penalty']}, at most "
        f"{s['max_tokens']} new tokens.",
        "",
        "## Training",
        "",
        "| Policy | Round | Loss | Start | Settings | Training data | Prepass job | GPU job | Steps | Seed | Code | Adapter weights | GGUF |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in train_rows]
    lines += ["", "## Held-out evaluation", "",
              "| Policy | Rollouts | Sampler code | Hosts | Per-task counts | pass@1 | pass@8 |",
              "|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(r) + " |" for r in eval_rows]
    lines += ["", "Not present in this checkout, so not hashed: "
              + (", ".join(f"`{p}`" for p in absent) if absent else "none") + ".", ""]
    lines += ["The report, the slides, the plots and their number files are on the team drive "
              "(`LDLS-Final-Data/`), listed with size and SHA-256 in its `MANIFEST.md`.", ""]
    out = root / "results" / "eval" / "provenance.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(train_rows)} trained and {len(eval_rows)} evaluated policies written to {out.relative_to(root)}")
    if bad:
        print("\n".join(bad))
        sys.exit(1)


if __name__ == "__main__":
    main()
