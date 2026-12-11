import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EOG = {128001, 128008, 128009}
SETTINGS = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "max_tokens": 384}
SAMPLER_KEYS = ["model_file", "model_sha256", "hf_repo", "hf_revision", "quant", "llama_cpp", "temperature", "top_k",
                "top_p", "min_p", "repeat_penalty", "G", "max_tokens", "round", "seed", "adapter", "adapter_sha256",
                "prompt_variant", "mode", "a2", "threads", "host", "git_commit"]
SAME_KEYS = ["model_sha256", "hf_revision", "quant", "llama_cpp", "round", "adapter", "adapter_sha256", "prompt_variant",
             "mode", "a2"]
BASE_FILE = "llama-3.2-1b-instruct-Q4_K_M.gguf"
MODES = {"naive", "a1", "a1+a2", "synthetic"}
PREPASS_META = ["policy", "weights_sha256", "rollouts", "rollouts_sha256", "dtype", "hf_revision", "job_id"]
DPO_COLS = ["step", "loss", "margin", "accuracy", "lr"]
B2_COLS = ["step", "loss", "pg_loss", "kl", "clip_frac", "mean_w", "trunc_frac", "lr"]
TIMING_COLS = ["mode", "tasks", "rollouts", "wall_s", "rollouts_per_hour", "prefill_tokens_per_task", "decode_tok_s",
               "peak_rss_mb", "threads", "host", "date"]
META_KEYS = ["hf_revision", "round", "loss", "hyperparameters", "data", "gpu", "git_commit", "weights_sha256"]
MODELS = ["base", "dpo-r1", "b2-r1", "naive-r1", "dpo-r2", "b2-r2", "b2-r2-fresh"]
BONUS = ["dpo-r3"]
G_FOR = {"train": 8, "heldout": 16}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
errors = []
prompts = {}
variants = {}
modes = {}


def err(where, msg):
    errors.append(f"{where}: {msg}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                err(f"line {n}", f"not JSON ({e})")
    return rows


def read_lock(path):
    lock = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and not line.startswith("#"):
            name = parts[1].strip().lstrip("*")
            lock[name[2:] if name.startswith("./") else name] = parts[0].lstrip("\\").lower()
    return lock


def split_of(tasks_file):
    p = Path(tasks_file)
    if not p.exists():
        return None
    order = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            order.setdefault(t["split"], []).append(t["task_id"])
    return order


def expected_ids(order, split, shard):
    ids = order.get(split, [])
    if not shard:
        return set(ids)
    k, n = shard
    return {t for i, t in enumerate(ids) if i % n == k - 1}


def policy_of(path):
    parts = Path(path).parts
    if "pilot" in parts:
        return Path(path).stem
    if "eval" in parts:
        i = len(parts) - 1 - parts[::-1].index("eval")
        if i + 1 < len(parts) - 1:
            return parts[i + 1]
    return None


def adapter_matches(sampler, policy):
    return sampler.get("adapter") == (None if policy == "base" else policy)


def is_ints(x):
    return isinstance(x, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in x)


def is_nums(x):
    return isinstance(x, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x)


def per_completion(where, row, key, g, check):
    v = row.get(key)
    if not isinstance(v, list) or len(v) != g:
        err(where, f"{key} must be a list of {g} items")
        return False
    return all(check(x) for x in v)


def rollouts(path, args):
    rows = read_jsonl(path)
    seen = set()
    first = None
    lock = read_lock(args.lock) if args.lock else None
    by_name = {}
    for name, h in (lock or {}).items():
        by_name.setdefault(Path(name).name, set()).add(h)
    order = split_of(args.tasks_file)
    where = {t: sp for sp, ids in order.items() for t in ids} if order else {}
    policy = policy_of(path)
    full = Path(path).resolve()
    in_data = (ROOT / "data") in full.parents if ROOT in full.parents else "data" in full.parts[:-1]
    for n, r in enumerate(rows, 1):
        w = f"row {n} ({r.get('task_id')})"
        for k in ["task_id", "model", "temperature", "max_tokens", "prompt_ids", "completions", "token_ids",
                  "behavior_logprobs", "finish", "sampler"]:
            if k not in r:
                err(w, f"missing key {k}")
        if any(k not in r for k in ["completions", "token_ids", "behavior_logprobs", "finish", "sampler"]):
            continue
        if r["task_id"] in seen:
            err(w, "duplicate task_id")
        seen.add(r["task_id"])
        if r.get("temperature") != 1.0 or r.get("max_tokens") != 384:
            err(w, "temperature must be 1.0 and max_tokens 384")
        if not is_ints(r.get("prompt_ids")) or not r.get("prompt_ids"):
            err(w, "prompt_ids must be a non-empty list of ints")
        g = len(r["completions"]) if isinstance(r["completions"], list) else 0
        if g not in (8, 16):
            err(w, f"expected 8 or 16 completions, found {g}")
        sp = args.split or where.get(r["task_id"])
        if sp in G_FOR and g != G_FOR[sp]:
            err(w, f"{sp} split needs G = {G_FOR[sp]}, found {g}")
        if not per_completion(w, r, "completions", g, lambda x: isinstance(x, str)):
            err(w, "completions must be strings")
        if not per_completion(w, r, "token_ids", g, is_ints):
            err(w, "token_ids must be lists of ints")
            continue
        if not per_completion(w, r, "behavior_logprobs", g, is_nums):
            err(w, "behavior_logprobs must be lists of numbers")
            continue
        if not per_completion(w, r, "finish", g, lambda x: x in ("stop", "length")):
            err(w, "finish must be 'stop' or 'length'")
            continue
        for i in range(g):
            ids, lps, fin = r["token_ids"][i], r["behavior_logprobs"][i], r["finish"][i]
            if len(ids) != len(lps):
                err(w, f"completion {i}: {len(ids)} tokens but {len(lps)} logprobs")
            if any(v > 1e-9 for v in lps):
                err(w, f"completion {i}: positive logprob")
            if any(t in EOG for t in ids[:-1]):
                err(w, f"completion {i}: end-of-generation token before the last position")
            if fin == "stop" and (not ids or ids[-1] not in EOG):
                err(w, f"completion {i}: finish is 'stop' but the last token is not an end-of-generation token")
            if fin == "length" and (len(ids) != 384 or ids[-1] in EOG):
                err(w, f"completion {i}: finish is 'length' but it does not have 384 tokens without a stop token")
        if "rewards" in r and not (per_completion(w, r, "rewards", g, lambda x: isinstance(x, (int, float)) and 0 <= x <= 1)):
            err(w, "rewards must be numbers in [0, 1]")
        s = r["sampler"]
        for k in SAMPLER_KEYS:
            if k not in s:
                err(w, f"sampler.{k} missing")
        for k, v in SETTINGS.items():
            if s.get(k) != v:
                err(w, f"sampler.{k} is {s.get(k)}, must be {v}")
        if s.get("G") != g:
            err(w, f"sampler.G is {s.get('G')} but there are {g} completions")
        if s.get("mode") not in MODES:
            err(w, f"sampler.mode must be one of {sorted(MODES)}")
        if in_data and s.get("mode") in ("naive", "a1+a2"):
            err(w, f"sampler.mode is {s.get('mode')}: naive and a1+a2 files are timing measurements, not training or "
                   "evaluation data, so they are not kept under data/")
        if policy and not adapter_matches(s, policy):
            err(w, f"the path names {policy} but sampler.adapter is {s.get('adapter')}")
        a = s.get("adapter_sha256")
        if a is not None and not (isinstance(a, str) and HEX64.match(a)):
            err(w, "sampler.adapter_sha256 must be null or 64 lowercase hex characters")
        if a is not None and s.get("adapter") is None:
            err(w, "sampler.adapter_sha256 is set but sampler.adapter is null")
        if not isinstance(s.get("prompt_variant"), str) or not s.get("prompt_variant"):
            err(w, "sampler.prompt_variant must be a non-empty string")
        if (s.get("a2") is not None) != (s.get("mode") == "a1+a2"):
            err(w, f"sampler.a2 is {s.get('a2')} with mode {s.get('mode')}: it is set exactly when mode is a1+a2")
        if s.get("mode") != "synthetic":
            name, model_file = s.get("adapter"), s.get("model_file")
            if name is None and model_file != BASE_FILE:
                err(w, f"sampler.adapter is null, so sampler.model_file must be the base {BASE_FILE}, not {model_file}")
            if name is not None and a is not None and model_file != BASE_FILE:
                err(w, f"an adapter loaded with --lora needs the base model {BASE_FILE}, not {model_file}")
            if name is not None and a is None and model_file != f"{name}-merged-Q4_K_M.gguf":
                err(w, f"sampler.adapter is {name} with no adapter_sha256 and model_file {model_file}: "
                       f"the base model labelled as an adapter (I2 allows only {name}-merged-Q4_K_M.gguf here)")
            variants.setdefault(s.get("prompt_variant"), str(path))
            modes.setdefault(s.get("mode"), str(path))
        if args.policy is not None and s.get("adapter") != (None if args.policy == "base" else args.policy):
            err(w, f"sampler.adapter is {s.get('adapter')}, but --policy is {args.policy}")
        if lock is not None:
            want = by_name.get(s.get("model_file"))
            if want is None:
                err(w, f"sampler.model_file {s.get('model_file')} has no entry in the lock file")
            elif s.get("model_sha256") not in want:
                err(w, f"sampler.model_sha256 is not the lock hash of {s.get('model_file')}")
            if a is not None:
                name = f"adapters/{s.get('adapter')}.gguf"
                if name not in lock:
                    err(w, f"{name} has no entry in the lock file")
                elif lock[name] != a:
                    err(w, f"sampler.adapter_sha256 is not the lock hash of {name}")
        same = {k: s.get(k) for k in SAME_KEYS}
        if first is None:
            first = same
        elif same != first:
            err(w, f"sampler fields differ from row 1: {same} vs {first}")
        key = (s.get("prompt_variant"), s.get("mode") == "synthetic", r["task_id"])
        if key in prompts and prompts[key][1] != r.get("prompt_ids"):
            err(w, f"prompt_ids differ from {prompts[key][0]} for the same task and prompt_variant")
        prompts.setdefault(key, (str(path), r.get("prompt_ids")))
    if order is not None:
        unknown = sorted(t for t in seen if t not in where)
        if unknown:
            err("file", f"task_ids not in {args.tasks_file}: {unknown[:5]}")
        splits = {where[t] for t in seen if t in where}
        if len(splits) > 1:
            err("file", f"mixes splits {sorted(splits)}")
    if args.split:
        if order is None:
            err("file", f"--split needs the task list {args.tasks_file}")
        else:
            want = expected_ids(order, args.split, args.shard)
            missing, extra = sorted(want - seen), sorted(seen - want)
            if missing:
                err("file", f"{len(missing)} tasks of the {args.split} split missing, e.g. {missing[:5]}")
            if extra:
                err("file", f"{len(extra)} tasks that do not belong here, e.g. {extra[:5]}")
    return rows


def by_task(path):
    return {r.get("task_id"): r for r in read_jsonl(path)}


def prepass(path, args):
    rows = read_jsonl(path)
    ref = args.rollouts
    roll = by_task(ref) if ref else {}
    ref_hash = sha256(ref) if ref else None
    m = re.match(r"^prepass-([a-z0-9-]+)\.jsonl$", Path(path).name)
    if not m:
        err("file", "name must be prepass-{policy}.jsonl")
    seen = set()
    first = None
    for n, r in enumerate(rows, 1):
        w = f"row {n} ({r.get('task_id')})"
        for k in ["task_id", "old_logprobs", "ref_logprobs", "meta"]:
            if k not in r:
                err(w, f"missing key {k}")
        if r.get("task_id") in seen:
            err(w, "duplicate task_id")
        seen.add(r.get("task_id"))
        meta = r.get("meta", {})
        for k in PREPASS_META:
            if k not in meta:
                err(w, f"meta.{k} missing")
        if first is None:
            first = meta
            if m and meta.get("policy") != m.group(1):
                err(w, f"meta.policy is {meta.get('policy')} but the file name says {m.group(1)}")
            if meta.get("policy") == "base" and meta.get("weights_sha256") is not None:
                err(w, "meta.weights_sha256 must be null for the base policy")
            if meta.get("policy") != "base" and not HEX64.match(str(meta.get("weights_sha256"))):
                err(w, "meta.weights_sha256 must be the adapter's 64-character SHA-256")
            if meta.get("policy") != "base":
                mp = Path(args.root) / "adapters" / str(meta.get("policy")) / "meta.json"
                if not mp.is_file():
                    err(w, f"{mp} not found, so meta.weights_sha256 cannot be checked")
                elif json.loads(mp.read_text(encoding="utf-8")).get("weights_sha256") != meta.get("weights_sha256"):
                    err(w, f"meta.weights_sha256 is not the weights_sha256 in {mp}")
            if ref and meta.get("rollouts_sha256") != ref_hash:
                err(w, f"meta.rollouts_sha256 does not match {ref}: this prepass was computed from another file")
        elif meta != first:
            err(w, "meta differs from row 1")
        for k in ["old_logprobs", "ref_logprobs"]:
            if not isinstance(r.get(k), list) or not all(is_nums(x) for x in r[k]):
                err(w, f"{k} must be lists of numbers")
        if ref:
            src = roll.get(r.get("task_id"))
            if src is None:
                err(w, "task_id not in the rollout file")
                continue
            lens = [len(x) for x in src["token_ids"]]
            for k in ["old_logprobs", "ref_logprobs"]:
                if [len(x) for x in r.get(k, [])] != lens:
                    err(w, f"{k} lengths do not match token_ids")
    if ref:
        missing = sorted(set(roll) - seen)
        if missing:
            err("file", f"{len(missing)} rollout tasks have no prepass row, e.g. {missing[:5]}")
    return rows


def pairs(path, args):
    rows = read_jsonl(path)
    ref = args.rollouts
    roll = by_task(ref) if ref else {}
    for n, r in enumerate(rows, 1):
        w = f"row {n} ({r.get('task_id')})"
        for k in ["task_id", "prompt", "chosen", "rejected", "chosen_idx", "rejected_idx"]:
            if k not in r:
                err(w, f"missing key {k}")
        if not ref or r.get("task_id") not in roll:
            if ref:
                err(w, "task_id not in the rollout file")
            continue
        src = roll[r["task_id"]]
        g = len(src["completions"])
        a, b = r.get("chosen_idx"), r.get("rejected_idx")
        if not (isinstance(a, int) and isinstance(b, int) and 0 <= a < g and 0 <= b < g):
            err(w, "chosen_idx and rejected_idx must be indices into the rollout row")
            continue
        if src["completions"][a] != r["chosen"][-1]["content"] or src["completions"][b] != r["rejected"][-1]["content"]:
            err(w, "chosen/rejected text does not match the indexed completions")
        if "rewards" in src and not (src["rewards"][a] == 1 and src["rewards"][b] == 0):
            err(w, "chosen must have reward 1 and rejected reward 0")
    return rows


def header(path, cols):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != cols:
        err("header", f"expected {cols}, found {rows[0] if rows else 'an empty file'}")
    return rows[1:]


def train_log(path):
    with open(path, newline="", encoding="utf-8") as f:
        first = next(csv.reader(f), [])
    return header(path, DPO_COLS if first == DPO_COLS else B2_COLS)


def recorded_hash(path):
    p = Path(path)
    if p.is_file():
        return sha256(p)
    rec = Path(str(p) + ".sha256")
    if rec.is_file():
        text = rec.read_text(encoding="utf-8").split()
        return text[0].lower() if text else ""
    return None


def adapter(path, args):
    p = Path(path)
    for name in ["adapter_config.json", "meta.json", "train_log.csv"]:
        if not (p / name).exists():
            err(str(p), f"missing {name}")
    if (p / "meta.json").exists():
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        for k in META_KEYS:
            if k not in meta:
                err("meta.json", f"missing key {k}")
        for d in meta.get("data", []):
            if not (isinstance(d, dict) and "path" in d and "sha256" in d):
                err("meta.json", "every data entry needs path and sha256")
                continue
            have = recorded_hash(Path(args.root) / d["path"])
            if have is None:
                err("meta.json", f"{d['path']} is neither present nor recorded in {d['path']}.sha256")
            elif have != d["sha256"]:
                err("meta.json", f"{d['path']}: SHA-256 does not match the file or its .sha256 record")
    if (p / "train_log.csv").exists():
        train_log(p / "train_log.csv")
    return []


def eval_rows(path, args):
    rows = read_jsonl(path)
    for n, r in enumerate(rows, 1):
        if r.get("n") != 16 or not isinstance(r.get("c"), int) or not 0 <= r["c"] <= 16 or "task_id" not in r:
            err(f"row {n}", "needs task_id, n = 16 and 0 <= c <= 16")
    ids = [r.get("task_id") for r in rows]
    if len(set(ids)) != len(ids):
        err("file", "duplicate task_id")
    order = split_of(args.tasks_file)
    if order is not None and set(ids) != set(order.get("heldout", [])):
        err("file", f"must hold exactly the {len(order.get('heldout', []))} held-out tasks, found {len(set(ids))}")
    return rows


def pass_at(c, n, k):
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def summary(path, args, models=MODELS):
    rows = [r for r in header(path, ["model", "pass@1", "pass@8"]) if r]
    names = [r[0] for r in rows]
    if sorted(names) != sorted(models):
        err("file", f"models must be exactly {models}, found {names}")
    root = Path(args.root)
    for r in rows:
        name = r[0]
        try:
            p1, p8 = float(r[1]), float(r[2])
        except (IndexError, ValueError):
            err(name, "pass@1 and pass@8 must be numbers")
            continue
        src = root / "data" / "eval" / name / "rollouts.jsonl"
        if not src.is_file():
            err(name, f"{src} not found, so the row cannot be recomputed")
            continue
        counts = {}
        for x in read_jsonl(src):
            rw = x.get("rewards")
            if not isinstance(rw, list) or len(rw) != 16:
                err(name, f"{x.get('task_id')}: needs 16 rewards")
                continue
            if not adapter_matches(x.get("sampler", {}), name):
                err(name, f"{x.get('task_id')}: sampler.adapter is {x.get('sampler', {}).get('adapter')}, not {name}")
            counts[x.get("task_id")] = sum(1 for v in rw if v == 1)
        if not counts:
            continue
        r1 = sum(c / 16 for c in counts.values()) / len(counts)
        r8 = sum(pass_at(c, 16, 8) for c in counts.values()) / len(counts)
        if abs(r1 - p1) > 1e-3 or abs(r8 - p8) > 1e-3:
            err(name, f"table says pass@1 {p1}, pass@8 {p8}; the scored rollouts give {r1:.4f}, {r8:.4f}")
        per = root / "results" / "eval" / f"{name}.jsonl"
        if not per.is_file():
            err(name, f"{per} not found")
            continue
        for x in read_jsonl(per):
            if counts.get(x.get("task_id")) != x.get("c"):
                err(name, f"{per.name}: c of {x.get('task_id')} is {x.get('c')}, the scored rollouts give {counts.get(x.get('task_id'))}")
    return rows


def bonus(path, args):
    return summary(path, args, BONUS)


def kind_of(path):
    p = Path(path)
    if p.is_dir():
        return "adapter"
    name = p.name
    if name == "timing.csv":
        return "timing"
    if name == "train_log.csv":
        return "train_log"
    if name == "summary.csv":
        return "summary"
    if name == "bonus.csv":
        return "bonus"
    if name.startswith("prepass"):
        return "prepass"
    if "pairs" in name:
        return "pairs"
    if "eval" in p.parts and p.suffix == ".jsonl" and "rollouts" not in name and "parts" not in p.parts:
        return "eval"
    return "rollouts"


def shard_arg(text):
    m = re.match(r"^(\d+)/(\d+)$", text)
    if not m or not 1 <= int(m.group(1)) <= int(m.group(2)):
        raise argparse.ArgumentTypeError("use k/N with 1 <= k <= N")
    return int(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser(description="Check files against the interfaces in PLAN.md section 3 (v1.2)")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--kind", choices=["rollouts", "prepass", "pairs", "adapter", "train_log", "timing", "eval", "summary", "bonus"])
    ap.add_argument("--rollouts", help="scored rollout file to check prepass or pairs against")
    ap.add_argument("--lock", help="models/models.lock: every model_sha256 and adapter_sha256 must be listed")
    ap.add_argument("--split", choices=["train", "heldout"], help="the file must hold every task of this split once")
    ap.add_argument("--policy", help="rollouts: every row must come from this policy (base or an adapter name)")
    ap.add_argument("--shard", type=shard_arg, help="with --split: only the tasks of shard k/N")
    ap.add_argument("--tasks-file", default="env/lab/data/tasks.jsonl", help="the lab's task list")
    ap.add_argument("--root", default=".", help="repository root, for adapters/, data/ and results/ paths")
    args = ap.parse_args()
    if args.shard and not args.split:
        ap.error("--shard needs --split")
    bad = 0
    for f in args.files:
        errors.clear()
        if not Path(f).exists():
            bad += 1
            print(f"FAIL {f}: file not found")
            continue
        kind = args.kind or kind_of(f)
        run = {
            "rollouts": rollouts,
            "prepass": prepass,
            "pairs": pairs,
            "adapter": adapter,
            "train_log": lambda f, a: train_log(f),
            "timing": lambda f, a: header(f, TIMING_COLS),
            "eval": eval_rows,
            "summary": summary,
            "bonus": bonus,
        }[kind]
        rows = run(f, args)
        if errors:
            bad += 1
            print(f"FAIL {f} ({kind}): {len(errors)} problems")
            for e in errors[:20]:
                print("  " + e)
        else:
            print(f"OK   {f} ({kind}, {len(rows)} rows)")
    for key, seen in (("prompt_variant", variants), ("mode", modes)):
        if len(seen) > 1:
            bad += 1
            print(f"FAIL rollout files checked together must use one {key} (I2; check A2 and naive measurement files "
                  "in their own call): " + ", ".join(f"{v} in {f}" for v, f in seen.items()))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
