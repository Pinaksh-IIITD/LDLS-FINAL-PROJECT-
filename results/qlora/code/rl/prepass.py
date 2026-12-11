# Teacher-forced pi_old and pi_ref logprobs for every stored completion of a scored rollout file (PLAN.md I3).
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl.common import DTYPE, completion_logprobs, load_policy, read_jsonl, revision_of, sha256, tiny_model, write_jsonl


def adapter_hash(adapter, policy):
    meta = json.loads((Path(adapter) / "meta.json").read_text(encoding="utf-8"))
    actual = sha256(Path(adapter) / "adapter_model.safetensors")
    if meta.get("weights_sha256") != actual:
        raise SystemExit(f"{adapter}: adapter_model.safetensors does not match weights_sha256 in meta.json")
    if Path(adapter).name != policy:
        raise SystemExit(f"--policy {policy} but the adapter folder is {Path(adapter).name}")
    return actual


def prepass(rows, model, base_policy):
    out = []
    model.eval()
    with torch.no_grad():
        for row in rows:
            old, mask = completion_logprobs(model, row["prompt_ids"], row["token_ids"])
            if base_policy:
                ref = old
            else:
                with model.disable_adapter():
                    ref, _ = completion_logprobs(model, row["prompt_ids"], row["token_ids"])
            lengths = [len(t) for t in row["token_ids"]]
            out.append({
                "task_id": row["task_id"],
                "old_logprobs": [old[i, :n].tolist() for i, n in enumerate(lengths)],
                "ref_logprobs": [ref[i, :n].tolist() for i, n in enumerate(lengths)],
            })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", required=True, help="scored rollout file, data/r{s}/rollouts.jsonl")
    ap.add_argument("--policy", default="base", help="base, or an adapter name such as b2-r1")
    ap.add_argument("--adapter", help="adapters/{policy} folder; required unless --policy base")
    ap.add_argument("--base", help="local folder of the HF base model (a snapshots/<revision> folder)")
    ap.add_argument("--revision", help="HF revision of --base, if its path does not show it")
    ap.add_argument("--out", help="default: data/r{s}/prepass-{policy}.jsonl next to --rollouts")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="tiny random Llama on CPU")
    ap.add_argument("--qlora", action="store_true", help="NF4 base through Bhaskera (feasibility copy only)")
    args = ap.parse_args(argv)

    if args.policy != "base" and not args.adapter:
        ap.error("--adapter is needed unless --policy base")
    if args.policy == "base" and args.adapter:
        ap.error("--policy base takes no --adapter: name the adapter's policy, such as b2-r1")
    if args.dry_run:
        base, revision, device = tiny_model(), "tiny-random", "cpu"
    else:
        if not args.base:
            ap.error("--base is needed unless --dry-run")
        base, device = args.base, args.device
        revision = args.revision or revision_of(base)
        if not revision:
            ap.error("--revision is needed: --base is not a snapshots/<revision> folder")

    rows = read_jsonl(args.rollouts)
    if not rows:
        raise SystemExit(f"{args.rollouts} has no rows")
    out_path = Path(args.out) if args.out else Path(args.rollouts).parent / f"prepass-{args.policy}.jsonl"
    weights = None if args.policy == "base" else adapter_hash(args.adapter, args.policy)

    model = load_policy(base, args.adapter, device, quant="qlora" if args.qlora else "none")
    t0 = time.perf_counter()
    result = prepass(rows, model, args.policy == "base")
    secs = time.perf_counter() - t0
    meta = {
        "policy": args.policy,
        "weights_sha256": weights,
        "rollouts": str(args.rollouts),
        "rollouts_sha256": sha256(args.rollouts),
        "dtype": DTYPE,
        "quantization": "nf4-qlora" if args.qlora else "none",
        "hf_revision": revision,
        "job_id": os.environ.get("SLURM_JOB_ID", "dry-run" if args.dry_run else "local"),
    }
    for r in result:
        r["meta"] = meta
    write_jsonl(out_path, result)
    tokens = sum(len(x) for r in result for x in r["old_logprobs"])
    print(f"wrote {out_path}: {len(result)} tasks, {tokens} tokens, policy {args.policy}, device {device}")
    print(f"TIMING prepass {secs:.2f} s for {tokens} tokens = {tokens / secs:.0f} tokens/s", flush=True)
    if device.startswith("cuda"):
        print(f"MEMORY peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    return out_path


if __name__ == "__main__":
    main()
