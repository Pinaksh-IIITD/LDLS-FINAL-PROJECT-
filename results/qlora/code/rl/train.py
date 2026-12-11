# LoRA training with DPO, B2 or naive B2 on stored rollouts; writes adapters/{name}/ (PLAN.md I5, I6).
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl.common import (DTYPE, LORA, TARGETS, completion_logprobs, git_commit, load_policy, pad, read_jsonl,
                       revision_of, sha256, tiny_model)
from rl.losses import b2_loss, dpo_loss, group_advantages, is_mixed, sequence_logprob

DPO_COLS = ["step", "loss", "margin", "accuracy", "lr"]
B2_COLS = ["step", "loss", "pg_loss", "kl", "clip_frac", "mean_w", "trunc_frac", "lr"]
DEFAULTS = {"dpo": {"lr": 5e-6, "batch": 8}, "b2": {"lr": 1e-5, "batch": 4}, "naive_b2": {"lr": 1e-5, "batch": 4}}
RHO_LIMIT = 1e-2


def load_rounds(rollout_paths, prepass_paths):
    if len(rollout_paths) != len(prepass_paths):
        raise SystemExit("give one --prepass file for each --rollouts file, in the same order")
    if len({sha256(p) for p in rollout_paths}) < len(rollout_paths):
        raise SystemExit("two --rollouts files are identical: fresh and stale data must be different files")
    rounds = []
    for rpath, ppath in zip(rollout_paths, prepass_paths):
        rows = read_jsonl(rpath)
        pre = {r["task_id"]: r for r in read_jsonl(ppath)}
        if not pre:
            raise SystemExit(f"{ppath} has no rows")
        meta = next(iter(pre.values()))["meta"]
        if meta["rollouts_sha256"] != sha256(rpath):
            raise SystemExit(f"{ppath} was computed from another rollout file than {rpath}")
        for r in rows:
            if "rewards" not in r:
                raise SystemExit(f"{rpath}: task {r['task_id']} has no rewards; score the file first")
            p = pre.get(r["task_id"])
            if p is None:
                raise SystemExit(f"{ppath}: no row for task {r['task_id']}")
            if [len(x) for x in p["old_logprobs"]] != [len(x) for x in r["token_ids"]]:
                raise SystemExit(f"{ppath}: logprob lengths differ from token_ids for task {r['task_id']}")
            r["old_logprobs"], r["ref_logprobs"] = p["old_logprobs"], p["ref_logprobs"]
        rounds.append({"rows": rows, "rollouts": rpath, "prepass": ppath, "policy": meta["policy"]})
    return rounds


def dpo_items(rounds, pair_paths):
    if len(pair_paths) != len(rounds):
        raise SystemExit("give one --pairs file for each --rollouts file, in the same order")
    items = []
    for n, (rnd, ppath) in enumerate(zip(rounds, pair_paths)):
        rows = {r["task_id"]: r for r in rnd["rows"]}
        for pair in read_jsonl(ppath):
            r = rows[pair["task_id"]]
            c, j = pair["chosen_idx"], pair["rejected_idx"]
            if not (r["rewards"][c] == 1 and r["rewards"][j] == 0):
                raise SystemExit(f"{ppath}: pair for {pair['task_id']} is not chosen = 1, rejected = 0")
            items.append({"prompt_ids": r["prompt_ids"], "token_ids": [r["token_ids"][c], r["token_ids"][j]],
                          "ref": [sum(r["ref_logprobs"][c]), sum(r["ref_logprobs"][j])],
                          "keys": [(n, pair["task_id"], c), (n, pair["task_id"], j)]})
    return items


def b2_items(rounds):
    items = []
    for rnd in rounds:
        for r in rnd["rows"]:
            if is_mixed(r["rewards"]):
                items.append({"prompt_ids": r["prompt_ids"], "token_ids": r["token_ids"],
                              "behavior": r["behavior_logprobs"], "old": r["old_logprobs"],
                              "ref": r["ref_logprobs"], "adv": group_advantages(r["rewards"])})
    return items


def dpo_step(model, batch, args):
    total = {"loss": 0.0, "margin": 0.0, "accuracy": 0.0}
    for item in batch:
        logp, mask = completion_logprobs(model, item["prompt_ids"], item["token_ids"])
        seq = sequence_logprob(logp, mask)
        ref = torch.tensor(item["ref"], device=seq.device)
        loss, margin, accuracy = dpo_loss(seq[0:1], seq[1:2], ref[0:1], ref[1:2], beta=args.beta)
        (loss / len(batch)).backward()
        total["loss"] += loss.item() / len(batch)
        total["margin"] += margin.item() / len(batch)
        total["accuracy"] += accuracy.item() / len(batch)
    return total


def b2_step(model, batch, args, naive):
    n_tokens = sum(len(t) for item in batch for t in item["token_ids"])
    sums = {"pg": 0.0, "kl": 0.0, "clipped": 0, "w": 0.0, "truncated": 0, "tokens": 0, "max_abs_log_ratio": 0.0}
    for item in batch:
        logp, mask = completion_logprobs(model, item["prompt_ids"], item["token_ids"])
        n = mask.shape[1]
        old, behavior, ref = (pad(item[k], n, logp.device) for k in ("old", "behavior", "ref"))
        loss, stats = b2_loss(logp, old, behavior, ref, item["adv"].to(logp.device), mask, n_tokens,
                              clip=args.clip, cap=args.cap, beta=args.beta, naive=naive)
        loss.backward()
        for k, v in stats.items():
            sums[k] = max(sums[k], v) if k == "max_abs_log_ratio" else sums[k] + v
    pg, kl = sums["pg"] / n_tokens, sums["kl"] / n_tokens
    return {"loss": pg + args.beta * kl, "pg_loss": pg, "kl": kl, "clip_frac": sums["clipped"] / n_tokens,
            "mean_w": sums["w"] / n_tokens, "trunc_frac": sums["truncated"] / n_tokens,
            "max_abs_log_ratio": sums["max_abs_log_ratio"]}


def batch_for(step, items, size, seed):
    per_pass = (len(items) + size - 1) // size
    k, i = divmod(step - 1, per_pass)
    order = list(range(len(items)))
    random.Random(seed + k).shuffle(order)
    return [items[j] for j in order[i * size:(i + 1) * size]], per_pass


def save_checkpoint(path, model, optimizer, scheduler, step, inputs):
    path.mkdir(parents=True, exist_ok=True)
    state = {"lora": {k: v for k, v in model.state_dict().items() if "lora_" in k},
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step,
             "inputs": inputs}
    torch.save(state, path / "last.pt.tmp")
    (path / "last.pt.tmp").replace(path / "last.pt")


def save_adapter(out, model, base_name, revision):
    model.save_pretrained(out)
    (out / "README.md").unlink(missing_ok=True)
    config_path = out / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["base_model_name_or_path"], config["revision"] = base_name, revision
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    return sha256(out / "adapter_model.safetensors")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", required=True, choices=["dpo", "b2", "naive_b2"])
    ap.add_argument("--out", required=True, help="adapters/{name}")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--rollouts", nargs="+", required=True, help="scored rollout files (fresh first)")
    ap.add_argument("--prepass", nargs="+", required=True, help="prepass file for each rollout file")
    ap.add_argument("--pairs", nargs="+", help="pairs file for each rollout file (dpo only)")
    ap.add_argument("--init-adapter", help="adapter folder to continue from (round 2)")
    ap.add_argument("--base", help="local folder of the HF base model (a snapshots/<revision> folder)")
    ap.add_argument("--revision", help="HF revision of --base, if its path does not show it")
    ap.add_argument("--hf-repo", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--batch", type=int, help="pairs (dpo) or groups (b2) per optimizer step")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--beta", type=float, help="default 0.1 for dpo, 0.02 for b2")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--cap", type=float, default=2.0)
    ap.add_argument("--lora-dropout", type=float, default=LORA["dropout"])
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="tiny random Llama on CPU, 2 steps unless --max-steps")
    ap.add_argument("--qlora", action="store_true", help="NF4 base through Bhaskera (feasibility copy only)")
    args = ap.parse_args(argv)

    args.lr = args.lr if args.lr is not None else DEFAULTS[args.loss]["lr"]
    args.batch = args.batch or DEFAULTS[args.loss]["batch"]
    args.beta = args.beta if args.beta is not None else (0.1 if args.loss == "dpo" else 0.02)
    if args.dry_run:
        base, revision, base_name, device = tiny_model(), "tiny-random", "tiny-random-llama", "cpu"
        args.max_steps = args.max_steps or 2
    else:
        if not args.base:
            ap.error("--base is needed unless --dry-run")
        base, base_name, device = args.base, args.hf_repo, args.device
        revision = args.revision or revision_of(base)
        if not revision:
            ap.error("--revision is needed: --base is not a snapshots/<revision> folder")
    if args.loss == "dpo" and not args.pairs:
        ap.error("--pairs is needed for dpo")
    torch.manual_seed(args.seed)

    rounds = load_rounds(args.rollouts, args.prepass)
    naive = args.loss == "naive_b2"
    if args.loss == "dpo":
        items = dpo_items(rounds, args.pairs)
        if not items:
            raise SystemExit("nothing to learn from: the pairs files hold no pair")
        used = {"pairs": len(items), "completions": len({k for i in items for k in i["keys"]})}
    else:
        items = b2_items(rounds)
        if not items:
            raise SystemExit("nothing to learn from: no task has mixed rewards")
        used = {"groups": len(items), "completions": sum(len(i["token_ids"]) for i in items)}
    print(f"{args.loss}: learning from {used}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_policy(base, args.init_adapter, device, args.lora_dropout, quant="qlora" if args.qlora else "none")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup))
    per_pass = (len(items) + args.batch - 1) // args.batch
    total_steps = args.max_steps or args.passes * per_pass

    cols = DPO_COLS if args.loss == "dpo" else B2_COLS
    log_path, ckpt = out / "train_log.csv", out / "checkpoints"
    data = sorted(set(args.rollouts + args.prepass + (args.pairs or [])))
    inputs = sorted(sha256(p) for p in data)
    if args.init_adapter:
        inputs.append(sha256(Path(args.init_adapter) / "adapter_model.safetensors"))
    start = 0
    if args.resume and (ckpt / "last.pt").exists():
        state = torch.load(ckpt / "last.pt", map_location=device)
        if state.get("inputs") != inputs:
            raise SystemExit(f"{ckpt / 'last.pt'} was made from other input files; start again without --resume")
        model.load_state_dict(state["lora"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["step"]
        with open(log_path, newline="", encoding="utf-8") as f:
            kept = [r for r in csv.reader(f)][1:start + 1]
    else:
        kept = []
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([cols] + kept)
    print(f"steps {start + 1}..{total_steps}, {per_pass} per pass, batch {args.batch}, lr {args.lr}, device {device}")

    for step in range(start + 1, total_steps + 1):
        t0 = time.perf_counter()
        batch, _ = batch_for(step, items, args.batch, args.seed)
        lr = scheduler.get_last_lr()[0]
        row = dpo_step(model, batch, args) if args.loss == "dpo" else b2_step(model, batch, args, naive)
        if step == 1 and args.loss == "b2" and row["max_abs_log_ratio"] > RHO_LIMIT:
            raise SystemExit(f"|log rho| = {row['max_abs_log_ratio']:.3g} before the first update: "
                             "pi_old and pi_theta are not computed the same way")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
        loss_value = float(row["loss"])
        ratio = f" max_abs_log_ratio {row['max_abs_log_ratio']:.4g}" if "max_abs_log_ratio" in row else ""
        print(f"CHECK step {step} loss {loss_value:.6g} grad_norm {grad_norm:.6g}{ratio}", flush=True)
        if not (math.isfinite(grad_norm) and math.isfinite(loss_value)):
            raise SystemExit(f"non-finite loss or gradient norm at step {step}")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        row.update(step=step, lr=lr)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        print(f"TIMING step {step} {time.perf_counter() - t0:.3f} s", flush=True)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerow([f"{row[c]:.6g}" if c != "step" else step for c in cols])
        print(" ".join(f"{c}={row[c]:.4g}" for c in cols if c in row))
        if step % args.save_every == 0 or step == total_steps:
            save_checkpoint(ckpt, model, optimizer, scheduler, step, inputs)

    weights = save_adapter(out, model, base_name, revision)
    meta = {
        "hf_revision": revision,
        "round": args.round,
        "loss": args.loss,
        "hyperparameters": {
            "lr": args.lr, "warmup_steps": args.warmup, "schedule": "linear warm-up, then constant",
            "batch": args.batch, "batch_unit": "pairs" if args.loss == "dpo" else "groups of G completions",
            "passes": args.passes, "max_steps": args.max_steps, "steps": total_steps, "beta": args.beta,
            "epsilon": None if args.loss == "dpo" else args.clip,
            "C": args.cap if args.loss == "b2" else None,
            "advantage": None if args.loss == "dpo" else "(r - mean r) / (population std r + 1e-6); zero-variance groups dropped",
            "normalisation": "mean over pairs" if args.loss == "dpo" else "sum over tokens / tokens of kept completions, for both the policy-gradient and the KL term",
            "kl": None if args.loss == "dpo" else "k3 = kappa - 1 - log kappa, kappa = pi_ref / pi_theta per token",
            "naive": "w = 1, pi_old = mu" if naive else None,
            "dpo_reference": "base (ref_logprobs of the prepass, I3)" if args.loss == "dpo" else None,
            "lora_r": LORA["r"], "lora_alpha": LORA["alpha"], "lora_dropout": args.lora_dropout,
            "lora_targets": TARGETS, "dtype": DTYPE, "quantization": "nf4-qlora" if args.qlora else "none",
            "optimizer": "AdamW, weight decay 0",
            "grad_clip": args.grad_clip, "seed": args.seed, "init_adapter": args.init_adapter,
        },
        "data": [{"path": p, "sha256": sha256(p)} for p in data],
        "used": used,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu",
        "git_commit": git_commit(),
        "weights_sha256": weights,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}: {total_steps} steps, weights {weights[:12]}")
    if device.startswith("cuda"):
        print(f"MEMORY peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    return out


if __name__ == "__main__":
    main()
