# Gate B: a fresh dpo-r2 sample of held-out shard 1/40 must equal the stored evaluation row token for token.
import json
import sys

new = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
old = {r["task_id"]: r for r in (json.loads(x) for x in open(sys.argv[2]) if x.strip())}
out = {"rows": len(new), "checked": []}
ok = True
for r in new:
    o = old[r["task_id"]]
    same = {k: r[k] == o[k] for k in ("prompt_ids", "token_ids", "behavior_logprobs", "finish", "completions")}
    keys = ("model_sha256", "adapter", "adapter_sha256", "temperature", "top_k", "top_p", "min_p", "repeat_penalty",
            "G", "max_tokens", "round", "seed", "mode", "a2", "prompt_variant", "threads", "host")
    sampler_same = {k: r["sampler"][k] == o["sampler"][k] for k in keys}
    max_lp = max(abs(a - b) for x, y in zip(r["behavior_logprobs"], o["behavior_logprobs"]) for a, b in zip(x, y))
    out["checked"].append({"task_id": r["task_id"], "same": same, "sampler_same": sampler_same,
                           "max_abs_logprob_diff": max_lp, "tokens": sum(len(t) for t in r["token_ids"]),
                           "new_commit": r["sampler"]["git_commit"], "stored_commit": o["sampler"]["git_commit"]})
    ok = ok and all(same.values()) and all(sampler_same.values())
out["pass"] = ok
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
