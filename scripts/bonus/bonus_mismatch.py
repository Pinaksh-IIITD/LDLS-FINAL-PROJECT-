# Per-token log(pi_old / mu) on the round-2 rollouts: pi_old from the dpo-r2 prepass (bf16 HF with the adapter,
# teacher-forced on the stored tokens), mu from the sampler's behaviour logprobs (Q4_K_M GGUF with the dpo-r2 LoRA).
#   python bonus_mismatch.py ROLLOUTS PREPASS OUT
import json
import math
import sys

rollouts, prepass, out = sys.argv[1:4]
old = {}
for line in open(prepass):
    r = json.loads(line)
    old[r["task_id"]] = r["old_logprobs"]
d = []
for line in open(rollouts):
    r = json.loads(line)
    o = old.pop(r["task_id"])
    if len(o) != len(r["behavior_logprobs"]):
        sys.exit(f"{r['task_id']}: completion counts differ")
    for b, p in zip(r["behavior_logprobs"], o):
        if len(b) != len(p):
            sys.exit(f"{r['task_id']}: token counts differ")
        d.extend(x - y for x, y in zip(p, b))
if old:
    sys.exit("prepass has tasks that the rollouts do not")
n = len(d)
mean = sum(d) / n
std = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
res = {"tokens": n, "mean": mean, "std": std, "mean_abs": sum(abs(x) for x in d) / n,
       "above_log2": sum(x > math.log(2) for x in d) / n, "below_minus_log2": sum(x < -math.log(2) for x in d) / n,
       "max_abs": max(abs(x) for x in d)}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
