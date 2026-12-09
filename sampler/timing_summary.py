# Per-run details of timing runs (results/sampler/timing-runs.json): the sampler's --stats file, the peak RSS from
# /usr/bin/time -v, and token counts from the run's rollouts, so that prefill and decode time can be told apart.
# The first token of every completion comes from the prompt's logits, so decoded tokens = generated - rollouts, and
# decode time = decoded / decode_tok_s. In a batched mode one step decodes one token of every live completion.
# Usage: python sampler/timing_summary.py --run NAME ROLLOUTS STATS TIME [--run ...] [--out FILE]
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def summary(rollouts, stats, time_file):
    rows = [json.loads(line) for line in open(rollouts, encoding="utf-8") if line.strip()]
    s = json.load(open(stats))
    t = open(time_file).read()
    lens = [[len(x) for x in r["token_ids"]] for r in rows]
    generated = sum(map(sum, lens))
    decoded = generated - s["rollouts"]
    decode_s = decoded / s["decode_tok_s"]
    batched = s["mode"] != "naive"
    return {
        "mode": s["mode"],
        "a2": rows[0]["sampler"]["a2"],
        "tasks": s["tasks"],
        "rollouts": s["rollouts"],
        "wall_s": s["wall_s"],
        "rollouts_per_hour": s["rollouts_per_hour"],
        "prefill_tokens_per_task": s["prefill_tokens_per_task"],
        "shared_prefix": s.get("shared_prefix"),
        "decode_tok_s": s["decode_tok_s"],
        "peak_rss_mb": int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", t).group(1)) / 1024,
        "generated": generated,
        "decoded": decoded,
        "decode_s": decode_s,
        "prefill_s": s["wall_s"] - decode_s,
        "steps": sum(max(x) - 1 for x in lens) if batched else decoded,
        "tokens_per_rollout": generated / s["rollouts"],
        "truncated": sum(f == "length" for r in rows for f in r["finish"]) / s["rollouts"],
        "rollouts_sha256": hashlib.sha256(Path(rollouts).read_bytes()).hexdigest(),
        "host": s["host"],
    }


def main():
    ap = argparse.ArgumentParser(description="Token counts and the prefill and decode split of timing runs.")
    ap.add_argument("--run", nargs=4, action="append", required=True, metavar=("NAME", "ROLLOUTS", "STATS", "TIME"))
    ap.add_argument("--out", default=str(ROOT / "results" / "sampler" / "timing-runs.json"))
    args = ap.parse_args()
    out = {name: summary(r, s, t) for name, r, s, t in args.run}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for name, s in out.items():
        print(f"{name}: {s['mode']} {s['rollouts_per_hour']:.1f} rollouts/h, decode {s['decode_s']:.1f} s, "
              f"prefill {s['prefill_s']:.1f} s, {s['tokens_per_rollout']:.1f} tokens per rollout, {s['steps']} steps")


if __name__ == "__main__":
    main()
