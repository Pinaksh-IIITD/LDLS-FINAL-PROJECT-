# Writes results/bonus/bonus-inputs.sha256 for the cluster jobs from the audited round-2 hashes and the frozen dpo-r2
# files, after checking that the local files, the audit, the sampling script's hash list and dpo-r2's meta all agree.
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])


def sha(path):
    h = hashlib.sha256()
    with open(root / path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


audit = json.loads((root / "results/bonus/gate/audit-r2.json").read_text())
if not audit["pass"] or audit["pairs_count"] == 0:
    sys.exit("audit-r2 did not pass or found no pairs")
listed = {}
for line in (root / "results/bonus/r2-sha256.txt").read_text().splitlines():
    h, p = line.split()
    listed[p] = h
meta = json.loads((root / "adapters/dpo-r2/meta.json").read_text())
want = {
    "data/r2/rollouts.jsonl": audit["rollouts_sha256"],
    "data/r2/pairs.jsonl": audit["pairs_sha256"],
    "adapters/dpo-r2/adapter_model.safetensors": meta["weights_sha256"],
    "adapters/dpo-r2/adapter_config.json": None,
}
lines = []
for path, expected in want.items():
    got = sha(path)
    if expected is not None and got != expected:
        sys.exit(f"{path}: {got} differs from the recorded {expected}")
    if path in listed and listed[path] != got:
        sys.exit(f"{path}: {got} differs from results/bonus/r2-sha256.txt")
    lines.append(f"{got}  {path}")
out = root / "results/bonus/bonus-inputs.sha256"
out.write_text("\n".join(lines) + "\n")
print(out.read_text(), end="")
