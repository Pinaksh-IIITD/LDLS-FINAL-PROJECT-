# Renders every task's prompt with the HF chat template (PLAN.md I1) into sampler/prompts.jsonl, with the HF token IDs.
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "env" / "lab" / "env"))
from sqlkit import load_tasks, render_prompt

hf_dir = sys.argv[1] if len(sys.argv) > 1 else str(root / "models" / "hf")
out = root / "sampler" / "prompts.jsonl"

tok = AutoTokenizer.from_pretrained(hf_dir)
rows = []
for task in load_tasks():
    text = tok.apply_chat_template(render_prompt(task), tokenize=False, add_generation_prompt=True,
                                   date_string="26 Jul 2024")
    ids = tok.apply_chat_template(render_prompt(task), tokenize=True, return_dict=False, add_generation_prompt=True,
                                  date_string="26 Jul 2024")
    if tok(text, add_special_tokens=False)["input_ids"] != ids:
        sys.exit(f"{task['task_id']}: text and token paths of the template disagree")
    rows.append({"task_id": task["task_id"], "split": task["split"], "text": text, "hf_ids": ids})

with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"{len(rows)} prompts -> {out.relative_to(root)}, lengths {min(len(r['hf_ids']) for r in rows)}-{max(len(r['hf_ids']) for r in rows)}")
