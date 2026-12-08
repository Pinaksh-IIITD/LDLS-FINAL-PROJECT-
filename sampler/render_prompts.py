# Renders every task's prompt with the HF chat template (PLAN.md I1) into sampler/prompts.jsonl, with the HF token IDs.
# --variant fewshot adds three hand-written examples after the schema and writes sampler/prompts-fewshot.jsonl.
import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "env" / "lab" / "env"))
from sqlkit import load_tasks, render_prompt

EXAMPLES = [
    ("Which building is the Mathematics department in?",
     "SELECT building FROM departments WHERE name = 'Mathematics'"),
    ("List the names of the Professors who taught at least one offering in the Monsoon 2022 semester. List each name once.",
     "SELECT DISTINCT f.name FROM faculty f JOIN offerings o ON f.fac_id = o.fac_id "
     "WHERE f.designation = 'Professor' AND o.semester = 'Monsoon' AND o.year = 2022"),
    ("How many courses does each department offer? Give the department code and the count.",
     "SELECT d.code, COUNT(*) FROM departments d JOIN courses c ON c.dept_id = d.dept_id GROUP BY d.dept_id"),
]


def fewshot(messages):
    block = "\n\n".join(f"Question: {q}\n```sql\n{s}\n```" for q, s in EXAMPLES)
    user = messages[1]["content"]
    head, tail = user.split("\n\nQuestion: ", 1)
    note = "Examples (use only the tables the question needs):"
    return [messages[0], {"role": "user", "content": f"{head}\n\n{note}\n\n{block}\n\nQuestion: {tail}"}]


ap = argparse.ArgumentParser()
ap.add_argument("hf_dir", nargs="?", default=str(root / "models" / "hf"))
ap.add_argument("--variant", default="base", choices=["base", "fewshot"])
args = ap.parse_args()
out = root / "sampler" / ("prompts.jsonl" if args.variant == "base" else f"prompts-{args.variant}.jsonl")

tok = AutoTokenizer.from_pretrained(args.hf_dir)
rows = []
for task in load_tasks():
    messages = render_prompt(task)
    if args.variant == "fewshot":
        messages = fewshot(messages)
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024")
    ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True,
                                  date_string="26 Jul 2024")
    if tok(text, add_special_tokens=False)["input_ids"] != ids:
        sys.exit(f"{task['task_id']}: text and token paths of the template disagree")
    rows.append({"task_id": task["task_id"], "split": task["split"], "prompt_variant": args.variant,
                 "text": text, "hf_ids": ids})

with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"{len(rows)} prompts -> {out.relative_to(root)}, lengths {min(len(r['hf_ids']) for r in rows)}-{max(len(r['hf_ids']) for r in rows)}")
