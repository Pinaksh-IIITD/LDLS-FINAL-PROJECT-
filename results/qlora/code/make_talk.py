# Writes the talk candidate (candidates/c3-talk/talk/status.tex and talk_numbers.py) from the repository's versions:
# the QLoRA sentences state the verified results through \tk macros that talk_numbers.py generates from
# results/qlora/qlora.csv, and talk_numbers.py stops when the number of measurable differences no longer fits.
# The verdict sentence is chosen from the results file; the slide and the script take the same sentences.
#   python3 make_talk.py RESULTS_CSV
import csv
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
P = (here.parent.parent / "The Final Project").resolve()
out = here / "candidates" / "c3-talk" / "talk"
out.mkdir(parents=True, exist_ok=True)
rows = {r["model"]: r for r in csv.DictReader(open(sys.argv[1]))}
names = {"b2-r1-nf4": "B2", "dpo-r1-nf4": "DPO", "naive-r1-nf4": "naive B2"}
order = [m for m in ("b2-r1-nf4", "dpo-r1-nf4", "naive-r1-nf4") if m in rows]
missing = [names[m] for m in names if m not in rows]
measurable = [m for m in order if abs(float(rows[m]["diff_pass@1"])) > 2 * float(rows[m]["se"])]


def k(m, field):
    return rf"\tk{{qlora.{m}.{field}}}"


pairs = ", ".join(f"{names[m]} {k(m, 'pass1')} against {k(m, 'bf16.pass1')}" for m in order)
if not measurable:
    verdict = "No difference is larger than two standard errors."
else:
    sign = {m: "drop" if float(rows[m]["diff_pass@1"]) < 0 else "gain" for m in measurable}
    listed = " and ".join(f"the {names[m]} {sign[m]}" for m in measurable)
    verdict = ("Only " if len(measurable) < len(order) else "") + listed + (
        " is" if len(measurable) == 1 else " are") + " larger than two standard errors."
    verdict = verdict[0].upper() + verdict[1:]
stage = (f"Following the professor's guidance, on 11 December we trained the three round-1 runs again on an NF4 base, with "
         f"the same data, settings and evaluation. Held-out pass@1, NF4 against bf16: {pairs}. {verdict}")
if missing:
    stage += f" {' and '.join(missing)} {'was' if len(missing) == 1 else 'were'} trained but not evaluated before our cut-off."
new = {
    "qloraTitle": "Supplementary: QLoRA in round 1, a separate comparison",
    "qloraStage": stage,
    "qloraPolicy": "A new NF4 prepass gave the B2 old policy and the DPO and KL references; data, pairs and settings stayed the same.",
    "qloraEval": r"Each adapter was converted and evaluated on the Q4\_K\_M CPU path like the main runs. C5 is not met: at most \tk{qlora.c5.ident.max} of \sm{c5.prompts} greedy outputs were identical, as for the main adapters.",
}
s = (P / "talk" / "status.tex").read_text()
for name, text in new.items():
    pat = re.compile(r"\\newcommand\{\\" + name + r"\}\{.*\}\n")
    assert len(pat.findall(s)) == 1, name
    s = pat.sub(lambda _: "\\newcommand{\\" + name + "}{" + text + "}\n", s)
old = "%   QLoRA: LDLS-PROJECT/qlora-feasibility/results/bench-820680/ and the gpu_budget.csv row of job 820680 (the GPU\n%   feasibility test passed); no QLoRA training run exists."
assert s.count(old) == 1
s = s.replace(old, "%   QLoRA (updated 11 Dec): results/qlora/ (README.md, qlora.csv, c5/, checks/) for the round-1 runs b2-r1-nf4,\n"
                   "%   dpo-r1-nf4 and naive-r1-nf4; the gpu_budget.csv rows of jobs 820680 and 820739-820742.")
(out / "status.tex").write_text(s)
t = (P / "talk" / "talk_numbers.py").read_text()
pk = (here / "talk_numbers.qlora.py").read_text()
pk = pk.replace("QLORA_MEASURABLE = None", f"QLORA_MEASURABLE = {len(measurable)}")
assert f"QLORA_MEASURABLE = {len(measurable)}" in pk and pk != t
(out / "talk_numbers.py").write_text(pk)
print("measurable:", [names[m] for m in measurable], "| missing:", missing)
print(stage)
