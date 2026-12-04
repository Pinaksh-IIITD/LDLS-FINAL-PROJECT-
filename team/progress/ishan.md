# Progress: Ishan Kumar (experiments and analysis lead)

Update this at the end of every work session. The others read it with `git show origin/ishan:team/progress/ishan.md`.

## Status

- Working on: M1 pull request "M1: ishan" (`env/lab/`, `exp/` scripts and tests).
- Next: build the sampler from `sampler/README.md` after M1 and run round 0 `--shard 3/3` tonight; rerun the `exp` tests on `fixtures/rollouts_small.jsonl` once it is on `main` and check it gives at least one DPO pair.
- Waiting for (from whom): `sampler/README.md`, `models/models.lock`, `fixtures/rollouts_small.jsonl` (Pinaksh); Hugging Face approval for Llama-3.2-1B-Instruct (Meta); code style decision in `PLAN.md` (team).
- Questions for the team: (1) `fixtures/synthetic_rollouts.jsonl` gives no DPO pair with the lab settings (all 3 candidate pairs fail the 1.5 length ratio; the lab's own `mine_pairs.py` agrees), so DPO tests cannot use pairs mined from it. (2) Pilot files: `data/r1/pilot/{policy}.jsonl` is both the raw sampler output and the scored file; I score it in place and keep the raw copy on the drive.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|

## Log (newest first)

### 2026-12-04 (afternoon)
- Merged `origin/main` (8e7db89: bf16 LoRA, Bhaskera route, PARAM Rudra main GPU; interfaces still v1.2).
- Code style until the kickoff decides: simple names, plain functions, one short header comment per file, a pytest smoke test for every script.
- `exp/passk.py` (unbiased pass@k, checked against a brute-force count), `exp/score.py` (part checks, join, rewards; `--split`/`--shard` as in `tools/validate.py`), `exp/calibrate.sh` (wraps the lab's `calibrate.py`), `exp/mine_pairs.py` (lab pairing plus `chosen_idx`/`rejected_idx`, deterministic tie order), `exp/eval.py` (I8 files and the seven-row summary), `exp/plots.py` (all six required plots, `plots/numbers.json`, `plots/pass_table.tex`), `exp/README.md`.
- `python -m pytest exp -q`: 17 passed. Outputs pass `tools/validate.py` (scored rollouts, pairs, eval files and summary).

### 2026-12-04
- Merged `origin/main` (d8c36b9, PARAM Rudra set-up; interfaces still v1.2).
- `env/lab/`: the lab kit's `lab/` from `lab.zip`, unchanged, without `__pycache__/` (21 files).
- Verifier tests with `solutions/sql_env.py`: 21/21 passed (Python 3.14).
- Hand-written completions, checked with `reward()` of `solutions/sql_env.py`: T01-01, T09-02 and T18-03, one correct (written differently from the gold query) and one wrong each; 6/6 gave the expected reward (1 for correct, 0 for wrong). Wrong ones: missing batch filter (T01-01), `COUNT` without `DISTINCT` (T09-02), missing year filter (T18-03).
- Logged in to Hugging Face; access to `meta-llama/Llama-3.2-1B-Instruct` not approved yet.

### 2026-12-03
- Brief received.
