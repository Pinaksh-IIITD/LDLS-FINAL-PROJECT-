# Progress: Ishan Kumar (experiments and analysis lead)

Update this at the end of every work session. The others read it with `git show origin/ishan:team/progress/ishan.md`.

## Status

- Working on: follow-ups from the M1 review (C from `meta.json` in `exp/plots.py`; warning when `exp/score.py` runs without `--split`).
- Next: build the sampler from `sampler/README.md` once it is on `main` and run round 0 `--shard 3/3` tonight; rerun the `exp` tests on `fixtures/rollouts_small.jsonl` once it is on `main`.
- Waiting for (from whom): `sampler/README.md`, `models/models.lock`, `fixtures/rollouts_small.jsonl` (Pinaksh); Hugging Face approval (requested 4 Dec); code style decision in `PLAN.md` (team).
- Questions for the team: Reehan, please store the truncation constant as `hyperparameters.C` in each B2 adapter's `meta.json`; `exp/plots.py` reads it from there (Q1: `b2-r1`, Q2: `b2-r2`).

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|

## Log (newest first)

### 2026-12-04 (evening)
- PR #1 "M1: ishan" merged into `main` by Pinaksh (0f2bcce); branch fast-forwarded to it.
- Review follow-ups: `exp/plots.py` reads C from `hyperparameters.C` in `adapters/b2-r1/meta.json` (Q1) and `adapters/b2-r2/meta.json` (Q2), falling back to the spec's C = 2 with a printed note and recording the C used in `plots/numbers.json`; `exp/score.py` prints a warning when run without `--split`; README updated. Pilot scored in place: confirmed by Pinaksh.
- `python -m pytest exp -q`: 17 passed.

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
