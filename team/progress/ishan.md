# Progress: Ishan Kumar (experiments and analysis lead)

Update this at the end of every work session. The others read it with `git show origin/ishan:team/progress/ishan.md`.

## Status

- Working on: Thu 3 / Fri 4 boxes that need no new code (done: `env/lab/`, verifier tests, hand-written completions).
- Next: `exp/passk.py`, `exp/score.py`, calibration, pair mining, `exp/eval.py`, plot scripts, once the code style (open item 6) is in `PLAN.md`.
- Waiting for (from whom): code style in `PLAN.md` (Pinaksh); Hugging Face approval for Llama-3.2-1B-Instruct (Meta); `sampler/README.md` and M1 (Pinaksh) for the round-0 shard 3/3 tonight.
- Questions for the team: none.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|

## Log (newest first)

### 2026-12-04
- Merged `origin/main` (d8c36b9, PARAM Rudra set-up; interfaces still v1.2).
- `env/lab/`: the lab kit's `lab/` from `lab.zip`, unchanged, without `__pycache__/` (21 files).
- Verifier tests with `solutions/sql_env.py`: 21/21 passed (Python 3.14).
- Hand-written completions, checked with `reward()` of `solutions/sql_env.py`: T01-01, T09-02 and T18-03, one correct (written differently from the gold query) and one wrong each; 6/6 gave the expected reward (1 for correct, 0 for wrong). Wrong ones: missing batch filter (T01-01), `COUNT` without `DISTINCT` (T09-02), missing year filter (T18-03).
- Logged in to Hugging Face; access to `meta-llama/Llama-3.2-1B-Instruct` not approved yet.

### 2026-12-03
- Brief received.
