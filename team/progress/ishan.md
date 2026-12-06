# Progress: Ishan Kumar (experiments and analysis lead)

Update this at the end of every work session. The others read it with `git show origin/ishan:team/progress/ishan.md`.

## Status

- Working on: round 0. Shard 3/3 sampled and validated (70 tasks, 560 completions).
- Next: score the three parts, calibrate and mine pairs for Reehan by Mon 7 09:00; then Q1 and the `b2-r1` pilot before M2.
- Waiting for (from whom): `data/r0/parts/shard-1.jsonl` (Pinaksh) and `shard-2.jsonl` (Reehan).
- Questions for the team: shard 3/3 alone has 64% of tasks at k = 0 (none at k = 8), above the 60% rule. If the merged round 0 is the same, we decide on a few-shot block or retuned tiers before mining pairs.

## Hand-offs I made

| Date and time | File (drive or repository path) | SHA-256 (first 12) | Rows | For |
|---|---|---|---|---|
| 2026-12-06 15:08 | `data/r0/parts/shard-3.jsonl` (drive `LDLS-Final-Data/data/r0/parts/`) | e7ab47aeca77 | 70 | Ishan (scoring), all |

## Log (newest first)

### 2026-12-06
- Pinaksh's M1 list: merged `origin/main` (`8db2608`); GGUF from the drive, `sha256sum -c models/models.lock` OK; `scripts/build_llamacpp.sh` with `LLAMA_SRC` set to my clean llama.cpp checkout (`77e2db8c`); `python -m pytest exp -q` 17 passed; `tools/chain_check.sh` passed (1 pair; DPO, B2 and naive B2 dry runs 2 steps each), run with a Python 3.12 environment as in `rl/README.md` (torch 2.6.0+cpu, transformers 5.11.0, PEFT 0.22.0, TRL 1.19.0, Bhaskera `3e2af08`). Scoring, calibration and pair mining tried on the fixture for Mon 7.
- Round 0, `--shard 3/3`: `build/bin/sampler --split train --shard 3/3 --n 8 --round 0` (A1, 4 threads, host `rog-strix-g15`), 70 tasks, 560 completions, 18 min 05 s wall (1860 rollouts per hour, 61.6 decode tokens/s). Charger in, performance mode, swap off (`swapoff -a`; `pswpin`/`pswpout` 511/511 before and after, no change). Peak RSS 1,509,488 kB (1.44 GiB). `tools/validate.py --lock models/models.lock --split train --shard 3/3`: OK, 70 rows. SHA-256 `e7ab47aeca770d8c88a7efb0eb1e1ddc41868f79cea865eaf826a486764c05c5`.
- Early look at shard 3/3 alone (scored outside `data/`): mean reward 0.104; k = 0 for 45 of 70 tasks (64%), k = 8 for none.
- Real fixture `fixtures/rollouts_small.jsonl` from `origin/pinaksh` (SHA-256 `869cea053e68`, matches `fixtures/README.md`): `exp/score.py --split train --shard 1/71` gives rewards T01-01 2/8, T09-02 0/8, T18-03 0/8 (mean 0.083, 2 of 3 tasks zero-variance); `exp/mine_pairs.py` gives 1 pair (T01-01, chosen 0, rejected 1; 1 dropped for length). Both outputs pass `tools/validate.py`.
- Sampler from `origin/pinaksh` (`bfaa85b`) built with `LLAMA_SRC` set to my existing llama.cpp checkout (`77e2db8c`, clean): `sampler`, `llama-quantize`, `llama-tokenize`, 2 min 10 s. The `.sh` files in PR #4 are committed without the executable bit, so the build was run as `bash scripts/build_llamacpp.sh` (reported to Pinaksh).

### 2026-12-04 (evening)
- PR #1 "M1: ishan" merged into `main` by Pinaksh (0f2bcce); branch fast-forwarded to it.
- Review follow-ups: `exp/plots.py` reads C from `hyperparameters.C` in `adapters/b2-r1/meta.json` (Q1) and `adapters/b2-r2/meta.json` (Q2), falling back to the spec's C = 2 with a printed note and recording the C used in `plots/numbers.json`; `exp/score.py` prints a warning when run without `--split`; README updated. Pilot scored in place: confirmed by Pinaksh.
- `python -m pytest exp -q`: 17 passed.
- Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct` approved (a test download of `config.json` works).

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
