# How we work: Final Project team rules

Team: **Pinaksh Kumar** (MT25075, inference lead and integrator), **Reehan Sarmah** (MT25036, RL lead), **Ishan Kumar** (MT25069, experiments and analysis lead).
Deadline: **Thu 10 Dec 2026, 23:59 IST** (internal freeze 20:00). Evaluation includes a viva.

Read in this order: `team/WORKFLOW.md` (the order of work from today to submission), `PLAN.md` (decisions, frozen interfaces, schedule), this file, then your own brief (`team/pinaksh.md`, `team/reehan.md` or `team/ishan.md`). `MERGE.md` says how our parts are joined, `REVIEW.md` how the final repository and zip are checked, and `VIVA.md` lists the questions every one of us must be able to answer.

## 1. The five rules that keep us in sync

1. **Work only in your own paths** (table in section 2). Shared files are changed only by their owner.
2. **The interfaces in `PLAN.md` section 3 are frozen.** Never change a file path, key, unit or meaning on your own. Use the change procedure in section 5.
3. **Never re-tokenize text.** Every stage uses the stored `prompt_ids` and `token_ids`. The sampling settings in `PLAN.md` section 1 never change.
4. **Write down every hand-off.** A file you give to someone is announced in the team chat and recorded in your progress log, with its SHA-256 (section 4).
5. **Update your progress log at the end of every work session**, and push your branch (section 3).

## 2. Who owns which path

The git hooks in the setup refuse a commit on your branch that touches a path you do not own.

| Path | Owner | Notes |
|---|---|---|
| `sampler/` | Pinaksh | C++ rollout driver, naive mode, A2 option, timing harness, `sampler/README.md` (rerun steps) |
| `models/`, `scripts/` | Pinaksh | Download at a pinned revision, convert, quantize; `models/models.lock` (SHA-256 of every model file); llama.cpp build script; adapter conversion |
| `checks/` | Pinaksh | I1 template check, C1 rescoring, C5 round trip |
| `tools/` | Pinaksh | `tools/validate.py` (checks any file against interfaces I2–I8); export helpers |
| `fixtures/` | Pinaksh | Small shared test files (`synthetic_rollouts.jsonl` now, `rollouts_small.jsonl` from the real sampler on Fri 4) |
| `results/timing.csv`, `results/c1/`, `results/c5/` | Pinaksh | Part A timings, C1 and C5 outputs |
| `results/bonus/` | Pinaksh | Bonus third round: gate checks, pre-registration, cluster logs, evaluation summary (integration record; the steps use the owners' code) |
| `results/qlora/` | Pinaksh | Separate QLoRA round-1 comparison of 11 Dec: pre-registration, code as run, cluster logs, NF4 prepass, adapter records, conversion, C5 and held-out evaluation (not part of the main results) |
| `report/sections/sampler.tex` | Pinaksh | Part A, C1, C5, analysis Q4 |
| `rl/` | Reehan | `losses.py`, `prepass.py`, `train.py`, job scripts, `rl/tests/` (C2, C3, C4), `rl/README.md` |
| `gpu_budget.csv` | Reehan | One row per GPU job, failed ones included |
| `adapters/` | Reehan | Per adapter: `adapter_config.json`, `meta.json`, `train_log.csv` (the weights go to the shared drive, with their hash in `meta.json`) |
| `data/r*/prepass-*.jsonl` | Reehan | I3 files, one per scored rollout file and policy (`PLAN.md` I3 lists the four) |
| `report/sections/rl.tex` | Reehan | Part B, C2–C4, both training rounds, Q5, GPU budget |
| `env/` | Ishan | The lab kit copied unchanged as `env/lab/` (without `out/`, caches or hidden folders) |
| `exp/` | Ishan | Scoring, calibration, pair mining, evaluation, analysis scripts, `exp/README.md` |
| `data/` (all other files) | Ishan | Scored rollouts, pairs, calibration outputs, scored evaluation rollouts |
| `results/eval/` | Ishan | I8 files |
| `plots/`, `report/` (other files), `talk/` | Ishan | All plots, report assembly, slides |
| `README.md` | Ishan | Top-level rerun guide, assembled from the three folder READMEs; reviewed by Pinaksh |
| `PLAN.md`, `.gitignore`, `.gitattributes`, `team/README.md`, `team/MERGE.md`, `team/REVIEW.md`, `team/VIVA.md`, `team/WORKFLOW.md` | Pinaksh | Shared files; others propose changes in the team chat |
| `team/<name>.md`, `team/progress/<name>.md` | Each member | Your own brief (tick your boxes) and your own progress log |

From 6 Dec 2026 (night), Pinaksh also holds Ishan's paths (`PLAN.md` section 2); Reehan's paths stay his.

**Which data files get committed, and by whom.** The last stage that writes a file commits it. The sampler's raw rollouts go only to the shared drive; Ishan commits the scored `data/r{n}/rollouts.jsonl`, `data/r1/pilot/*.jsonl` and `data/eval/{model}/rollouts.jsonl`. Files over 20 MB are never committed: their SHA-256 goes into a `*.sha256` file next to where they would be.

## 3. Git: one repository, one branch each

- One private GitHub repository, owned by Pinaksh; Reehan and Ishan are collaborators.
- Branches: `main` (integration only), and `pinaksh`, `reehan`, `ishan`. Work and commit only on your own branch, from your own GitHub account (`git config user.name` and `user.email` set to your own). Our commit history is the record of who did what.
- Commit small, working steps with a plain message that says what changed ("rl: add k3 KL estimator and C4 test"). No co-author lines, no tool names in messages.
- Push your branch at the end of every work session, even if the work is unfinished. It is our backup, and it lets the others read your progress log.
- Nobody force-pushes, rebases `main`, or commits on `main` directly except Pinaksh when merging (see `MERGE.md`).
- Our parts join at four checkpoints (`MERGE.md`): **M1 Fri 4 Dec 20:00**, **M2 Sun 6 Dec 18:00**, **M3 Mon 7 Dec 20:00**, **M4 (final) Thu 10 Dec 14:00**. Because no two people own the same path, these merges have no conflicts. After each checkpoint, merge `main` into your branch (`git merge origin/main`).

## 4. Data hand-offs

Large files (models, adapters, rollouts before scoring) travel through the shared drive folder **`LDLS-Final-Data/`**, which mirrors the repository paths (`models/`, `data/r0/`, `adapters/dpo-r1/`, …).

For every hand-off:
1. Run `python tools/validate.py <file>` (once it is on `main`) and fix any error before sending.
2. Upload, and compute `sha256sum <file>`.
3. Post in the team chat: path, SHA-256 (first 12 characters are enough in chat), number of rows, what it is for.
4. Add a row to the "Hand-offs I made" table in your progress log.

The receiver checks the SHA-256 before using the file. Every GGUF used for sampling (the base, each adapter GGUF, any merged fallback) is listed in `models/models.lock` (`PLAN.md` I9), and every rollout comes from the same llama.cpp build (b12286). Before every sampling run, check the files you have: `sha256sum -c --ignore-missing models/models.lock`.

In the "Receiver checks" column, `validate` means `python tools/validate.py`, and `LOCK` means `--lock models/models.lock`.

| Hand-off | Files | From → to | Receiver checks | Due |
|---|---|---|---|---|
| Base GGUF and lock | `models/llama-3.2-1b-instruct-Q4_K_M.gguf`, `models/models.lock` | Pinaksh → both | `sha256sum -c --ignore-missing models/models.lock` | Sun 6 morning |
| 3 real tasks from the sampler | `fixtures/rollouts_small.jsonl` (`--split train --shard k/71`, k in `fixtures/README.md`) | Pinaksh → both | `validate fixtures/rollouts_small.jsonl LOCK --split train --shard k/71` | Sun 6, M1 |
| Sampler build steps | `sampler/README.md` | Pinaksh → both | Builds and runs on your laptop | Sun 6, M1 |
| Raw round-0 parts | `data/r0/parts/shard-{1,2,3}.jsonl` | each laptop → Ishan | `validate <part> LOCK --split train --shard k/3` | Sun 6 evening |
| Scored round-0 rollouts and pairs | `data/r0/rollouts.jsonl`, `data/r0/pairs.jsonl` | Ishan → Reehan | `validate data/r0/rollouts.jsonl LOCK --split train`; `validate data/r0/pairs.jsonl --rollouts data/r0/rollouts.jsonl` | Mon 7, 09:00 |
| Prepass 1 | `data/r0/prepass-base.jsonl` | Reehan → Ishan | `validate data/r0/prepass-base.jsonl --rollouts data/r0/rollouts.jsonl` | Mon 7 morning |
| Round-1 adapters | `adapters/{dpo-r1,b2-r1,naive-r1}/`, weights on the drive | Reehan → Pinaksh | `validate adapters/<name>`; `sha256sum` of the weights equals `weights_sha256` | Mon 7 midday |
| Adapter GGUFs | `adapters/<name>.gguf`, new lines in `models/models.lock` | Pinaksh → both | `sha256sum -c --ignore-missing models/models.lock` | Mon 7 afternoon |
| Pilot and round-1 choice | `data/r1/pilot/{dpo-r1,b2-r1}.jsonl` | Pinaksh and Ishan → Ishan scores → team | `validate <file> LOCK --split train --shard 1/7` | Mon 7, before M2 |
| Raw round-1 parts → scored → pairs | `data/r1/parts/shard-{k}.jsonl` → `data/r1/rollouts.jsonl`, `data/r1/pairs.jsonl` | laptops → Ishan → Reehan | As for round 0 | Tue 8, 09:00 |
| Prepass 2 | `data/r1/prepass-b2-r1.jsonl`, `data/r0/prepass-b2-r1.jsonl` (and `data/r1/prepass-dpo-r1.jsonl` only if needed, `PLAN.md` I3) | Reehan → Ishan | `validate <prepass> --rollouts data/r{s}/rollouts.jsonl`, with the matching round | Tue 8 morning |
| Round-2 adapters and GGUFs | `adapters/{dpo-r2,b2-r2,b2-r2-fresh}/`, then `adapters/<name>.gguf` | Reehan → Pinaksh → both | As for round 1 | Tue 8 afternoon |
| Raw evaluation parts | `data/eval/{model}/parts/shard-{k}.jsonl` (7 models) | each laptop → Ishan | `validate <part> LOCK --split heldout --shard k/3` | Wed 9 morning |

## 5. Changing an interface or a shared file

1. Post in the team chat: what you want to change, why, and which files and people it affects.
2. It needs a yes from every member who reads that file, and from Pinaksh.
3. Pinaksh edits `PLAN.md` on `main`, raises the interface version (for example v1.2 → v1.3), adds a row to its change log, and announces it. Everyone merges `main`.
4. Adding an **optional** new key to a JSON row only needs a notice and a change-log row, because readers ignore keys they do not know. Renaming, removing or changing the meaning of a key always needs step 2.

## 6. Every work session

**Start**
1. `git fetch origin`, then `git status` (you should be on your own branch, with nothing uncommitted from last time).
2. If `main` has new commits (`git log --oneline HEAD..origin/main`), merge it.
3. Check whether `PLAN.md` changed (`git log origin/main --oneline -- PLAN.md`).
4. Read the others' progress logs without switching branch: `git show origin/reehan:team/progress/reehan.md` (likewise `pinaksh`, `ishan`). Look for hand-offs waiting for you.
5. Pick your next unticked task in your brief.

**End**
1. Run your tests and smoke tests.
2. Validate every file you hand off.
3. Update your progress log (status, hand-offs, log entry) and tick your boxes.
4. Commit on your branch and push it.

## 7. Rules from the course that apply to everyone

- **Sampling settings** (define µ): temperature 1.0, top_k 0, top_p 1.0, min_p 0.0, no repetition penalty, G = 8, at most 384 new tokens. llama.cpp's defaults are different, so never rely on them.
- **Laptop runs:** charger in, performance mode, no swap (rerun any run that swaps), peak RSS under about 4.5 GB; on hybrid Intel CPUs use only the performance cores.
- **GPU:** one GPU per job, at most 40 minutes per job, no job before its CPU smoke test (same script, 2 batches, tiny model or `--dry-run`) has passed, a row in `gpu_budget.csv` for every job (failed ones count). The GPU never samples; model logprobs come from teacher-forced passes.
- **PARAM Rudra:** work only inside `/scratch/ldls-iiitd/ldls2026/<our team folder>`, with the minimum data there.
- **Secrets:** never commit a Hugging Face token or any password. Log in with `huggingface-cli login`, which stores the token outside the repository.
- **Our submission names no AI tools.** No tool names or AI-use statements in code, comments, commit messages, logs, the report or the slides. (The course allows AI tools in projects; the team decided not to name them in what we submit.)
- **Reports and slides:** formal, plain, easy English. Every number in the report comes from a file in `results/` or `data/`, never typed by hand.

## 8. Progress log format

Your log is `team/progress/<name>.md`. Keep the "Status" block current and add log entries newest first. The others read it at the start of their sessions, so write it for them: what is done, what is next, what you are waiting for, and what you handed off.

## 9. Team chat

Use the team chat for hand-offs, interface questions and blockers. Anything decided there that changes the plan goes into `PLAN.md` (through Pinaksh) on the same day; the chat is not the record.
