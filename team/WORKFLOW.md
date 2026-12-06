# Workflow: from today to submission

Team: **Pinaksh Kumar** (inference lead and integrator), **Reehan Sarmah** (RL lead), **Ishan Kumar** (experiments and analysis lead).
Deadline: **Thu 10 Dec 2026, 23:59 IST**. Internal freeze at 20:00 that day. A viva follows.

This page gives the order of work. The details are in the documents it points to.

| Document | What it is for |
|---|---|
| `PLAN.md` | Locked decisions, the frozen file formats (interfaces **v1.2**, section 3), the schedule, open items with owners and dates |
| `team/README.md` | Who owns which path, git rules, the hand-off table with exact files and checks, the session routine |
| `team/<your name>.md` | Your own day-by-day tasks, each with a "done when" test |
| `team/progress/<your name>.md` | Your progress log, read by the other two every session |
| `team/MERGE.md` | How our parts are joined at M1–M4, and the checks at each one |
| `team/REVIEW.md` | The final review and how the submission zip is built |
| `team/VIVA.md` | Questions all three of us must be able to answer |
| `tools/validate.py` | Checks any of our files against the formats; run it on every file you hand off |
| Shared drive `LDLS-Final-Data/` | Large files (models, raw rollouts, adapter weights), in the same folder layout as the repository |
| Team kit (zip from Pinaksh, never committed) | `START-HERE.md` (setup and session prompts), the session rules, the course knowledge base `kb/`, the git hooks |

## 1. Today, Fri 4 Dec: getting started

### Step 1. Pinaksh creates the repository and the drive folder (about 20 minutes)

In the project folder, with the team kit already in place:

```bash
git init -b main
git config user.name "Pinaksh Kumar"
git config user.email "<the email of your GitHub account>"
sh kb/setup/install.sh
git status --short
```

`git status` must not list any kit file (`START-HERE.md`, `AGENTS.md`, the session rules file or `kb/`). Then:

```bash
git add -A
git commit -m "Project skeleton: plan v1.2, team rules, validator, fixture"
```

On GitHub, create an empty **private** repository (no README, no licence), then:

```bash
git remote add origin <repository URL>
git push -u origin main
git branch pinaksh && git branch reehan && git branch ishan
git push -u origin pinaksh reehan ishan
git checkout pinaksh
```

On GitHub, Settings → Collaborators: invite Reehan and Ishan.
On the drive, create `LDLS-Final-Data/` with the folders `models/`, `data/r0/parts/`, `data/r1/parts/`, `data/r1/pilot/`, `data/eval/` and `adapters/`, and share it with both as editors.

### Step 2. Pinaksh sends the repository link and the team kit

Post them in the team chat, with the time of the kickoff call (step 4).

### Step 3. Reehan and Ishan set up (about 15 minutes)

Follow `START-HERE.md` in the kit:
1. Accept the invitation, clone, and switch to your own branch.
2. Set your own git name and email.
3. Unzip the kit into the clone and run `sh kb/setup/install.sh`.
4. Request Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct`, then log in.
5. Open your coding session in the clone with your starter prompt.

### Step 4. Kickoff call (20 minutes, all three)

Decide these, and Pinaksh records them in `PLAN.md` the same day:
1. The file formats in `PLAN.md` section 3 (v1.2) are accepted and frozen.
2. Code style (open item 6). This must be settled before anyone writes code.
3. Main GPU and backup (open item 1; Reehan reports what works). If it is not clear yet, it must be settled by M1.
4. Hugging Face access status of all three (open item 2).
5. The team chat where hand-offs and blockers go.

### Step 5. Start work

We start a day after the plan's first day. Today, do the **Thu 3 and Fri 4 boxes** in your brief, Thu 3 first. What must exist by tonight:
- **Pinaksh:** the GGUF and `models/models.lock`, the A1 sampler with C1 passed, `sampler/README.md`, merged at **M1 (20:00)**. The night run needs it, so this one cannot slip.
- **Reehan:** GPU decision, Bhaskera route, `rl/losses.py`, C2–C4 tests, `rl/prepass.py`, `rl/train.py --dry-run`. Merge as soon as reviewed; these must be on `main` before prepass 1 on Sat 5.
- **Ishan:** `env/lab/` with the verifier tests passing, `exp/score.py` (with `--split` and `--shard`), pair mining, calibration, pass@k. Merge as soon as reviewed; these must be on `main` before scoring starts on Sat 5 morning.
- **All three, tonight:** build the sampler from `sampler/README.md`, check the model hash, and run your round-0 shard (Pinaksh 1/3, Reehan 2/3, Ishan 3/3). Upload your part to the drive.

## 2. Every work session

1. **Start** with the start prompt from `START-HERE.md`. The session fetches `origin`, merges `main`, reports any change to `PLAN.md`, reads the other two progress logs, and proposes your next unticked box.
2. **Work** only in your own paths, keep to the frozen formats, never re-tokenize, never change the sampling settings.
3. **Hand off** every file through the five steps in section 5.
4. **End** with the end prompt: run your tests, validate what you hand off, update your progress log, tick your boxes, then commit and push **your own branch**.

## 3. How the data moves

```
Pinaksh: GGUF + models.lock ─────────────────────────────► everyone
All laptops: round-0 shards ──► Ishan: scored round 0, pairs ──► Reehan
Reehan: prepass-base, adapters dpo-r1 / b2-r1 / naive-r1 ──► Pinaksh
Pinaksh: adapter GGUFs, C5 ──► Pinaksh + Ishan: pilot ──► round-1 policy chosen
All laptops: round-1 shards ──► Ishan: scored round 1, pairs ──► Reehan
Reehan: prepass-b2-r1 (round 1 and round 0), adapters dpo-r2 / b2-r2 / b2-r2-fresh ──► Pinaksh
Pinaksh: GGUFs ──► All laptops: evaluation shards, 7 models ──► Ishan: summary, plots
Everyone ──► report sections, slides, README ──► review, zip, submission
```

The exact file names, receivers, checks and due times are in the hand-off table, `team/README.md` section 4.

## 4. Day by day

Revised on Sun 6 Dec, because the sampler missed M1 on Fri 4 (`PLAN.md` sections 5 and 8). M4 and the submission do not move.

| Day | Pinaksh | Reehan | Ishan | Merge point and night run |
|---|---|---|---|---|
| **Fri 4 – Sat 5** | Setup, kickoff; review and merge of `exp/` | GPU and Bhaskera decisions; losses; C2–C4; prepass and training dry runs; first GPU jobs | `env/`, verifier tests; score, pairs, calibration, pass@k (merged) | M1 missed (sampler late) |
| **Sun 6** | GGUF and lock; A1 sampler, C1; 3-task fixture; `tools/chain_check.sh`; review of `rl/` | M1 pull request merged; build and run the sampler from `sampler/README.md`; Q5 proposal | Build and run the sampler from `sampler/README.md`; `exp` tests on the real fixture | **M1 16:00** (sampler). Evening: round 0, three shards |
| **Mon 7** | Adapter conversion script, C5; convert round-1 adapters; C1 with the adapter; pilot `dpo-r1`; naive mode, timing harness | Prepass 1; round 1: `dpo-r1`, `b2-r1`, `naive-r1` | Score round 0, calibrate (the 60% rule), pairs to Reehan by 09:00; Q1 histogram; pilot `b2-r1`; score both pilots; choose the round-1 policy with Pinaksh | **M2 18:00**. Evening: round-1 shards |
| **Tue 8** | A2 build and measurements; timings; convert round-2 adapters; load check; zip rehearsal | Training-curve checks; prepass 2; `dpo-r2`, `b2-r2`, `b2-r2-fresh` (same step count) | Score round 1, pairs by 09:00; Q2 (ESS), Q3 | **M3 20:00**. Night: evaluation, 7 models × 40 tasks × 16 |
| **Wed 9** | Q4; report section `sampler.tex`; slides for it | Q5 ablation; report section `rl.tex`; slides for it | Score evaluation; `summary.csv`; all plots; report assembly; slides; README test from a zip of `main` | Viva practice, all three |
| **Thu 10** | M4, review, zip, submission | Rerun test from the zip | Rerun test from the zip | **M4 14:00**, freeze 20:00, submit by 23:00 |

## 5. Every hand-off, in five steps

1. Run `python tools/validate.py <file>` with the options in the hand-off table, and fix every error before sending.
2. Upload large files to `LDLS-Final-Data/` at the same path as in the repository.
3. Compute `sha256sum <file>`.
4. Post in the team chat: path, the first 12 characters of the SHA-256, rows, and what it is for.
5. Add a row to "Hand-offs I made" in your progress log.

The receiver checks the hash before using the file. Before every sampling run, check the model files with `sha256sum -c --ignore-missing models/models.lock`.

## 6. Joining our parts (M1–M4)

1. Before a checkpoint, push your branch and open a pull request into `main` titled "M1: reehan" (and so on), with the reviewer from `team/MERGE.md`. Pinaksh reviews all three parts.
2. The reviewer runs it from its README, checks the formats and tests, and approves.
3. Pinaksh merges with "Create a merge commit" and runs the checks on `main`: validator, tests, and from M1 on, `tools/chain_check.sh`.
4. Pinaksh posts "M1 merged"; everyone runs `git fetch origin && git merge origin/main` on their own branch.

The gates are in `team/MERGE.md`:
- **M1:** the whole CPU chain works on the 3-task fixture.
- **M2:** the round-1 policy is chosen by the pilot rule.
- **M3:** every laptop loads all seven evaluation models, and the zip rehearsal passes.
- **M4:** the final review runs on the unzipped archive.

A part that is late is merged as soon as it is ready; a checkpoint never waits for extras.

## 7. When something goes wrong

- **A file fails validation:** fix it before sending. If someone else's file is wrong, tell its owner; never edit it yourself.
- **A format must change:** follow `team/README.md` section 5. Nobody changes a path, key or meaning alone.
- **You are waiting for someone:** say so in the team chat and in your progress log, and move to your next box that does not depend on it (the fixtures exist for this).
- **A GPU job fails:** add its row to `gpu_budget.csv`, rerun the CPU smoke test, then retry within the reserve.
- **An open item needs a decision:** its owner and date are in `PLAN.md` section 7; Pinaksh records the decision there the same day.
- **You fall behind:** post it early. Bonus items are dropped before anything on the main path.

## 8. Thu 10 Dec: final day

| Time | What | Who |
|---|---|---|
| until 12:00 | Last pushes and pull requests | All |
| 14:00 | M4 merged; zip built from the M4 commit | Pinaksh |
| 14:00–17:00 | Review gates G1–G6 (`team/REVIEW.md`); rerun from the unzipped archive and its README | Pinaksh reviews; Reehan and Ishan rerun |
| 17:00–19:00 | Owners fix findings on their own branches; small pull requests merged | All |
| 20:00 | Freeze; final commit hash in the chat; zip rebuilt from it and checked | Pinaksh |
| 20:00–23:00 | Submission in the format the course asks for (open item 5) | All |

## 9. Rules that hold for everyone

- Work only in your own paths, on your own branch, from your own GitHub account; commit small steps with plain messages.
- The formats in `PLAN.md` section 3 are frozen; never re-tokenize; never change the sampling settings.
- No AI-tool names or co-author lines anywhere in the project; the kit files are never committed.
- No secrets and no file over 20 MB in git (record its SHA-256 instead).
- GPU: one GPU, at most 40 minutes per job, a CPU smoke test first, a row in `gpu_budget.csv` for every job. The GPU never samples.
- Laptop runs: charger in, performance mode, no swap, peak RSS under about 4.5 GB.
- Every number in the report and slides comes from a file through a script.
