# CPU sampler

`build/bin/sampler` samples rollouts on the CPU with llama.cpp (tag `b12286`) and writes them in format I2 v1.2 (`PLAN.md` section 3). It has four modes:

| Mode | What it does |
|---|---|
| `a1` (default) | Shared-prefix batched sampling. The longest common **token** prefix of all 252 prompts is prefilled once and kept in the KV cache (sequence 0). For each task, the prefix is copied to sequence 1 with `llama_memory_seq_cp`, the task's own suffix is prefilled, sequence 1 is copied to sequences 2..G, and the G completions are decoded together, one token each per step. |
| `a1+a2` (`--a2 grammar`) | A1 with the A2 option (a): every distribution is masked by a grammar for the answer block, so each completion is one ```` ```sql ```` block and ends at its closing fence (section 8). |
| `naive` | The baseline: G separate runs per task, each prefilling the full prompt and decoding alone. No prefix sharing, no `seq_cp`. Same output format. |
| `--rescore` | Check C1: teacher-forces stored completions with the same layout as sampling and compares every token's logprob with `behavior_logprobs`. |

Sampling does not use the llama.cpp sampler chain. For every token, the sampler takes the raw logits, computes the log-softmax at T = 1 in double precision, draws the token from that distribution with its own random number generator, and logs the token and its logprob. Each completion has its own generator (64-bit Mersenne Twister), seeded from `seed:round:task_id:i`, so a completion does not depend on the other completions of the task or on the order of the tasks. A completion stops at an end-of-generation token (`<|eot_id|>` = 128009, `<|eom_id|>` = 128008 or `<|end_of_text|>` = 128001), which is kept in `token_ids` with its logprob and removed from the text in `completions`, or after 384 tokens (`finish = "length"`). The text in `completions` is the exact text of the tokens, the same as the Hugging Face tokenizer's `decode(token_ids)`: the sampler joins the token pieces itself, because llama.cpp's own detokenizer applies a clean-up rule from the GGUF that removes the space before punctuation (" ," becomes ",") and so changes the text.

The prompts come from `sampler/prompts.jsonl`: the text of every task's prompt rendered with the Hugging Face chat template (`PLAN.md` I1, `date_string = "26 Jul 2024"`), with the Hugging Face token IDs. The sampler tokenizes each text with the GGUF's tokenizer and stops if any prompt differs from the Hugging Face IDs, so the I1 check runs again at every start. You do not need Hugging Face access to sample.

## 1. Build

### Linux

```bash
sudo apt install build-essential cmake git python3
scripts/build_llamacpp.sh
```

The script clones llama.cpp at tag `b12286` into `third_party/llama.cpp`, checks that it is at commit `77e2db8c`, and builds `build/bin/sampler`, `build/bin/llama-quantize` and `build/bin/llama-tokenize` (CPU only, Release, `GGML_NATIVE=ON`, OpenMP). It prints the llama.cpp commit at the end; the full log is `build/build.log`. A first build takes about 4 to 8 minutes. If the build fails, the script prints the first errors.

`JOBS=2 scripts/build_llamacpp.sh` uses fewer cores (if the laptop runs short of memory while compiling).

### Windows (WSL)

The sampler runs inside WSL 2 with Ubuntu 24.04 (Python 3.12).

1. In PowerShell as administrator: `wsl --install -d Ubuntu-24.04`, then restart and create the Ubuntu user.
2. In Ubuntu, clone the repository **inside the Linux file system** (for example `~/LDLS-FINAL-PROJECT-`), not under `/mnt/c`, which is much slower.
3. Install the tools and build:

```bash
sudo apt update
sudo apt install build-essential cmake git python3 python3-venv
cd ~/LDLS-FINAL-PROJECT-
scripts/build_llamacpp.sh
```

4. WSL gives Linux half of the computer's memory by default, and uses a swap file. For sampling runs, create `C:\Users\<you>\.wslconfig` with these lines, then run `wsl --shutdown` in PowerShell and open Ubuntu again:

```
[wsl2]
memory=6GB
swap=0
```

## 2. Get the model

Download `models/llama-3.2-1b-instruct-Q4_K_M.gguf` from the shared drive `LDLS-Final-Data/models/` into `models/`, then check it against the lock file:

```bash
sha256sum -c --ignore-missing models/models.lock
```

It must print `OK` for every file you have. Do this before every sampling run. Adapter GGUFs (`adapters/<name>.gguf`) come from the same drive folder and are in the same lock file.

## 3. Run

Run from the repository root. Before a real run: charger in, performance power mode, other programs closed, no swap (`sudo swapoff -a` on Linux; `swap=0` on WSL). `/usr/bin/time -v` records the peak memory (it must stay under about 4.5 GB).

```bash
# Round 0, your shard (Pinaksh 1/3, Reehan 2/3, Ishan 3/3)
mkdir -p data/r0/parts
/usr/bin/time -v build/bin/sampler --split train --shard 1/3 --n 8 --round 0 --threads 4 \
    --out data/r0/parts/shard-1.jsonl 2> data/r0/parts/shard-1.log
python tools/validate.py data/r0/parts/shard-1.jsonl --lock models/models.lock --split train --shard 1/3
grep "Maximum resident" data/r0/parts/shard-1.log

# With an adapter (pilot, round 1, evaluation): add --lora
mkdir -p data/r1/pilot
build/bin/sampler --split train --shard 1/7 --n 8 --round 1 --lora adapters/b2-r1.gguf --out data/r1/pilot/b2-r1.jsonl
python tools/validate.py data/r1/pilot/b2-r1.jsonl --policy b2-r1 --lock models/models.lock --split train --shard 1/7

# Held-out evaluation of one model, your shard (round 0 for every model, so all seven use the same seeds)
mkdir -p data/eval/dpo-r1/parts
build/bin/sampler --split heldout --shard 1/3 --n 16 --lora adapters/dpo-r1.gguf \
    --out data/eval/dpo-r1/parts/shard-1.jsonl
```

The sampler writes one row per task as soon as the task is done and prints one progress line per task. If a run stops (power, crash), start the same command again with `--resume`: it keeps the finished tasks and samples only the rest. Without `--resume` it refuses to overwrite an existing file.

Set `--threads` to the number of **physical** cores (`lscpu`: "Core(s) per socket"). Keep the same value for the whole run.

| Option | Meaning |
|---|---|
| `--split train\|heldout` | Which tasks (required) |
| `--shard k/N` | The tasks at positions i (in `env/lab/data/tasks.jsonl` order, within the split) with i mod N = k − 1 (`PLAN.md` I2). Default `1/1` |
| `--n G` | Completions per task: 8 for training rounds (default on `train`), 16 for evaluation (default on `heldout`) |
| `--round R` | Round number, written to the file and part of every seed. Default 0 |
| `--lora FILE` | Adapter GGUF, applied at scale 1. The adapter name is the file name without `.gguf` |
| `--adapter NAME` | Optional check of the adapter name. The name always comes from the weights: the `--lora` file name without `.gguf`, or `{name}` of a merged fallback model `{name}-merged-Q4_K_M.gguf` passed with `--model` (`PLAN.md` I5, I9). The sampler stops if `NAME` differs, so the base model can never be labelled as an adapter |
| `--model FILE` | Default `models/llama-3.2-1b-instruct-Q4_K_M.gguf` |
| `--tasks FILE` | The task list the prompts must match (default `env/lab/data/tasks.jsonl`): the same task IDs in the same order in each split, and each prompt holds its task's question. The sampler stops otherwise, so a changed task list is never sampled with stale prompts |
| `--mode a1\|naive` | Default `a1` |
| `--a2 grammar` | A2 option (a), only with `--mode a1`: the file records mode `a1+a2` (section 8) |
| `--grammar FILE` | The grammar for `--a2 grammar`. Default `sampler/grammars/sql-block.gbnf`; keep the default |
| `--a2-check` | With `--a2 grammar`: recompute every grammar mask with llama.cpp and stop on any difference (slow; for the tests) |
| `--seed S` | Default 12345. Keep the default |
| `--threads T` | Default 4 |
| `--out FILE` | Output file (required) |
| `--resume` | Continue an unfinished output file |
| `--stats FILE` | Also write the run's timing summary (`results/timing.csv` columns) to FILE |

The sampling settings (T = 1, top_k 0, top_p 1, min_p 0, no repetition penalty, 384 tokens) are fixed in the code and cannot be changed by an option.

## 4. Check C1

C1 must run on the machine that sampled, with the same build and model. The number of threads does not matter (the fixture gives the same logprobs with 2, 4 and 8 threads).

```bash
checks/c1_rescore/run_c1.sh fixtures/rollouts_small.jsonl fixture
checks/c1_rescore/run_c1.sh data/r1/parts/shard-1.jsonl r1-shard-1 --lora adapters/b2-r1.gguf
```

It teacher-forces the first tasks of the file (at least 20 completions) in the same batch layout as sampling and writes the per-token differences to `results/c1/<name>.csv` and a summary to `results/c1/<name>.json`; it fails unless every token is within 1e-3. It also rescores the same completions one at a time in a single batch each (`<name>-full-layout.*`). That layout gives different logprobs, because llama.cpp quantizes activations to 8 bits before the Q4 matrix products and a different batch layout changes the rounding, so C1 must always use the sampling layout.

## 5. Check C5

C5 compares the adapter converted to GGUF with the Hugging Face model with the same adapter. It runs after a GPU round, on the laptop, once `adapters/NAME/` (the PEFT files) and `adapters/NAME.gguf` exist, the GGUF is listed in `models/models.lock`, and the latest `models/conversions.csv` row for NAME and the route matches the GGUF and the current `adapter_model.safetensors` and `adapter_config.json` (that is, the GGUF was made by `scripts/convert_adapter.sh` from these exact files).

```bash
PY=python scripts/convert_adapter.sh dpo-r1                  # adapters/dpo-r1.gguf (LoRA route)
python checks/c5_roundtrip/c5.py dpo-r1 --with-base          # results/c5/dpo-r1.merged-bf16.json and .jsonl
python checks/c5_roundtrip/c5.py dpo-r1 --reference float32  # diagnostic: results/c5/dpo-r1.float32.json and .jsonl
python checks/c5_roundtrip/c5.py dpo-r1 --route merge        # only if the LoRA route does not convert
python checks/c5_roundtrip/gguf_tensors.py dpo-r1 b2-r1 naive-r1 dpo-r2 b2-r2 b2-r2-fresh b2-r2-c5   # results/c5/gguf_tensors.json
python checks/c5_roundtrip/merge_loss.py dpo-r1 b2-r1 naive-r1     # results/c5/merge_loss.json
python third_party/llama.cpp/convert_hf_to_gguf.py models/hf --outtype f16 --outfile models/llama-3.2-1b-instruct-f16.gguf
python checks/c5_roundtrip/shift.py dpo-r1 b2-r1 naive-r1 --model models/llama-3.2-1b-instruct-Q4_K_M.gguf \
    --model models/llama-3.2-1b-instruct-f16.gguf              # results/c5/shift.json
D=results/c5/diag-greedy                                     # greedy controls (diagnostics, 10 Dec):
python checks/c5_roundtrip/c5.py b2-r1 --reference float32 --base-gguf models/llama-3.2-1b-instruct-f16.gguf \
    --out-dir $D --hf-cache $D/hf-b2-r1.float32.json         # f16 base + LoRA against the exact HF model
python checks/c5_roundtrip/c5.py b2-r1 --reference float32 --out-dir $D --hf-cache $D/hf-b2-r1.float32.json
python checks/c5_roundtrip/controls.py b2-r1                 # $D/b2-r1.controls.json
```

It takes 20 rows spread evenly over the round-0 rollout file (`--rollouts`, default `data/r0/rollouts.jsonl`) and gives both models the same prompt token IDs. `build/bin/c5_greedy` decodes greedily with llama.cpp on the Q4_K_M base with `--lora` (or on the merged fallback model); the Hugging Face side decodes greedily from the model with the same adapter, in one of two ways (`--reference`, below). Both stop at an end-of-generation token or after 384 tokens. The JSON reports:

| Key | Meaning |
|---|---|
| `reference`, `hf_dtype` | How the Hugging Face side applies the adapter and computes |
| `identical`, `agreement_rate` | Prompts whose greedy token IDs are identical, and their share |
| `mean_prefix_share` | Mean share of the tokens before the first difference |
| `top1_agreement` | Under teacher forcing on the fixed sample, the share of positions where both models have the same top token |
| `ppl_gguf`, `ppl_hf` | Perplexity of each model on the fixed sample: completion 0 of the same 20 rows |
| `ppl_behavior` | The same perplexity from the stored `behavior_logprobs` (the base model in the sampling layout) |
| `base` | With `--with-base`: the same comparison without the adapter, as a reference for the Q4_K_M quantization alone |

Greedy outputs of the Q4_K_M model and the reference can part at a single token (for example a line break against a space between SQL clauses), and everything after it then differs, so exact agreement over long outputs is lower than the top-1 agreement; the `base` reference shows how much of the gap comes from the quantization. The fixed sample was drawn by the Q4_K_M base itself, which favours the GGUF side in perplexity. Because the bfloat16 merge loses most of a small update (below), this comparison cannot tell a correct conversion from a wrong one; `gguf_tensors.py` and `shift.py` test the conversion itself.

By default (`--reference merged_bf16`) the Hugging Face side is the check as the specification states it: the adapter merged into the bfloat16 model, which runs in bfloat16 and computes the logits in float32. A bfloat16 merge rounds every merged weight to a bfloat16 number, so the part of a small update below half a bfloat16 step is lost, and after a short round this is most of it (`merge_loss.py`). An unmerged adapter in plain bfloat16 loses it in the same way, because every layer output is rounded after the adapter term is added (the `bf16` row of `shift.py`). The diagnostic `--reference float32` keeps the bfloat16 checkpoint weights (float32 weights need more memory than the 4.5 GB limit) but computes in float32 (`hf_ref.py`), with the adapter unmerged in float32 and the logits in float32. That is the exact merged function W x + (alpha / r) B A x, which llama.cpp also computes, because its activations are float32; `checks/tests/test_hf_ref.py` checks it against a float32 merge on a small model. The trained policy itself is the bfloat16 model, as the specification defines π_θ and π_old, so the gap between the two references is part of the gap between π and µ. The run logs (`results/c5/*.run.log`) record the time and peak memory of each run.

Because greedy agreement is dominated by the quantization, two further checks test the adapter itself. `gguf_tensors.py` compares every LoRA tensor in `adapters/NAME.gguf` with the trained tensor (the q and k rows in llama.cpp's rotary order) and reads the adapter's alpha; llama.cpp applies the adapter with scale alpha / rank, as PEFT does. `shift.py` measures, on the same fixed sample, how much the adapter changes the logprob of each token: in the GGUF, on each base given with `--model` (with and without `--lora`), and in the Hugging Face model (the float32 reference, plain bfloat16 and a bfloat16 merge). It reports the correlation and the slope between the changes, and the mean and largest absolute difference between the GGUF and Hugging Face logprobs. The error of each base cancels in its own change, so what remains compares how each side applies the same update. On an f16 base, whose rounding is tiny next to any adapter's effect, the GGUF must follow the float32 reference with a correlation and a slope of 1: this tests the conversion and llama.cpp's adapter code end to end. On the Q4_K_M base the quantization makes the change noisier and smaller, so the slope and correlation there show how closely the sampler's policy follows the trained one.

The greedy controls separate the causes for `b2-r1` on the same 20 prompts, all against the exact Hugging Face model (`--reference float32`): the adapter on the f16 base, which leaves out the quantization of the base, and on the Q4_K_M base; `controls.py` adds the merged bf16 model against the exact one (from the stored C5 outputs), checks that every run used the same prompts, adapter files and settings, and writes one file. The f16 base is made from `models/hf` as above and is not in `models/models.lock`, so `c5.py` records its hash. `--base-gguf` is a diagnostic only: it refuses the default output folder, and its result does not change the C5 check, which stays on the Q4_K_M base. The Hugging Face run is made once and reused through `--hf-cache` when the adapter, reference, sample and settings are the same. The report gives the results (`c5.ctl.*` in `sampler/numbers.json`).

## 6. Tests

```bash
python -m pytest sampler/tests checks/tests scripts/tests tools/tests
```

The smoke tests run the sampler on one or two train tasks with G = 8 (format I2, the Hugging Face prompt IDs and text, the fixture repeated exactly on the laptop that sampled it, C1, `--resume`, naive mode), check I1 on every prompt, repeat C1 on the fixture, rebuild llama.cpp, convert a random adapter made on CPU, sample with it, run C5 on two prompts with both references and the tensor, merge-loss and shift checks (with an f16 base), check the float32 reference against a float32 merge on a small random model, write one timing row, and check that `tools/validate.py` rejects broken rows. They need the build and the GGUF. The tests that need the Hugging Face files in `models/hf` are skipped without them, the C1 fixture test runs only on the laptop that sampled the fixture, and the chain check runs once `rl/` is on `main`. They take several minutes, because they run the model on the CPU.

## 7. For Pinaksh: model files and prompts

These steps need Hugging Face access to `meta-llama/Llama-3.2-1B-Instruct` (log in once with `hf auth login`).

```bash
PY=python scripts/make_model.sh        # download at the pinned revision, convert, quantize, update models/models.lock
python sampler/render_prompts.py       # sampler/prompts.jsonl from the chat template
python checks/i1_template/check_i1.py  # I1: llama-tokenize vs Hugging Face IDs for every prompt
```

### After a retune of the train tasks

When some train tasks are replaced by new ones (new task IDs, the held-out rows unchanged), only the new tasks are sampled. Render the prompts again and check I1 as above, then:

```bash
new=$(echo T04-1{1,2,3,4} T11-1{1,2,3,4} T12-1{1,2,3,4} T13-1{1,2,3,4} | tr ' ' ,)  # the 16 new IDs of exp/retune_tasks.py
python sampler/keep_rows.py --expect "$new" --out data/r0/parts/retune-all.jsonl data/r0/parts/shard-{1,2,3}.jsonl
build/bin/sampler --split train --n 8 --round 0 --threads 4 --resume --out data/r0/parts/retune-all.jsonl
python sampler/keep_rows.py --expect "$new" --new --out data/r0/parts/retune-new.jsonl data/r0/parts/retune-all.jsonl data/r0/parts/shard-{1,2,3}.jsonl
```

`--expect` lists the new task IDs; both commands stop, writing nothing, unless the train tasks with no old row are exactly these (a shard file left out, or a row under the wrong ID, would otherwise turn a kept task into a new one). The first command copies the old rows of the tasks that stay, in task-list order, and stops if any of them has `prompt_ids` that differ from the new `sampler/prompts.jsonl`; it prints the counts and the new and dropped task IDs. `--resume` then samples only the tasks that are missing, with the usual seeds (`seed:round:task_id:i`), so the kept rows are exactly the old rows. The last command copies the rows of the new tasks to their own file.

## 8. A2: a grammar for the answer block

A2 option (a). With `--a2 grammar` (only with `--mode a1`) every distribution is masked by the GBNF grammar `sampler/grammars/sql-block.gbnf`:

```
root ::= "```sql\n" body "```" ("\n" "\n"?)?
body ::= ([^`] | "`" [^`] | "``" [^`])*
```

A completion is then exactly one ```` ```sql ```` block. The body may hold any text without three backticks in a row. After the closing fence and up to two line breaks the grammar is complete, so only an end-of-generation token is allowed: the completion ends at the closing fence. The base model already opens almost every completion with this block, and after it usually explains its query; that explanation is what the grammar removes, so fewer tokens are decoded per rollout. The prompts do not change (`prompt_variant` stays `base`), and the sampling settings do not change.

How it works:

- Every sequence has its own grammar state in llama.cpp's grammar engine (`src/llama-grammar.h`). Before each draw, every token the grammar does not allow gets the logit −∞. So do control tokens other than end-of-generation, because llama.cpp's grammar would read them as plain text.
- `prep`, `pick` and `logprob` are unchanged. The token is drawn from the masked, renormalised distribution µ(y) = p(y) · 1[y ∈ A(s)] / Z(s), where p is the model's distribution, A(s) the set of tokens the grammar allows after the prefix s, and Z(s) the probability of A(s). `behavior_logprobs` hold the masked logprob log µ(y) = log p(y) − log Z(s), as option (a) requires. The chosen token then advances that sequence's grammar state.
- The allowed set depends only on the grammar's state (its stacks and any unfinished UTF-8 character), so the sampler computes it once per state and reuses it. `--a2-check` recomputes it with llama.cpp at every token and stops on any difference; the tests use it. The run summary (`--stats`) adds `a2_mask_s` (time spent masking), `a2_masks` (masked distributions) and `a2_states` (distinct grammar states).
- The file records `mode` = `a1+a2` and `a2` = `grammar:sql-block.gbnf:<first 12 hex digits of the grammar's SHA-256>`. `--rescore` reads this, checks the grammar file's hash, and applies the same mask in both layouts, so C1 replays the masked logprobs. It stops if a stored token is not allowed.

A2 files are timing measurements, not training or evaluation data. No file under `data/` uses A2, and `tools/validate.py` refuses a `naive` or `a1+a2` file in a `data/` folder, so the trainer never reads masked logprobs. The report explains what the mask would do to the importance ratio.

```bash
build/bin/sampler --split train --shard 2/15 --mode a1 --a2 grammar --out a2.jsonl --stats a2.stats.json
scripts/timing.sh a1+a2 2/15    # one row in results/timing.csv
```

The A2 summary compares an A1 run and an A1 + A2 run on the same tasks. Both files are scored with `exp/score.py`, and a copy of the A2 file with `mode` = `a1` and `a2` = null is rescored without the mask (`--rescore`), so that rescored minus stored log-probability is log Z at every token:

```bash
python sampler/a2_summary.py A1.scored.jsonl A1.stats.json A2.scored.jsonl A2.stats.json A2.unmasked.csv   # results/sampler/a2-summary.json
```

It gives, for each run, tokens per rollout, decode steps, the truncated share, the share of completions the environment can parse, the mean reward, rollouts per hour and (A2) the mask time per token and the number of grammar states; the paired change in mean reward per task; and the distribution of log Z (the share of tokens the mask changes, per token and per rollout, at the first token and at the forced stop). It counts the format failures that were cut at the token limit inside an open block, and compares each A2 completion with the A1 completion of the same seed: either it is the A1 completion cut at the closing fence, or it parts from it while the decode batch is still identical (every completion of the task has the same tokens so far in both runs, so only the mask can change the draw) or after the batch has changed. It stops unless both runs hold the same tasks in the same order, with the same prompt IDs, number of completions and sampler settings apart from the mode.

## 9. Timing details and report numbers

`sampler/timing_summary.py` writes the details of timing runs to `results/sampler/timing-runs.json`: for each run, its `--stats` file, the peak RSS from `/usr/bin/time -v` and the token counts of its rollouts. The first token of every completion comes from the logits of the prompt, so the decoded tokens are the generated tokens minus the rollouts, the decode time is the decoded tokens divided by `decode_tok_s`, and the rest of the wall time is prefill. The runs, with their health records (charger, power mode, temperature, swap), are in `results/sampler/runs/`:

```bash
R=results/sampler/runs
args=()
for n in naive-7dec a1-7dec a1-7dec-repeat a1-base a2-main a1-after; do
    args+=(--run "$n" "$R/$n.jsonl" "$R/$n.stats.json" "$R/$n.time")
done
python sampler/timing_summary.py "${args[@]}"
```

The rows of `results/timing.csv` for these six runs were written from the same `--stats` and `.time` files, with the rounding of the first rows, not by `scripts/timing.sh` (which rounds to three decimals). The 7 Dec runs were started with `--host pinaksh-laptop`. The 9 Dec runs were started without it, so their stats files carry the system name of the same laptop, `ASUS-ROG-GL553VE`; their rows use `pinaksh-laptop` like the others. The 9 Dec rollouts record `git_commit` `c2a9c43…-dirty` because the A2 code was not yet committed. It is the committed code: `sampler/sampler.cpp` and the grammar did not change after the binary was built, before the runs, and `make -n sampler` finds nothing to rebuild. Swap was on during all six runs, which our run rules do not allow, and the health files record system-wide swap activity. The `.time` files record few major page faults for the sampler itself, but they cannot show how much of that swap activity involved its pages. On 10 Dec `scripts/timing_rerun.sh 10dec` repeated the three modes on the same tasks with the same binary, recording the system swap counters, power, CPU and temperature before and after each run (`results/sampler/runs/*-10dec.*`); `sampler/report_numbers.py` reads them (`rerun.*` keys), and the report gives the rerun rates and swap counters in the timing table's caption. That rerun had swap on (no swap-outs, some system-wide swap-ins) and the `powersave` governor, so it does not meet the run rules either; `scripts/timing_rerun.sh SUFFIX --strict` starts only when they are met, and never overwrites earlier files.

`results/sampler/roofline.json` holds the read bandwidth and the FMA throughput we measured on the same laptop in Project 1 (the healthy runs of its `roof.csv`, whose SHA-256 it records). `results/sampler/batched-bench-*.txt` are outputs of llama.cpp's `llama-batched-bench` on the same laptop, with a 594-token prompt (the shared prefix and one task) and 1 to 32 parallel sequences. Run 1 decodes 32 tokens per sequence and runs 2 and 3 decode 64. The report gives the mean one-sequence rate of the 64-token runs and the lowest and highest aggregate rate for four to sixteen sequences in them; during run 2 the system moved pages to swap and the temperature rose, and its eight-sequence row is the lowest. The FMA bound divides the FMA rate by the FLOP per token, which the script counts from the matrix sizes in `models/hf/config.json` (two FLOP per weight of every matrix product). Run 3 is

```bash
build/bin/llama-batched-bench -m models/llama-3.2-1b-instruct-Q4_K_M.gguf -c 4096 -b 2048 -ub 512 -npp 594 -ntg 64 -npl 1,2,4,8,16 -pps -kvu -t 4
```

Without `-kvu` (one cache shared by all sequences) each sequence gets only its own part of the 4,096 cache cells, too few for the 594-token prompt, and the run stops at the first decode. In the three 7 Dec `.time` files of `results/sampler/runs/` the temporary output folder on the command line is shortened to `<tmp>`.

`sampler/report_numbers.py` writes the numbers of `report/sections/sampler.tex` and of the talk as the macro `\sm{key}` (`sampler/numbers.tex`, with `sampler/numbers.json` beside it) from `results/timing.csv`, `results/sampler/`, `results/c1/` and `results/c5/`. A key the report section uses but the files do not give is listed, and the script then exits with an error.

```bash
python sampler/report_numbers.py
python -m pytest sampler/tests/test_summaries.py    # both scripts on made-up files
```
