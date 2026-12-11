# Viva questions every member must answer

The viva may ask any of us about any part. Each question has a short answer to start from; replace the brackets with our own measured numbers once they exist. Practise them out loud with each other on Wed 9 and Thu 10.

## The whole pipeline

1. **Draw the loop.** CPU laptops sample with llama.cpp (Q4_K_M) and log µ per token → the verifier scores each completion → GPU teacher-forced prepass gives π_old and π_ref → LoRA/QLoRA training with DPO or B2 → the adapter is converted to GGUF → the laptops sample the next round with it.
2. **Why is this off-policy even in round 1?** The sampler is a 4-bit quantized model on a different kernel path, so µ ≠ π_old even before any update. Later rounds add staleness: data from an older policy.
3. **Why does the GPU never sample?** The spec keeps sampling on CPU; the GPU only does teacher-forced passes, which give exact logprobs of the stored tokens.

## Sampler (Pinaksh's part)

4. **What does A1 share, and how?** The token prefix common to all prompts (system prompt + schema + "Question:") is prefilled once and kept; per task only the question is prefilled, then `llama_memory_seq_cp` copies the cache to G = 8 sequences, which decode in one batch.
5. **Why is batched decode faster?** Decode is memory-bound: each step reads all weights once. Eight sequences in one batch share that read, so tokens per second rise until compute becomes the limit (roofline from Project 1: [bandwidth] ÷ [bytes per token]).
6. **Why do we sample with our own log-softmax?** So the logged logprob is exactly the distribution the token was drawn from. llama.cpp's default sampler chain (top-k 40, top-p 0.95, min-p 0.05, T 0.8) would silently change µ.
7. **What is C1 and why 1e-3?** Rescoring 20 stored completions must reproduce the logged logprobs per token; otherwise the importance weights are wrong. It needs the same batch layout, because a different batch size can pick a different matmul kernel.
8. **Our A2 option:** what it changes in µ and what it gained ([numbers]).
9. **C5:** greedy token agreement between the GGUF adapter and the merged HF model ([rate]), and the two perplexities. A disagreement would mean the adapter we sample with is not the one we trained.

## Losses and checks (Reehan's part)

10. **Write the DPO loss.** `−log σ(β[(log π_θ(y⁺) − log π_ref(y⁺)) − (log π_θ(y⁻) − log π_ref(y⁻))])`. At π_θ = π_ref the bracket is 0, σ(0) = 1/2, so the loss is log 2 (check C3).
11. **Why two ratios in B2?** ρ = π_θ/π_old keeps each update in a trust region around the policy at the start of the round (PPO clip). w = min(π_old/µ, C) corrects for the data coming from µ. If µ were inside the clip, ρ ≠ 1 at the first step and quantization noise alone would decide which tokens are clipped.
12. **Why truncate w at C and stop its gradient?** Truncation bounds the variance from rare tokens where µ ≪ π_old; stop-gradient keeps w a fixed weight, so only ρ carries the gradient.
13. **What does C4 prove?** With µ = π_old = π_θ and no clipping, B2's gradient is exactly REINFORCE with a group baseline, so the extra machinery adds nothing when everything is on-policy.
14. **What does C2 prove?** On a 5-action bandit sampled from a fixed, different µ, B2 still converges to the best action, so the importance weighting is right.
15. **The k3 KL estimator:** κ − 1 − log κ with κ = π_ref/π_θ per token; it is never negative and has low variance.
16. **Why do zero-variance groups give nothing?** If all 8 completions have the same reward, every advantage is 0. DPO gets no pair from them either.
17. **How is stale data reused in round 2?** Its stored µ is from round 0; the new π_old is the round-1 policy (`b2-r1`), so w = min(π_old_new/µ_r0, C) per token. The π_old values come from `data/r0/prepass-b2-r1.jsonl`.

## Experiments and analysis (Ishan's part)

18. **How does the verifier decide a reward?** It parses the last ```sql block (one SELECT/WITH), runs it read-only with a timeout and a row cap on all three databases, and gives 1 only if the result matches the gold query's result on all three (test-suite execution match).
19. **Why calibrate?** A task gives a gradient only if its group has mixed rewards: probability u(p) = 1 − p^G − (1−p)^G. If most tasks have k = 0 or 8, training learns from almost nothing.
20. **The pass@k estimator:** 1 − C(n−c, k)/C(n, k) per task, averaged; unbiased, unlike 1 − (1 − c/n)^k. RL usually raises pass@1 more than pass@8 ("sharpening").
21. **Q1:** the histogram of log(π_old/µ) at round 0 ([mean, spread]); fraction truncated at C = 2 ([x%]); whether the naive run differed ([numbers]).
22. **Q2:** sequence weights multiply hundreds of per-token ratios, so a few sequences dominate and ESS/N collapses ([x%]); per-token truncated weights stay bounded, so they remain usable. Whether stale data helped: `b2-r2` (fresh + stale) against the control `b2-r2-fresh` (fresh only), same start, settings and number of optimizer steps, so that the only difference is the stale data ([pass@1 of each]).
23. **Q3:** DPO learns from the completions in pairs; B2 from all completions in mixed groups ([counts]); which gained more per completion.
24. **Why length-matched pairs?** Otherwise DPO can learn "longer is better" instead of "correct is better".

## Our own choices

25. **Q4:** the measured gain of A1 over the naive baseline ([×]) and how the LoRA targets affected training.
26. **Q5:** what we changed, what we predicted, what happened ([numbers]).
27. **The GPU budget:** total minutes, GPU type, failed jobs, and what we would cut with less.
28. **How did you pick the round-1 sampling policy?** A pilot on the same 31 train tasks (`--shard 1/7`) with each round-1 adapter; the higher mean reward won, with ties going to B2 ([both means]). Never the held-out split, which is only for the final evaluation.
29. **Did you run QLoRA?** The main pipeline trains bf16 LoRA (4 Dec decision, `PLAN.md` section 1); p. 1 allows LoRA or QLoRA, while p. 4 names QLoRA for round 1. On 11 Dec, after the main results, we trained the three round-1 runs again on an NF4 base with the same data, settings and seed and a new NF4 prepass, under a plan fixed in advance (`results/qlora/preregistration.md`). Held-out pass@1, NF4 against bf16 ([numbers], `results/qlora/qlora.csv`): B2 fell and naive B2 rose by more than two standard errors; DPO showed no measurable change. With one seed per run we do not say why corrected and naive B2 swap order. No NF4 adapter sampled a later round, and C5 is not met for them either, although the conversion is exact.
