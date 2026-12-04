# Off-Policy RL with CPU Sampling and GPU Fine-Tuning

LDLS Final Project, IIIT-Delhi, Monsoon 2026. Team: Pinaksh Kumar (MT25075), Reehan Sarmah (MT25036), Ishaan Kumar (MT25069).

We train `meta-llama/Llama-3.2-1B-Instruct` on the campus text-to-SQL environment with two off-policy rounds: rollouts are sampled on laptop CPUs with llama.cpp (Q4_K_M), scored by an execution-match verifier, and used for LoRA/QLoRA training on a GPU with DPO and an importance-weighted clipped policy gradient.

This README is assembled by the end of the project from the folder READMEs:

| Folder | What it holds | Rerun steps |
|---|---|---|
| `sampler/`, `models/`, `scripts/`, `checks/` | CPU sampler, model conversion, checks I1, C1 and C5 | `sampler/README.md` |
| `rl/` | DPO and B2 losses, checks C2–C4, prepass and training | `rl/README.md` |
| `env/`, `exp/`, `plots/` | Environment, scoring, calibration, pairs, evaluation, analysis and plots | `exp/README.md` |
| `data/`, `results/`, `adapters/` | Rollouts, prepass files, pairs, logs and results (large files as SHA-256) | |
| `report/`, `talk/` | The report and the slides | |
