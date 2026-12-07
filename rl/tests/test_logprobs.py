# The one-token shift in completion_logprobs and the token-count normaliser in b2_step, on a small model with peaked outputs.
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rl.common import completion_logprobs
from rl.losses import group_advantages
from rl.train import b2_step


def small_model():
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, initializer_range=0.5)
    return LlamaForCausalLM(config).eval()


def test_completion_logprobs_match_each_sequence_alone():
    model = small_model()
    prompt, completions = [1, 7, 3, 9], [[5, 2, 8, 11, 4, 6], [12, 30]]
    logp, mask = completion_logprobs(model, prompt, completions)
    p = len(prompt)
    for i, c in enumerate(completions):
        ids = torch.tensor([prompt + c])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(ids).logits.float()
        want = torch.stack([torch.log_softmax(logits[0, p - 1 + j], -1)[ids[0, p + j]] for j in range(len(c))])
        assert torch.allclose(logp[i, :len(c)].detach(), want, atol=0.05)  # bf16 autocast: batched and single runs differ by ~0.01
        assert mask[i, :len(c)].all() and not mask[i, len(c):].any() and (logp[i, len(c):] == 0).all()


def test_b2_step_divides_the_token_sum_by_the_token_count():
    model = small_model()
    gen = torch.Generator().manual_seed(1)
    groups = [([1, 7, 3], [[5, 2, 8, 11, 4, 6], [12, 30], [9, 9, 9]], [1, 0, 0]),
              ([4, 4], [[6, 1], [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], [0, 1])]
    batch = []
    for prompt, comps, rewards in groups:
        with torch.no_grad():
            logp, _ = completion_logprobs(model, prompt, comps)
        old = [logp[i, :len(c)].tolist() for i, c in enumerate(comps)]
        behavior = [[x - 0.5 * torch.rand(1, generator=gen).item() for x in row] for row in old]
        batch.append({"prompt_ids": prompt, "token_ids": comps, "old": old, "behavior": behavior, "ref": old,
                      "adv": group_advantages(rewards)})
    stats = b2_step(model, batch, SimpleNamespace(clip=0.2, cap=2.0, beta=0.0), naive=False)
    grads = [q.grad.clone() for q in model.parameters()]
    model.zero_grad()

    # The same loss by hand: per token -w * rho * A (rho = 1, inside the clip range), summed over every token, divided once by the count.
    total, count = 0.0, 0
    for item in batch:
        logp, mask = completion_logprobs(model, item["prompt_ids"], item["token_ids"])
        for i, c in enumerate(item["token_ids"]):
            old, mu = torch.tensor(item["old"][i]), torch.tensor(item["behavior"][i])
            w = (old - mu).exp().clamp(max=2.0)
            total = total - (w * (logp[i, :len(c)] - old).exp() * item["adv"][i]).sum()
            count += len(c)
    (total / count).backward()
    assert abs(stats["pg_loss"] - total.item() / count) < 1e-5
    assert stats["max_abs_log_ratio"] < 1e-5
    for g, q in zip(grads, model.parameters()):
        assert torch.allclose(g, q.grad, atol=1e-6)
