# C4 on-policy limit, plus the basic properties of the DPO and B2 losses.
import math

import torch

from rl.losses import b2_loss, dpo_loss, group_advantages, is_mixed, sequence_logprob


def bigram_rollouts(seed=0, vocab=11, groups=3, g=8, max_len=7):
    torch.manual_seed(seed)
    weights = torch.randn(vocab, vocab, dtype=torch.float64, requires_grad=True)
    tokens, lengths = [], []
    with torch.no_grad():
        for _ in range(groups * g):
            prev, seq = 0, []
            for _ in range(int(torch.randint(2, max_len + 1, (1,)))):
                prev = int(torch.multinomial(torch.softmax(weights[prev], -1), 1))
                seq.append(prev)
            tokens.append(seq)
            lengths.append(len(seq))
    n = max(lengths)
    ids = torch.zeros(len(tokens), n, dtype=torch.long)
    prev_ids = torch.zeros_like(ids)
    mask = torch.zeros(len(tokens), n, dtype=torch.bool)
    for i, seq in enumerate(tokens):
        ids[i, :len(seq)] = torch.tensor(seq)
        prev_ids[i, 1:len(seq)] = torch.tensor(seq[:-1])
        mask[i, :len(seq)] = True
    rewards = torch.randint(0, 2, (groups, g)).double()
    rewards[:, 0], rewards[:, 1] = 0.0, 1.0
    return weights, ids, prev_ids, mask, rewards


def logprobs(weights, ids, prev_ids, mask):
    logp = torch.log_softmax(weights[prev_ids], -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return torch.where(mask, logp, 0.0)


def test_c4_b2_gradient_equals_reinforce_on_policy():
    weights, ids, prev_ids, mask, rewards = bigram_rollouts()
    adv = torch.cat([group_advantages(r) for r in rewards]).double()
    n_tokens = mask.sum()

    logp = logprobs(weights, ids, prev_ids, mask)
    same = logp.detach()
    loss, stats = b2_loss(logp, same, same, same, adv, mask, n_tokens, beta=0.0)
    loss.backward()
    b2_grad = weights.grad.clone()
    assert stats["clipped"] == 0 and stats["truncated"] == 0
    assert stats["w"] == stats["tokens"]

    weights.grad = None
    logp = logprobs(weights, ids, prev_ids, mask)
    reinforce = -(adv * sequence_logprob(logp, mask)).sum() / n_tokens
    reinforce.backward()
    assert torch.allclose(b2_grad, weights.grad, rtol=1e-10, atol=1e-12)
    assert b2_grad.abs().max() > 1e-3


def test_advantages_population_std_and_zero_variance():
    a = group_advantages([1, 0, 0, 0])
    assert torch.allclose(a, torch.tensor([3, -1, -1, -1]) / math.sqrt(3), atol=1e-5)
    assert torch.all(group_advantages([1, 1, 1, 1]) == 0)
    assert is_mixed([0, 1]) and not is_mixed([0, 0]) and not is_mixed([1.0, 1])


def test_dpo_is_log2_when_policy_equals_reference():
    x = torch.tensor([-3.0, -10.0, -0.5])
    loss, margin, accuracy = dpo_loss(x, x - 1, x, x - 1, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-7
    assert margin.item() == 0 and accuracy.item() == 0


def test_b2_weight_is_truncated_and_stop_gradient():
    old = torch.tensor([[-0.1, -2.0, -0.5]])
    behavior = torch.tensor([[-3.0, -2.0, -0.6]])
    logp = old.clone().requires_grad_(True)
    mask = torch.ones_like(old, dtype=torch.bool)
    loss, stats = b2_loss(logp, old, behavior, old, torch.tensor([1.0]), mask, 3)
    assert stats["truncated"] == 1
    assert abs(stats["w"] - (2.0 + 1.0 + math.exp(0.1))) < 1e-5
    loss.backward()
    assert torch.allclose(logp.grad, -torch.tensor([[2.0, 1.0, math.exp(0.1)]]) / 3, atol=1e-6)


def test_naive_uses_behavior_as_old_and_unit_weights():
    behavior = torch.tensor([[-1.0, -2.0]])
    logp = torch.tensor([[-0.5, -2.5]], requires_grad=True)
    mask = torch.ones_like(behavior, dtype=torch.bool)
    loss, stats = b2_loss(logp, torch.zeros_like(behavior), behavior, behavior, torch.tensor([1.0]), mask, 2, beta=0.0, naive=True)
    assert stats["w"] == 2 and stats["truncated"] == 0
    assert stats["clipped"] == 2
    loss.backward()
    assert logp.grad[0, 0] == 0


def test_b2_kl_term_value_and_gradient():
    torch.manual_seed(0)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    logp = (torch.randn(2, 4) * 0.5 - 1).requires_grad_(True)
    ref = logp.detach() + torch.randn(2, 4) * 0.3
    beta, n = 0.05, 5
    loss, stats = b2_loss(logp, logp.detach(), logp.detach(), ref, torch.zeros(2), mask, n, beta=beta)
    k = ref - logp.detach()
    assert stats["pg"] == 0
    assert math.isclose(stats["kl"], ((k.exp() - 1 - k) * mask).sum().item(), rel_tol=1e-6)
    loss.backward()
    assert torch.allclose(logp.grad, torch.where(mask, beta * (1 - k.exp()) / n, 0.0), atol=1e-7)
