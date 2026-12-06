# DPO, off-policy clipped policy gradient (B2) and naive B2, on per-token log-probabilities.
import math

import torch
import torch.nn.functional as F


def sequence_logprob(logp, mask):
    return (logp * mask).sum(dim=-1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    margin = beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected))
    loss = -F.logsigmoid(margin).mean()
    return loss, margin.detach().mean(), (margin.detach() > 0).float().mean()


def group_advantages(rewards, eps=1e-6):
    r = torch.as_tensor(rewards, dtype=torch.float64)
    return ((r - r.mean()) / (r.std(unbiased=False) + eps)).float()


def is_mixed(rewards):
    return len(set(float(x) for x in rewards)) > 1


def b2_loss(logp, old, behavior, ref, advantages, mask, n_tokens, clip=0.2, cap=2.0, beta=0.02, naive=False):
    if naive:
        old = behavior
    old, behavior, ref = old.detach(), behavior.detach(), ref.detach()
    log_ratio = torch.where(mask, logp - old, 0.0)
    ratio = torch.exp(log_ratio)
    log_w = torch.where(mask, old - behavior, 0.0)
    w = torch.ones_like(ratio) if naive else torch.exp(log_w).clamp(max=cap)
    a = advantages.unsqueeze(-1).to(ratio)
    surrogate = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    log_kappa = torch.where(mask, ref - logp, 0.0)
    k3 = torch.exp(log_kappa) - 1 - log_kappa
    pg = -(w * surrogate * mask).sum()
    kl = (k3 * mask).sum()
    loss = (pg + beta * kl) / n_tokens
    with torch.no_grad():
        stats = {
            "pg": pg.item(),
            "kl": kl.item(),
            "clipped": (((ratio > 1 + clip) | (ratio < 1 - clip)) & mask).sum().item(),
            "w": (w * mask).sum().item(),
            "truncated": 0 if naive else ((log_w > math.log(cap)) & mask).sum().item(),
            "tokens": mask.sum().item(),
            "max_abs_log_ratio": (log_ratio.abs() * mask).max().item(),
        }
    return loss, stats
