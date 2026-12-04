# C2 toy bandit: samples come from a fixed behaviour policy mu that differs from the trained policy.
import pytest
import torch

from rl.losses import b2_loss, dpo_loss, group_advantages, is_mixed

MEANS = torch.tensor([0.1, 0.3, 0.9, 0.2, 0.5])
MU = torch.tensor([0.40, 0.20, 0.20, 0.10, 0.10])
BEST = 2


def sample(generator, groups=16, g=8):
    actions = torch.multinomial(MU.expand(groups, -1), g, replacement=True, generator=generator)
    rewards = (torch.rand(groups, g, generator=generator) < MEANS[actions]).float()
    return actions, rewards


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_c2_b2_converges_to_best_action_from_off_policy_samples(seed):
    generator = torch.Generator().manual_seed(seed)
    theta = torch.zeros(5, requires_grad=True)
    ref = torch.log_softmax(torch.zeros(5), -1)
    optimizer = torch.optim.Adam([theta], lr=0.05)
    for _ in range(60):
        actions, rewards = sample(generator)
        keep = [i for i in range(len(rewards)) if is_mixed(rewards[i])]
        actions = actions[keep].reshape(-1, 1)
        adv = torch.cat([group_advantages(rewards[i]) for i in keep])
        old = torch.log_softmax(theta.detach(), -1)[actions]
        behavior = torch.log(MU)[actions]
        mask = torch.ones_like(old, dtype=torch.bool)
        for _ in range(2):
            logp = torch.log_softmax(theta, -1)[actions]
            loss, _ = b2_loss(logp, old, behavior, ref[actions], adv, mask, mask.sum())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    policy = torch.softmax(theta.detach(), -1)
    assert int(policy.argmax()) == BEST
    assert policy[BEST] > 0.8


def test_c2_dpo_prefers_best_action_on_pairs_from_the_same_bandit():
    generator = torch.Generator().manual_seed(1)
    chosen, rejected = [], []
    for _ in range(20):
        actions, rewards = sample(generator)
        for a, r in zip(actions, rewards):
            if is_mixed(r):
                chosen.append(int(a[r == 1][0]))
                rejected.append(int(a[r == 0][0]))
    chosen, rejected = torch.tensor(chosen), torch.tensor(rejected)
    theta = torch.zeros(5, requires_grad=True)
    ref = torch.log_softmax(torch.zeros(5), -1)
    optimizer = torch.optim.Adam([theta], lr=0.05)
    for _ in range(300):
        logp = torch.log_softmax(theta, -1)
        loss, _, accuracy = dpo_loss(logp[chosen], logp[rejected], ref[chosen], ref[rejected], beta=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    policy = torch.softmax(theta.detach(), -1)
    assert int(policy.argmax()) == BEST
    assert accuracy > 0.5
