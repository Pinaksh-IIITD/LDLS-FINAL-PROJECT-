# C3: our DPO loss is log 2 when pi_theta = pi_ref, and matches TRL's DPOTrainer loss code on 8 hand-built pairs.
import math
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from rl.common import completion_logprobs, load_policy, tiny_model
from rl.losses import dpo_loss, sequence_logprob

PROMPT = [128000, 128006, 9125, 128007, 271, 1234, 5678, 128009, 128006, 882, 128007, 271]
PAIRS = [
    ([14196, 4513, 198, 128009], [40, 1097, 539, 2771, 128009]),
    ([4963, 836, 4393, 4236, 128009], [4963, 220, 16, 128009]),
    ([4963, 1797, 29771, 4393, 6299, 128009], [4963, 353, 4393, 6299, 128009]),
    ([14196, 4513, 2079, 13, 5257, 128009], [14196, 4513, 2079, 128009]),
    ([4963, 836, 4393, 4236, 5401, 2068, 284, 364, 33, 128009], [4963, 836, 4393, 4236, 128009]),
    ([4963, 4392, 7, 9, 8, 4393, 4236, 128009], [4963, 4392, 7, 9, 8, 128009]),
    ([4963, 836, 11, 2068, 4393, 4236, 128009], [4963, 836, 2068, 4236, 128009]),
    ([4963, 836, 4393, 4236, 15888, 7866, 836, 128009], [4963, 836, 4393, 4236, 15888, 7866, 2068, 128009]),
]
BETA = 0.1


def perturbed_policy():
    torch.manual_seed(0)
    model = load_policy(tiny_model())
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 5.0)
    model.eval()
    return model


def our_logprobs(model, pairs):
    policy, ref = [], []
    for chosen, rejected in pairs:
        logp, mask = completion_logprobs(model, PROMPT, [chosen, rejected])
        with torch.no_grad(), model.disable_adapter():
            ref_logp, _ = completion_logprobs(model, PROMPT, [chosen, rejected])
        policy.append((logp, mask))
        ref.append(sequence_logprob(ref_logp, mask))
    return policy, torch.stack(ref)


def trl_loss(policy, ref, beta):
    from trl import DPOConfig, DPOTrainer
    args = DPOConfig(output_dir="unused", beta=beta, precompute_ref_log_probs=True, report_to=[], use_cpu=True)
    length = max(len(PROMPT) + m.shape[1] for _, m in policy)
    rows = [(logp[k], mask[k]) for k in (0, 1) for logp, mask in policy]
    completion_mask = torch.zeros(len(rows), length, dtype=torch.long)
    for i, (lp, m) in enumerate(rows):
        completion_mask[i, len(PROMPT):len(PROMPT) + int(m.sum())] = 1
    rows_lp = torch.stack([torch.cat([torch.zeros(len(PROMPT) - 1), lp[:int(m.sum())],
                                      torch.zeros(length - len(PROMPT) - int(m.sum()))]) for lp, m in rows])

    def model(**kwargs):
        return SimpleNamespace(log_probs=rows_lp, entropy=torch.zeros_like(rows_lp),
                               mean_logits=torch.zeros_like(rows_lp), is_top1=torch.zeros_like(rows_lp, dtype=torch.bool))

    accelerator = SimpleNamespace(device=torch.device("cpu"), gather=lambda x: x, gather_for_metrics=lambda x: x)
    trainer = SimpleNamespace(
        model=SimpleNamespace(training=True), accelerator=accelerator, aux_loss_enabled=False,
        precompute_ref_logps=args.precompute_ref_log_probs, loss_types=args.loss_type,
        loss_weights=args.loss_weights or [1.0] * len(args.loss_type), ld_alpha=args.ld_alpha,
        f_divergence_type=args.f_divergence_type, beta=args.beta, use_weighting=args.use_weighting,
        _metrics=defaultdict(lambda: defaultdict(list)), _total_train_tokens=0, _tp_size=1)
    inputs = {"input_ids": torch.zeros(len(rows), length, dtype=torch.long),
              "attention_mask": torch.ones(len(rows), length, dtype=torch.long),
              "completion_mask": completion_mask, "ref_chosen_logps": ref[:, 0], "ref_rejected_logps": ref[:, 1]}
    loss = DPOTrainer._compute_loss(trainer, model, inputs, False)
    return loss, trainer._metrics["train"]


def test_c3_dpo_is_log2_with_a_fresh_adapter():
    model = load_policy(tiny_model())
    model.eval()
    policy, ref = our_logprobs(model, PAIRS)
    seq = torch.stack([sequence_logprob(lp, m) for lp, m in policy])
    loss, margin, accuracy = dpo_loss(seq[:, 0], seq[:, 1], ref[:, 0], ref[:, 1], beta=BETA)
    assert abs(loss.item() - math.log(2)) < 1e-6
    assert margin.item() == 0


@pytest.mark.parametrize("beta", [BETA, 1.0])
def test_c3_matches_trl_dpo_trainer_on_8_pairs(beta):
    pytest.importorskip("trl")
    model = perturbed_policy()
    policy, ref = our_logprobs(model, PAIRS)
    seq = torch.stack([sequence_logprob(lp, m) for lp, m in policy])
    ours, margin, accuracy = dpo_loss(seq[:, 0], seq[:, 1], ref[:, 0], ref[:, 1], beta=beta)
    params = [p for p in model.parameters() if p.requires_grad]
    our_grads = torch.autograd.grad(ours, params, retain_graph=True)

    theirs, metrics = trl_loss(policy, ref, beta)
    their_grads = torch.autograd.grad(theirs, params)
    print(f"beta {beta} ours {ours.item():.8f} trl {theirs.item():.8f} margin {margin.item():.6f} accuracy {accuracy.item():.3f}")
    assert len(PAIRS) == 8
    assert abs(margin.item()) > 1e-3 and 0 < accuracy.item() < 1
    assert abs(ours.item() - theirs.item()) < 1e-4
    assert abs(margin.item() - metrics["rewards/margins"][0]) < 1e-4
    assert abs(accuracy.item() - metrics["rewards/accuracies"][0]) < 1e-6
    for a, b in zip(our_grads, their_grads):
        assert torch.allclose(a, b, atol=1e-6)
