# Float32 arithmetic for the Hugging Face reference of C5. The weights stay bfloat16 (the checkpoint's own numbers, so
# nothing is rounded), the embeddings come out in float32 and every linear layer computes in float32, so an adapter
# applied unmerged with its float32 weights adds W x + (alpha / r) B A x with nothing rounded to bfloat16 in between,
# as llama.cpp does with its float32 activations. In plain bfloat16 the output of every layer is rounded to bfloat16
# after the adapter term is added (and a bfloat16 merge rounds the weights), which drops every part of a small update
# below half a bfloat16 step. Memory stays that of the bfloat16 model.
import torch
import torch.nn.functional as F


def float32_linear(self, x):
    return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def float32_compute(model):
    for m in model.modules():
        if type(m) is torch.nn.Linear:
            m.forward = float32_linear.__get__(m)
    embed = model.model.embed_tokens.forward
    model.model.embed_tokens.forward = lambda ids: embed(ids).float()
    return model
