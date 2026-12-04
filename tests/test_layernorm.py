"""Model LayerNorms are torch.nn.LayerNorm and match it on a fixed tensor."""

import torch
from torch import nn

from munchkin.model import GPT, GPTConfig

FIXED = torch.tensor(
    [
        [0.2, -1.5, 3.0, 0.7],
        [4.0, 4.0, 4.0, 4.0],
        [-2.0, 0.0, 1.0, 0.5],
    ]
)
WEIGHT = torch.tensor([0.5, 1.5, -0.5, 2.0])
BIAS = torch.tensor([0.1, -0.2, 0.3, -0.4])


def norms_for(bias: bool) -> list[nn.Module]:
    model = GPT(
        GPTConfig(
            block_size=4,
            vocab_size=32,
            n_layer=1,
            n_head=1,
            n_embd=4,
            dropout=0.0,
            bias=bias,
        )
    )
    block = model.transformer.h[0]
    return [block.ln_1, block.ln_2, model.transformer.ln_f]


def test_model_layernorm_matches_torch_on_a_fixed_tensor():
    for use_bias in (False, True):
        for ours in norms_for(use_bias):
            assert type(ours) is nn.LayerNorm
            reference = nn.LayerNorm(4, bias=use_bias)
            with torch.no_grad():
                ours.weight.copy_(WEIGHT)
                reference.weight.copy_(WEIGHT)
                if use_bias:
                    ours.bias.copy_(BIAS)
                    reference.bias.copy_(BIAS)
            assert torch.equal(ours(FIXED), reference(FIXED))
            assert ours.state_dict().keys() == reference.state_dict().keys()
