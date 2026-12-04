"""Attention dropout is off while the module is evaluating."""

import torch

from munchkin.model import GPT, GPTConfig


def tiny(dropout: float) -> GPT:
    return GPT(
        GPTConfig(
            block_size=8,
            vocab_size=32,
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=dropout,
            bias=False,
        )
    )


def test_eval_forwards_match_when_dropout_is_set():
    torch.manual_seed(0)
    model = tiny(0.5)
    model.eval()
    tokens = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        first, _ = model(tokens)
        second, _ = model(tokens)
    assert torch.equal(first, second)


def test_train_forwards_differ_when_dropout_is_set():
    torch.manual_seed(0)
    model = tiny(0.9)
    model.train()
    tokens = torch.randint(0, 32, (8, 8))
    first, _ = model(tokens)
    second, _ = model(tokens)
    assert not torch.equal(first, second)
