"""Compiled checkpoints prefix every state-dict key with ``_orig_mod.``."""

import torch

from munchkin.model import GPT, GPTConfig


def tiny_config() -> GPTConfig:
    return GPTConfig(
        block_size=8,
        vocab_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
        bias=False,
    )


def test_from_checkpoint_strips_compile_prefix():
    torch.manual_seed(0)
    source = GPT(tiny_config())
    original = {
        key: value.detach().clone() for key, value in source.state_dict().items()
    }
    checkpoint = {
        "model_args": {
            "n_layer": source.config.n_layer,
            "n_head": source.config.n_head,
            "n_embd": source.config.n_embd,
            "block_size": source.config.block_size,
            "dropout": source.config.dropout,
            "bias": source.config.bias,
            "vocab_size": source.config.vocab_size,
            "gelu_approximate": source.config.gelu_approximate,
        },
        "model": {f"_orig_mod.{key}": value.clone() for key, value in original.items()},
    }
    caller_keys = set(checkpoint["model"])
    caller_values = {
        key: value.detach().clone() for key, value in checkpoint["model"].items()
    }
    loaded = GPT.from_checkpoint(checkpoint)
    assert set(checkpoint["model"]) == caller_keys
    for key, value in caller_values.items():
        assert torch.equal(checkpoint["model"][key], value)
    loaded_state = loaded.state_dict()
    assert set(loaded_state) == set(original)
    for key, value in original.items():
        assert torch.equal(loaded_state[key], value)
