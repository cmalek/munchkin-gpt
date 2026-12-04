"""Scratch MLPs stay on erf GELU. A config that asks for tanh gets tanh."""

import pytest
import torch
from torch import nn

from munchkin.model import GPT, GPTConfig, MLP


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


def test_scratch_mlp_uses_erf_gelu():
    mlp = MLP(tiny_config())
    assert mlp.gelu.approximate == "none"


def test_mlp_matches_tanh_gelu_when_config_asks():
    torch.manual_seed(0)
    config = tiny_config()
    config.gelu_approximate = "tanh"
    mlp = MLP(config)
    mlp.eval()
    x = torch.linspace(-2.0, 2.0, 8).view(1, 1, 8)
    with torch.no_grad():
        hidden = mlp.c_fc(x)
        tanh_out = mlp.c_proj(nn.GELU(approximate="tanh")(hidden))
        erf_out = mlp.c_proj(nn.GELU()(hidden))
        actual = mlp(x)
    assert torch.allclose(actual, tanh_out)
    assert not torch.allclose(actual, erf_out)


def test_from_pretrained_requests_tanh_gelu(monkeypatch):
    captured = {}

    def capture(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop before weights")

    monkeypatch.setattr("munchkin.model.GPTConfig", capture)
    with pytest.raises(RuntimeError, match="stop before weights"):
        GPT.from_pretrained("gpt2")
    assert captured["gelu_approximate"] == "tanh"


def _checkpoint(config: GPTConfig) -> dict:
    model = GPT(config)
    return {
        "model_args": {
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "block_size": config.block_size,
            "dropout": config.dropout,
            "bias": config.bias,
            "vocab_size": config.vocab_size,
            "gelu_approximate": config.gelu_approximate,
        },
        "model": model.state_dict(),
    }


def test_from_checkpoint_restores_tanh_gelu():
    config = tiny_config()
    config.gelu_approximate = "tanh"
    loaded = GPT.from_checkpoint(_checkpoint(config))
    assert loaded.transformer.h[0].mlp.gelu.approximate == "tanh"


def test_from_checkpoint_without_gelu_key_stays_erf():
    config = tiny_config()
    checkpoint = _checkpoint(config)
    del checkpoint["model_args"]["gelu_approximate"]
    loaded = GPT.from_checkpoint(checkpoint)
    assert loaded.transformer.h[0].mlp.gelu.approximate == "none"
