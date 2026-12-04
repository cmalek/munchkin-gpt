"""crop_block_size keeps the position-embedding prefix and the causal mask."""

import pytest
import torch

from munchkin.model import GPT, GPTConfig


def tiny_gpt() -> GPT:
    return GPT(
        GPTConfig(
            block_size=8,
            vocab_size=32,
            n_layer=2,
            n_head=1,
            n_embd=8,
            dropout=0.0,
            bias=False,
        )
    )


def test_crop_block_size_keeps_wpe_prefix_and_mask():
    model = tiny_gpt()
    prefix = model.transformer.wpe.weight.detach().clone()
    tied = model.transformer.wte.weight
    assert tied is model.lm_head.weight
    masks = []
    for block in model.transformer.h:
        if hasattr(block.attn, "bias"):
            masks.append(block.attn.bias.detach().clone())
        else:
            mask = torch.arange(64, dtype=torch.float32).view(1, 1, 8, 8)
            block.attn.register_buffer("bias", mask)
            masks.append(mask)

    model.crop_block_size(3)

    weight = model.transformer.wpe.weight
    assert model.config.block_size == 3
    assert tuple(weight.shape) == (3, 8)
    assert torch.equal(weight, prefix[:3])
    assert model.transformer.wte.weight is tied
    state = model.state_dict()
    assert "transformer.wpe.weight" in state
    assert not any("position_embeddings" in key for key in state)
    with pytest.raises(IndexError, match="index out of range"):
        model.transformer.wpe(torch.tensor([3]))

    model.eval()
    tokens = torch.randint(0, 32, (2, 3))
    logits, loss = model(tokens, tokens)
    assert tuple(logits.shape) == (2, 3, 32)
    assert loss is not None
    assert torch.isfinite(loss)
    with pytest.raises(AssertionError):
        model(torch.randint(0, 32, (2, 4)))

    for block, mask in zip(model.transformer.h, masks, strict=True):
        cropped = block.attn.bias
        assert tuple(cropped.shape) == (1, 1, 3, 3)
        assert torch.equal(cropped, mask[:, :, :3, :3])


def test_crop_block_size_rejects_a_longer_context():
    model = tiny_gpt()
    with pytest.raises(AssertionError):
        model.crop_block_size(9)
    assert model.config.block_size == 8
    assert tuple(model.transformer.wpe.weight.shape) == (8, 8)
