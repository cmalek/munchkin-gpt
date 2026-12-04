# crop_block_size position embeddings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `GPT.crop_block_size` shorten `transformer.wpe` instead of looking up `position_embeddings`.

**Architecture:** Leave the loader, the legacy `train.py` caller, and the attention-mask loop alone. Change the two `position_embeddings` lookups to `wpe`. Tests build a two-block CPU `GPT` with no corpus. This environment's torch 2.15 has `scaled_dot_product_attention`, so `AttentionHead` does not register `bias`; the test registers that buffer when it is missing and checks the slice.

**Tech Stack:** Python, pytest, torch. Interpreter `.venv/bin/pytest`.

**Spec:** `docs/superpowers/specs/2026-12-03-crop-block-size-design.md`

## Global Constraints

- Required check is `.venv/bin/pytest`. Coverage floor is 80% of `munchkin`.
- Line length is 88. Run `ruff format` on changed Python. Ruff and mypy are not a required gate.
- Tests stay on CPU. Do not train. Do not call `GPT.from_pretrained` or `GPTModelLoader`. Do not download.
- Do not weaken or delete an existing test.
- Do not edit the `crop_block_size` docstring. It already describes the surgery. No empty Napoleon sections.
- After the code change, run `graphify update .`. Do not stage `graphify-out/`.
- `git add` only the files named in the task. The worktree already has unrelated changes. Do not `git add -A`.

## Review Focus

These are the inputs a caller will actually hit. Each one has a test in the task that owns the code.

- A requested context shorter than the built context must return, and row 0 of `wpe` must be the old row 0. A fix that builds a new embedding, or that only assigns `config.block_size`, still has 8 weight rows. Pinned by `test_crop_block_size_keeps_wpe_prefix_and_mask`.
- The state-dict key must stay `transformer.wpe.weight`. A new `position_embeddings` attribute would not satisfy the forward that reads `wpe`. Pinned by the state-dict asserts in that test.
- Index `new` into the cropped table must raise `IndexError`. Forward of length `new` uses only indices `0 .. new-1`, so it still succeeds if the weight table was left at the old length and only the config changed. Pinned by `pytest.raises(IndexError)` in that test.
- A forward one token past the new block size must raise `AssertionError` from `GPT.forward`. Pinned by the length-4 call in that test.
- Each block's `attn.bias`, when present, must shrink to `(1, 1, new, new)` and keep its top-left values. Flash models have no buffer until the test registers one. Pinned by the mask loop in that test.
- A longer requested context must raise `AssertionError` with the config and the weight table unchanged. That assert already runs before the bad lookup, so this test passes on the unfixed code. It is not the red check. Pinned by `test_crop_block_size_rejects_a_longer_context`.

---

### Task 1: Crop `wpe` and an existing attention mask

**Files:**
- Create: `tests/test_crop_block_size.py`
- Modify: `munchkin/model.py` (`GPT.crop_block_size`, the two `self.transformer.position_embeddings` expressions)
- Test: `tests/test_crop_block_size.py`

**Interfaces:**
- Consumes: `GPT(GPTConfig)`, `GPT.crop_block_size(block_size: int) -> None`, `GPT.forward(input, targets=None) -> tuple[Tensor, Tensor | None]`, `transformer.wpe` as `nn.Embedding`.
- Produces: no new production function. After a successful crop to `new`, `config.block_size == new`, `wpe.weight` has `new` rows equal to the previous prefix, and each existing `attn.bias` buffer has shape `(1, 1, new, new)`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_crop_block_size.py` with this module. `n_embd` is 8 so `n_head` divides it (`AttentionHead` asserts `n_embd % n_head == 0`). The mask is a ramp, not `torch.tril`, so a slice that rebuilds a triangular mask fails `torch.equal`.

```python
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
```

- [ ] **Step 2: Run the shrink test to verify it fails**

Run:

```bash
.venv/bin/pytest tests/test_crop_block_size.py::test_crop_block_size_keeps_wpe_prefix_and_mask -v --override-ini='addopts='
```

Expected: FAIL with `AttributeError` matching `position_embeddings`. The unfixed method assigns `self.config.block_size` and then reads `self.transformer.position_embeddings`. Do not treat a passing longer-context test as evidence the crop works. That assert is above the bad lookup.

- [ ] **Step 3: Point the crop at `wpe`**

In `GPT.crop_block_size`, replace both `position_embeddings` lookups. Leave the assert, the config assignment, and the `attn.bias` loop as they are. Delete the `# type: ignore` on the slice.

```python
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(
            self.transformer.wpe.weight[:block_size]
        )
        for block in self.transformer.h:
            if hasattr(block.attn, "bias"):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]
```

- [ ] **Step 4: Run the new tests and the full suite**

Run:

```bash
.venv/bin/pytest tests/test_crop_block_size.py -v --override-ini='addopts='
```

Expected: both tests PASS.

Run: `.venv/bin/pytest -q`

Expected: all tests pass, coverage at or above 80%.

Run: `graphify update .`

Expected: exit 0. Do not stage `graphify-out/`.

- [ ] **Step 5: Format and commit**

Run: `.venv/bin/ruff format munchkin/model.py tests/test_crop_block_size.py`

```bash
git add munchkin/model.py tests/test_crop_block_size.py
git commit -m "$(cat <<'EOF'
fix: crop position embeddings on transformer.wpe

EOF
)"
```
