# crop_block_size position embeddings

`GPT.crop_block_size` shortens a loaded model when the requested context is smaller than the context the weights were built with. Position embeddings are the `wpe` entry of `self.transformer`. This spec covers that lookup, the rows it keeps, and the attention mask slice that already uses the real buffer name.

## Out of scope

- Do not change `nn.GELU()` in `MLP`. That is a separate pretrained-activation defect.
- Do not change `_orig_mod.` stripping in `GPT.from_checkpoint`.
- Do not change `GPTModelLoader.new` or root `train.py`. Both already call `crop_block_size` when the requested block size is smaller. Fixing the method fixes both callers.
- Do not remove the second `model.config.block_size = ...` assignment in `GPTModelLoader.new`.
- Do not download GPT-2 weights and do not call `from_pretrained` from a test.
- Do not remove `# mypy: disable-error-code="operator, union-attr"` at the top of `munchkin/model.py`. The inline `# type: ignore` on the bad lookup goes away with that lookup. Mypy is not a required gate.
- Do not rebuild `wpe` as a new `nn.Embedding`. `num_embeddings` may stay at the old width. `F.embedding` checks the weight row count.

## Contract

`old` is `self.config.block_size` before the call. `new` is the argument.

- If `new > old`, raise `AssertionError` before any attribute write. `config.block_size` and `wpe.weight.shape` stay at `old`.
- If `new <= old`, set `config.block_size` to `new`.
- Replace `transformer.wpe.weight` with an `nn.Parameter` of the first `new` rows. Those rows are the same values as before the call. The parameter stays `transformer.wpe.weight` in the state dict. No key contains `position_embeddings`.
- `transformer.wte.weight` stays the same object as `lm_head.weight`.
- `wpe(torch.tensor([new]))` raises `IndexError`.
- A forward of shape `(batch, new)` still returns finite logits. A forward of shape `(batch, new + 1)` raises `AssertionError`.
- For each block, if `block.attn` has a `bias` buffer, replace it with `bias[:, :, :new, :new]`. This torch build (2.15) takes the flash path, so a freshly built `AttentionHead` has no `bias`. The crop loop still has to slice a buffer when one is present.

## Tests

CPU only. Build a `GPT` with `GPTConfig(block_size=8, vocab_size=32, n_layer=2, n_head=1, n_embd=8, dropout=0.0, bias=False)`. Do not train, do not read a corpus, and do not download. On a module that has no `attn.bias`, register an 8 by 8 buffer under that name before cropping, so the mask branch is exercised on the flash path.
