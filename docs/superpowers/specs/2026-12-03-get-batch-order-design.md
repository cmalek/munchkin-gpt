# get_batch window order

`Dataset.get_batch` serves non-overlapping token windows from one split. `chunk` builds those windows. This spec covers only the order in which `get_batch` returns them.

## Out of scope

- Do not change `chunk`, including the full-split int64 cache.
- Do not change root `train.py`, `bench.py`, or the device transfer at the end of `get_batch`.
- Do not reshuffle when the cursor wraps.
- Do not invalidate the cache when `block_size` changes. That stays a separate defect.

## Contract

`n` is the number of windows `chunk` returns for the split. `B` is `settings.batch_size`.

- On the first request for a split, build the windows, copy their keys into `batch_order[split]`, shuffle that list once, and set `index[split]` to 0.
- Each later call reads the next `B` keys from that list, wrapping with modulo `n`. The row `i` of the returned batch is window `batch_order[(index + i) % n]`.
- Then set `index` to `(index + B) % n`.
- Both tensors have shape `(B, block_size)`. The target row is the one-token shift already stored on that window.
- Train and val keep separate orders and cursors.
- If `n` is 0, raise `ValueError` before `torch.stack`. The message is `no full windows for split {split!r} at block_size {settings.block_size}`.
- If `B > n` and `n > 0`, repeat windows inside the batch. Do not raise `KeyError`.

## Tests

CPU only. Do not train, do not read shipped bins, and do not download. Build the `Dataset` with `Dataset.__new__` and a numpy token array. Force the shuffle to reverse the key list by replacing `munchkin.data.random.shuffle`.
