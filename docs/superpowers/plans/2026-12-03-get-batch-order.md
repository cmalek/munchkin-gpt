# get_batch window order Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `Dataset.get_batch` walk its shuffled window order, including the last window, and reject a split that has no full windows.

**Architecture:** Leave `chunk` and the CUDA/CPU device transfer alone. Replace the index arithmetic in `get_batch` with a cursor into `batch_order`. Tests build a `Dataset` without loading a corpus, and replace `munchkin.data.random.shuffle` with a list reverse so the expected keys are fixed.

**Tech Stack:** Python, pytest, numpy, torch, pydantic-settings. Interpreter `.venv/bin/pytest`.

**Spec:** `docs/superpowers/specs/2026-12-03-get-batch-order-design.md`

## Global Constraints

- Required check is `.venv/bin/pytest`. Coverage floor is 80% of `munchkin`.
- Line length is 88. Run `ruff format` on changed Python. Ruff and mypy are not a required gate.
- Tests stay on CPU. Do not run a published training schedule. Do not point tests at OpenWebText or any download.
- Do not weaken or delete an existing test.
- Napoleon docstring on the changed function: add a `Raises:` section, no empty sections.
- After the code change, run `graphify update .`. Do not stage `graphify-out/`.
- `git add` only the files named in that task. The worktree already has unrelated changes. Do not `git add -A`.

## Review Focus

These are the inputs a caller will actually hit. Each one has a test in the task that owns the code.

- A validation split whose window count is not a multiple of `batch_size` must still serve the last window on the wrap, not skip it. Pinned by `test_get_batch_follows_shuffled_order`.
- The shuffle must change which window is row 0. A correct exclusive end over keys `0..n-1` would still cover every key and hide a shuffle that is still ignored. Pinned by the first batch of that same test.
- Train and val must not share a cursor. Pinned by `test_get_batch_splits_do_not_share_a_cursor`.
- One window and a larger batch must repeat that window and keep shape `(batch_size, block_size)`. A batch bigger than the window count must wrap inside that batch instead of raising `KeyError`. Pinned by `test_get_batch_repeats_when_batch_exceeds_windows` in Task 1.
- A split shorter than one full window must raise `ValueError`. After Task 1 the unfixed path is `ZeroDivisionError` from modulo 0, not the old `torch.stack([])` error. Pinned by `test_get_batch_empty_split_raises`.

---

### Task 1: Cyclic shuffled order

**Files:**
- Modify: `munchkin/data.py` (`Dataset.get_batch`, the block that currently starts at the `start = self.index[split]` assignment and ends at the `self.index[split] = end` assignment)
- Modify: `tests/test_shakespeare_char.py`
- Test: `tests/test_shakespeare_char.py`

**Interfaces:**
- Consumes: existing `Dataset.chunk`, `Dataset.batch_order`, `Dataset.index`, `Dataset.get_batch(split, settings) -> tuple[Tensor, Tensor]`
- Produces: `windows_dataset(n_windows: int, block_size: int) -> Dataset` and `batch_settings(batch_size: int, block_size: int) -> TrainingSettings` in the test module. Later tasks call these. `get_batch` still has the same signature. For `n > 0`, row `i` is window `batch_order[(index + i) % n]`, and `index` becomes `(index + batch_size) % n`.

- [ ] **Step 1: Write the failing tests**

Add `random as data_random` to the existing `from munchkin.data import ...` block. Add `from types import SimpleNamespace` and `import numpy as np` with the other imports. Then add the helpers and the three tests. Token `k * block_size` is the first token of window `k` because the tokens are `numpy.arange`. The full 20-key sequence is required: a check that only counts keys still passes if `shuffle` runs again on every call.

```python
def batch_settings(batch_size: int, block_size: int) -> TrainingSettings:
    return TrainingSettings(
        _env_file=None,
        dataset="shakespeare_char",
        device="cpu",
        dtype="float32",
        batch_size=batch_size,
        block_size=block_size,
        compile=False,
    )


def windows_dataset(n_windows: int, block_size: int) -> Dataset:
    length = n_windows * block_size + 1 if n_windows else block_size
    tokens = np.arange(length, dtype=np.uint16)
    dataset = Dataset.__new__(Dataset)
    dataset.loader = SimpleNamespace(data={"train": tokens, "val": tokens})
    dataset.batches = {}
    dataset.batch_order = {}
    dataset.index = {}
    return dataset


def _reverse(seq):
    seq.reverse()


def test_get_batch_follows_shuffled_order(monkeypatch):
    monkeypatch.setattr(data_random, "shuffle", _reverse)
    block_size = 4
    batch_size = 4
    n_windows = 10
    dataset = windows_dataset(n_windows, block_size)
    settings = batch_settings(batch_size, block_size)
    seen = []
    for _ in range(5):
        inputs, targets = dataset.get_batch("train", settings)
        assert inputs.shape == (batch_size, block_size)
        assert targets.shape == (batch_size, block_size)
        keys = [int(row[0]) // block_size for row in inputs]
        for key, target in zip(keys, targets):
            assert int(target[0]) == key * block_size + 1
        seen.extend(keys)
    assert seen == [
        9, 8, 7, 6,
        5, 4, 3, 2,
        1, 0, 9, 8,
        7, 6, 5, 4,
        3, 2, 1, 0,
    ]
    assert dataset.index["train"] == 0


def test_get_batch_splits_do_not_share_a_cursor(monkeypatch):
    monkeypatch.setattr(data_random, "shuffle", _reverse)
    block_size = 4
    batch_size = 4
    dataset = windows_dataset(10, block_size)
    settings = batch_settings(batch_size, block_size)
    train_first, _ = dataset.get_batch("train", settings)
    val_first, _ = dataset.get_batch("val", settings)
    train_second, _ = dataset.get_batch("train", settings)
    val_second, _ = dataset.get_batch("val", settings)
    def keys(batch):
        return [int(row[0]) // block_size for row in batch]
    assert keys(train_first) == [9, 8, 7, 6]
    assert keys(val_first) == [9, 8, 7, 6]
    assert keys(train_second) == [5, 4, 3, 2]
    assert keys(val_second) == [5, 4, 3, 2]


def test_get_batch_repeats_when_batch_exceeds_windows(monkeypatch):
    monkeypatch.setattr(data_random, "shuffle", _reverse)
    one = windows_dataset(1, 4)
    settings = batch_settings(3, 4)
    inputs, targets = one.get_batch("train", settings)
    assert inputs.shape == (3, 4)
    assert [int(row[0]) // 4 for row in inputs] == [0, 0, 0]
    assert [int(row[0]) for row in targets] == [1, 1, 1]

    five = windows_dataset(5, 4)
    wide = batch_settings(12, 4)
    inputs, _ = five.get_batch("train", wide)
    assert [int(row[0]) // 4 for row in inputs] == (
        [4, 3, 2, 1, 0] * 2 + [4, 3]
    )
```

- [ ] **Step 2: Run the new test to verify it fails**

Run: `.venv/bin/pytest tests/test_shakespeare_char.py::test_get_batch_follows_shuffled_order -v --override-ini='addopts='`

`--override-ini` is only for this red run. The project addopts fail the process when coverage of one test is under 80%, which would hide the assertion failure.

Expected: FAIL. The first four served keys are `[0, 1, 2, 3]`, not `[9, 8, 7, 6]`. The current code indexes raw keys and ignores the reversed order. Against this same harness it also never serves key 9.

- [ ] **Step 3: Implement the cursor in `Dataset.get_batch`**

Keep the cache fill, the one shuffle, and the device transfer. Replace the arithmetic between them. For `n = len(self.batch_order[split])` greater than 0, take `batch_size` keys with `(self.index[split] + i) % n`, stack those windows' inputs and targets, then set `self.index[split] = (self.index[split] + settings.batch_size) % n`. Do not add a branch for `n == 0` in this task. Do not change `chunk`.

Update the `get_batch` docstring so `Returns:` says both tensors have shape `(batch_size, block_size)`. Leave `Raises:` for Task 2.

- [ ] **Step 4: Run the three new tests and the existing suite**

Run: `.venv/bin/pytest tests/test_shakespeare_char.py::test_get_batch_follows_shuffled_order tests/test_shakespeare_char.py::test_get_batch_splits_do_not_share_a_cursor tests/test_shakespeare_char.py::test_get_batch_repeats_when_batch_exceeds_windows -v --override-ini='addopts='`

Expected: all three PASS. The repeat test is red before this step (`RuntimeError` for one window, `KeyError: 5` for five windows and batch 12) and green once the cursor wraps.

Run: `.venv/bin/pytest -q`

Expected: all tests pass, and the coverage line is at or above 80%. The existing toy test still asks `get_batch` for shape `(2, 16)` once.

- [ ] **Step 5: Format and commit**

Run: `.venv/bin/ruff format munchkin/data.py tests/test_shakespeare_char.py`

```bash
git add munchkin/data.py tests/test_shakespeare_char.py
git commit -m "$(cat <<'EOF'
fix: walk the shuffled window order in get_batch

EOF
)"
```

### Task 2: Empty split

**Files:**
- Modify: `munchkin/data.py` (`Dataset.get_batch`)
- Modify: `tests/test_shakespeare_char.py`
- Test: `tests/test_shakespeare_char.py`

**Interfaces:**
- Consumes: `windows_dataset` and `batch_settings` from Task 1. `get_batch` cursor from Task 1.
- Produces: `get_batch` raises `ValueError` when `chunk` returns no windows. Message: `no full windows for split {split!r} at block_size {settings.block_size}`.

- [ ] **Step 1: Write the failing tests**

```python
def test_get_batch_empty_split_raises(monkeypatch):
    monkeypatch.setattr(data_random, "shuffle", _reverse)
    dataset = windows_dataset(0, 4)
    settings = batch_settings(2, 4)
    with pytest.raises(ValueError, match="no full windows for split 'train'"):
        dataset.get_batch("train", settings)
```

- [ ] **Step 2: Run the empty-split test to verify it fails**

Run: `.venv/bin/pytest tests/test_shakespeare_char.py::test_get_batch_empty_split_raises -v --override-ini='addopts='`

Expected: FAIL. pytest reports that `ValueError` did not happen. After Task 1 the exception is `ZeroDivisionError` from `% 0`. Do not look for the old `RuntimeError` from `torch.stack([])`.

- [ ] **Step 3: Raise when there are no windows**

After `chunk` fills `self.batches[split]`, if that mapping is empty, raise `ValueError` with the message in the Interfaces block. Do this before the modulo. Add `Raises:` to the `get_batch` docstring for that `ValueError`. Leave the modulo path from Task 1 in place for `n > 0`.

- [ ] **Step 4: Run the new tests and the full suite**

Run: `.venv/bin/pytest tests/test_shakespeare_char.py::test_get_batch_empty_split_raises tests/test_shakespeare_char.py::test_get_batch_repeats_when_batch_exceeds_windows -v --override-ini='addopts='`

Expected: both PASS. The repeat test is the Task 1 regression, run again here.

Run: `.venv/bin/pytest -q`

Expected: all tests pass, coverage at or above 80%.

Run: `graphify update .`

Expected: exit 0. Do not stage `graphify-out/`.

- [ ] **Step 5: Format and commit**

Run: `.venv/bin/ruff format munchkin/data.py tests/test_shakespeare_char.py`

```bash
git add munchkin/data.py tests/test_shakespeare_char.py
git commit -m "$(cat <<'EOF'
fix: reject a get_batch split that has no windows

EOF
)"
```
