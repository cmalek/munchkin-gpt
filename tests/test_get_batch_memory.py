"""get_batch reads one batch from the memmap instead of caching the split."""

from types import SimpleNamespace

import numpy as np
import torch

from munchkin.data import Dataset
from munchkin.data import random as data_random
from munchkin.settings import TrainingSettings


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


def _reverse(seq):
    seq.reverse()


def stored_tensors(obj, seen=None) -> int:
    if seen is None:
        seen = set()
    if id(obj) in seen or isinstance(obj, (str, bytes, int, float, np.ndarray)):
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return 1
    if isinstance(obj, dict):
        values = obj.values()
    elif isinstance(obj, (list, tuple, set)):
        values = obj
    elif hasattr(obj, "__dict__"):
        values = vars(obj).values()
    else:
        return 0
    return sum(stored_tensors(value, seen) for value in values)


def test_get_batch_keeps_tensors_to_the_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(data_random, "shuffle", _reverse)
    block_size = 4
    n_windows = 10
    batch_size = 2
    length = n_windows * block_size + 1
    path = tmp_path / "tokens.bin"
    np.arange(length, dtype=np.uint16).tofile(path)
    tokens = np.memmap(path, dtype=np.uint16, mode="r")
    dataset = Dataset.__new__(Dataset)
    dataset.loader = SimpleNamespace(data={"train": tokens, "val": tokens})
    dataset.batches = {}
    dataset.batch_order = {}
    dataset.index = {}
    settings = batch_settings(batch_size, block_size)

    inputs, targets = dataset.get_batch("train", settings)

    assert inputs.shape == (batch_size, block_size)
    assert [int(row[0]) for row in inputs] == [36, 32]
    assert [int(row[0]) for row in targets] == [37, 33]
    assert stored_tensors(dataset) <= 2 * batch_size
