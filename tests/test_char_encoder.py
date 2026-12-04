"""Each character loader owns its alphabet."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from munchkin.data import Dataset, ShakespeareCharDatasetLoader


def char_settings(directory: Path) -> SimpleNamespace:
    return SimpleNamespace(
        output_dir=directory,
        val_size=0.25,
        output_dtype=np.uint16,
        train_path=directory / "train.bin",
        val_path=directory / "val.bin",
        meta_path=directory / "meta.pkl",
    )


def test_char_loader_name_is_the_dataset_string():
    assert ShakespeareCharDatasetLoader.dataset_name == "shakespeare_char"


def test_char_loaders_keep_separate_alphabets(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    (first_dir / "input.txt").write_text("ab" * 40, encoding="utf-8")
    (second_dir / "input.txt").write_text("cdef" * 40, encoding="utf-8")
    first = ShakespeareCharDatasetLoader(char_settings(first_dir))
    second = ShakespeareCharDatasetLoader(char_settings(second_dir))
    first.tokenize()
    first_vocab = dict(first.encoder.vocab)
    second.tokenize()
    assert first.encoder is not second.encoder
    assert first.encoder.vocab == first_vocab
    assert set(first.encoder.vocab) == {"a", "b"}
    assert set(second.encoder.vocab) == {"c", "d", "e", "f"}


def test_get_tokenizer_char_is_not_shared():
    first = Dataset.get_tokenizer("shakespeare_char")
    second = Dataset.get_tokenizer("shakespeare_char")
    assert first is not second
    assert first.name == "char"
