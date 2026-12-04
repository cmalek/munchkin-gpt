"""Import does not build the GPT-2 encoder, and a failed download is not kept."""

from pathlib import Path

import pytest
import requests
import tiktoken

from munchkin.data import (
    DatasetLoader,
    ShakespeareCharDatasetLoader,
    ShakespeareDatasetLoader,
)


def test_import_does_not_construct_the_gpt2_encoder():
    assert not isinstance(DatasetLoader.encoder, tiktoken.Encoding)


def test_gpt2_encoder_loads_on_first_encode(monkeypatch):
    import munchkin.data as data

    calls = []

    class Fake:
        def encode_ordinary(self, text):
            return [1, 2]

    monkeypatch.setattr(
        data.tiktoken,
        "get_encoding",
        lambda name: calls.append(name) or Fake(),
    )
    encoder = data.DatasetLoader.encoder
    previous = getattr(encoder, "_encoding", None)
    if hasattr(encoder, "_encoding"):
        encoder._encoding = None
    try:
        assert encoder.encode_ordinary("hi") == [1, 2]
        assert calls == ["gpt2"]
        encoder.encode_ordinary("again")
        assert calls == ["gpt2"]
    finally:
        if hasattr(encoder, "_encoding"):
            encoder._encoding = previous


class _FailedResponse:
    text = "not the corpus"

    def raise_for_status(self):
        raise requests.HTTPError("404")


@pytest.mark.parametrize(
    "loader_cls",
    [ShakespeareDatasetLoader, ShakespeareCharDatasetLoader],
)
def test_failed_download_leaves_no_input_file(tmp_path, monkeypatch, loader_cls):
    directory = Path(tmp_path)
    settings = type(
        "Settings",
        (),
        {
            "output_dir": directory,
            "val_size": 0.25,
            "output_dtype": "uint16",
            "train_path": directory / "train.bin",
            "val_path": directory / "val.bin",
            "meta_path": directory / "meta.pkl",
        },
    )()
    monkeypatch.setattr(
        "munchkin.data.requests.get",
        lambda *args, **kwargs: _FailedResponse(),
    )
    loader = loader_cls(settings)
    with pytest.raises(requests.HTTPError):
        loader.tokenize()
    assert not (directory / "input.txt").exists()
