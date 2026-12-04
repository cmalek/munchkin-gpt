"""Character-corpus checks. Toy model, CPU, no published schedule."""

import math
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from munchkin.cli import cli
from munchkin.data import (
    CharTokenizer,
    Dataset,
    DatasetSettings,
    ShakespeareCharDatasetLoader,
    ShakespeareDatasetLoader,
    random as data_random,
)
from munchkin.generate import GPTGenerator
from munchkin.model import GPTModelLoader
from munchkin.settings import InferenceSettings, TrainingSettings
from munchkin.train import GPTTrainer
from munchkin.utils import pprint_dict

ENV = Path("etc/training/shakespeare-char.env")
CHAR_TEXT = Path("etc/dataset/shakespeare_char/input.txt")
TOY_NAME = "pytest-toy"
TOY_ENV = Path("etc/training") / f"{TOY_NAME}.env"
CHECKPOINT_DIR = Path("models") / TOY_NAME


def toy_settings() -> TrainingSettings:
    settings = TrainingSettings(
        _env_file=ENV,
        name=TOY_NAME,
        device="cpu",
        dtype="float32",
        n_layer=1,
        n_head=1,
        n_embd=32,
        block_size=16,
        batch_size=2,
        max_iters=2,
        eval_iters=1,
        compile=False,
        wandb_log=False,
        gradient_accumulation_steps=1,
    )
    assert settings.n_layer == 1
    assert settings.device == "cpu"
    assert settings.max_iters == 2
    assert settings.eval_iters == 1
    return settings


@pytest.fixture(scope="module")
def trained():
    settings = toy_settings()
    trainer = GPTTrainer(settings)
    trainer.train()
    trainer.save_checkpoint()
    TOY_ENV.write_text(
        "DATASET=shakespeare_char\nNAME=pytest-toy\nDEVICE=cpu\nCOMPILE=False\n",
        encoding="utf-8",
    )
    try:
        yield trainer
    finally:
        TOY_ENV.unlink(missing_ok=True)
        if CHECKPOINT_DIR.exists():
            for path in CHECKPOINT_DIR.iterdir():
                path.unlink()
            CHECKPOINT_DIR.rmdir()


def test_char_tokenizer_roundtrip():
    text = CHAR_TEXT.read_text(encoding="utf-8")[:200]
    tokenizer = CharTokenizer()
    tokenizer.build_vocabulary(text)
    sample = text[:20]
    assert tokenizer.decode(tokenizer.encode(sample)) == sample

    stored = CharTokenizer()
    stored.load_vocabulary("shakespeare_char")
    assert stored.n_vocab > 1
    assert stored.decode(stored.encode("The")) == "The"


def test_bpe_encodes_short_string():
    encoder = ShakespeareDatasetLoader.encoder
    text = "To be, or not to be"
    ids = encoder.encode_ordinary(text)
    assert ids
    assert all(isinstance(token, int) for token in ids)
    assert encoder.decode(ids) == text
    assert Dataset.get_tokenizer("shakespeare") is encoder
    assert Dataset.get_tokenizer("shakespeare_char").name == "char"


def test_tokenize_writes_bins_outside_shipped_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(
        DatasetSettings,
        "output_dir",
        property(lambda self: tmp_path),
    )
    (tmp_path / "input.txt").write_text("abcabcabc\n" * 20, encoding="utf-8")
    settings = DatasetSettings(
        dataset="shakespeare_char",
        val_size=0.25,
        dataset_dtype="uint16",
    )
    ShakespeareCharDatasetLoader.encoder = CharTokenizer()
    ShakespeareCharDatasetLoader(settings).tokenize()
    ShakespeareCharDatasetLoader.encoder = CharTokenizer()
    meta = pickle.loads((tmp_path / "meta.pkl").read_bytes())
    assert meta["vocab_size"] == 4
    assert (tmp_path / "train.bin").stat().st_size > 0
    assert (tmp_path / "val.bin").stat().st_size > 0

    (tmp_path / "input.txt").write_text("To be or not.\n" * 30, encoding="utf-8")
    bpe_settings = DatasetSettings(
        dataset="shakespeare",
        val_size=0.25,
        dataset_dtype="uint16",
    )
    ShakespeareDatasetLoader(bpe_settings).tokenize()
    assert (tmp_path / "train.bin").stat().st_size > 0


def test_settings_toy_override():
    settings = toy_settings()
    assert settings.dataset == "shakespeare_char"
    assert settings.device_type == "cpu"
    assert settings.dtype == "float32"
    assert settings.out_dir == CHECKPOINT_DIR.resolve()
    assert settings.tokens_per_iter == 32
    assert settings.random_seed == settings.seed
    with settings.context:
        pass

    downgraded = InferenceSettings(device="cpu", dtype="bfloat16")
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        assert downgraded.dtype == "float16"

    distributed = TrainingSettings(
        _env_file=ENV,
        ddp=True,
        gradient_accumulation_steps=2,
        ddp_world_size=2,
    )
    assert distributed.device == "cuda:0"
    assert distributed.gradient_accumulation_steps == 1


def test_pprint_dict():
    pprint_dict({}, title="Empty")
    pprint_dict({"outer": {"inner": 1}}, title="Nested", align=8)


def test_cli_lists_and_rejects_unknown():
    runner = CliRunner()
    listed = runner.invoke(cli, ["model", "list-configs"])
    assert listed.exit_code == 0
    assert "shakespeare-char" in listed.output

    datasets = runner.invoke(cli, ["data", "list-configs"])
    assert datasets.exit_code == 0
    assert "shakespeare_char" in datasets.output

    version = runner.invoke(cli, ["--version"])
    assert version.exit_code == 0
    assert "0.1.0" in version.output

    missing_train = runner.invoke(cli, ["model", "train", "no-such-config"])
    assert missing_train.exit_code != 0
    missing_data = runner.invoke(cli, ["data", "process", "no-such-config"])
    assert missing_data.exit_code != 0
    missing_eval = runner.invoke(cli, ["model", "evaulate", "no-such-config"])
    assert missing_eval.exit_code != 0
    missing_gen = runner.invoke(cli, ["model", "generate", "no-such-config"])
    assert missing_gen.exit_code != 0


def test_unknown_init_from():
    with pytest.raises(ValueError, match="Unknown init_from"):
        GPTModelLoader().new(toy_settings(), init_from="nope", vocab_size=65)


def test_toy_train_and_generate(trained):
    trainer = trained
    assert trainer.iter_num == 3

    inputs, targets = trainer.dataset.get_batch("train", trainer.settings)
    assert inputs.shape == (2, 16)
    assert targets.shape == (2, 16)
    logits, loss = trainer.model(inputs, targets)
    assert logits.shape[0] == 2
    assert math.isfinite(float(loss.detach()))

    infer_logits, infer_loss = trainer.model(inputs)
    assert infer_loss is None
    assert infer_logits.shape[1] == 1

    trainer.iter_num = 0
    assert trainer.learning_rate == 0
    trainer.iter_num = 200
    mid = trainer.learning_rate
    assert trainer.settings.min_lr <= mid <= trainer.settings.learning_rate
    trainer.iter_num = trainer.settings.lr_decay_iters + 1
    assert trainer.learning_rate == trainer.settings.min_lr
    trainer.settings.decay_lr = False
    assert trainer.learning_rate == trainer.settings.learning_rate

    mfu = trainer.model.estimate_mfu(1, 0.1)
    assert mfu > 0

    generator = GPTGenerator(
        TOY_NAME,
        device="cpu",
        compile=False,
        temperature=1.0,
        top_k=5,
        random_seed=1,
    )
    text = generator.generate("A", max_new_tokens=2)
    assert isinstance(text, str)
    assert len(text) >= 1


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
        9,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
        0,
        9,
        8,
        7,
        6,
        5,
        4,
        3,
        2,
        1,
        0,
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
    assert [int(row[0]) // 4 for row in inputs] == ([4, 3, 2, 1, 0] * 2 + [4, 3])


def test_get_batch_empty_split_raises(monkeypatch):
    monkeypatch.setattr(data_random, "shuffle", _reverse)
    dataset = windows_dataset(0, 4)
    settings = batch_settings(2, 4)
    with pytest.raises(ValueError, match="no full windows for split 'train'"):
        dataset.get_batch("train", settings)
