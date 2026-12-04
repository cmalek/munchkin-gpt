"""The iteration log prints loss before the MFU warmup."""

import torch

from munchkin.model import GPT, GPTConfig
from munchkin.settings import TrainingSettings
from munchkin.train import GPTTrainer


def bare_trainer(local_iter_num: int) -> GPTTrainer:
    trainer = GPTTrainer.__new__(GPTTrainer)
    trainer.settings = TrainingSettings(
        _env_file=None,
        dataset="shakespeare_char",
        device="cpu",
        dtype="float32",
        log_interval=1,
        decay_lr=False,
        learning_rate=1e-3,
    )
    trainer.iter_num = 0
    trainer.local_iter_num = local_iter_num
    trainer.mfu = -1.0
    trainer.raw_model = GPT(
        GPTConfig(
            block_size=8,
            vocab_size=32,
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=0.0,
            bias=False,
        )
    )
    return trainer


def test_first_step_prints_loss_without_estimating_mfu(capsys):
    trainer = bare_trainer(local_iter_num=0)
    trainer.log(torch.tensor(0.5), elapsed=1.0, deltaT=0.2)
    output = capsys.readouterr().out
    assert "loss=" in output
    assert trainer.mfu == -1.0


def test_later_step_updates_mfu(capsys):
    trainer = bare_trainer(local_iter_num=5)
    trainer.log(torch.tensor(0.5), elapsed=1.0, deltaT=0.2)
    assert "loss=" in capsys.readouterr().out
    assert trainer.mfu > 0
