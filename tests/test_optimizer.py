"""AdamW loads a checkpoint only when the run is a resume."""

from dataclasses import asdict
from pathlib import Path

import torch

from munchkin.data import Dataset
from munchkin.model import GPT, GPTConfig
from munchkin.settings import TrainingSettings
from munchkin.train import GPTTrainer, OptimizerFactory


def tiny_model() -> GPT:
    return GPT(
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


def tiny_settings(init_from: str) -> TrainingSettings:
    return TrainingSettings(
        _env_file=None,
        dataset="shakespeare_char",
        device="cpu",
        dtype="float32",
        init_from=init_from,
        compile=False,
        wandb_log=False,
    )


def poisoned_checkpoint(model: GPT) -> dict:
    settings = tiny_settings("scratch")
    optimizer = OptimizerFactory.new(settings, model, checkpoint=None)
    for group in optimizer.param_groups:
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
    optimizer.step()
    for state in optimizer.state.values():
        state["exp_avg"].fill_(3.5)
    return {"optimizer": optimizer.state_dict()}


def test_scratch_ignores_optimizer_checkpoint():
    model = tiny_model()
    checkpoint = poisoned_checkpoint(model)
    optimizer = OptimizerFactory.new(
        tiny_settings("scratch"), model, checkpoint=checkpoint
    )
    assert optimizer.state == {}


def test_resume_loads_optimizer_checkpoint():
    model = tiny_model()
    checkpoint = poisoned_checkpoint(model)
    optimizer = OptimizerFactory.new(
        tiny_settings("resume"), model, checkpoint=checkpoint
    )
    assert optimizer.state
    for state in optimizer.state.values():
        assert torch.all(state["exp_avg"] == 3.5)


def file_settings(init_from: str) -> TrainingSettings:
    return TrainingSettings(
        _env_file=None,
        dataset="shakespeare_char",
        name="pytest-checkpoint-beside",
        device="cpu",
        dtype="float32",
        init_from=init_from,
        compile=False,
        wandb_log=False,
        n_layer=1,
        n_head=1,
        n_embd=8,
        block_size=8,
        bias=False,
        dropout=0.0,
    )


def test_scratch_and_resume_beside_a_checkpoint_file():
    settings = file_settings("scratch")
    path: Path = settings.checkpoint_path
    path.parent.mkdir(parents=True, exist_ok=True)
    vocab = Dataset(settings).vocab_size
    saved = GPT(
        GPTConfig(
            block_size=8,
            vocab_size=vocab,
            n_layer=1,
            n_head=1,
            n_embd=8,
            dropout=0.0,
            bias=False,
        )
    )
    with torch.no_grad():
        saved.transformer.wte.weight.fill_(7.0)
    optimizer = OptimizerFactory.new(settings, saved, checkpoint=None)
    for group in optimizer.param_groups:
        for param in group["params"]:
            param.grad = torch.zeros_like(param)
    optimizer.step()
    for state in optimizer.state.values():
        state["exp_avg"].fill_(3.5)
    saved_tokens = saved.transformer.wte.weight.detach().clone()
    torch.save(
        {
            "model": saved.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_args": asdict(saved.config),
            "iter_num": 17,
            "best_val_loss": 1.25,
        },
        path,
    )
    try:
        scratch = GPTTrainer(file_settings("scratch"))
        scratch.model  # loads the file, then builds a fresh model
        assert scratch.iter_num == 0
        assert scratch.best_val_loss == 1e9
        assert not torch.equal(scratch.model.transformer.wte.weight, saved_tokens)
        assert scratch.optimizer.state == {}

        resumed = GPTTrainer(file_settings("resume"))
        assert torch.equal(resumed.model.transformer.wte.weight, saved_tokens)
        assert resumed.iter_num == 17
        assert resumed.best_val_loss == 1.25
        assert resumed.optimizer.state
        for state in resumed.optimizer.state.values():
            assert torch.all(state["exp_avg"] == 3.5)
    finally:
        path.unlink(missing_ok=True)
        path.parent.rmdir()
